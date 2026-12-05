"""Fitted workflow: trained preprocessor, model, and optional postprocessor."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union
import re
import warnings

import pandas as pd

from py_parsnip import ModelFit, ModelSpec
from py_parsnip.broom import augment as broom_augment
from py_parsnip.broom import glance as broom_glance
from py_parsnip.utils.time_series_utils import attach_source_dates
from py_recipes import PreparedRecipe

from .calibration import cal_apply, estimate_calibrator
from .conformal import aci_conformal_predict
from .economic_constraints import attach_sign_columns
from .forecast_args import (
    ForecastHistoryGapError,
    arrange_forecast_index,
    infer_forecast_frequency,
    attach_kept_columns,
    prepend_actuals,
    resolve_conf_level,
    resolve_horizon,
)
from .postprocessor import apply_postprocessor, stamp_evaluation_predictions

if TYPE_CHECKING:
    # workflow_spec imports this module at runtime.
    from .workflow_spec import Workflow


def _future_dates_from(last_date: Any, h: int, f: Any) -> pd.DatetimeIndex:
    """The ``h`` dates after ``last_date`` at frequency ``f``, keeping its timezone."""
    # M-W4: pass tz explicitly for tz-aware dates so pd.date_range
    # doesn't strip the timezone or silently duplicate/skip hours
    # across DST transitions.
    tz = getattr(last_date, "tz", None)
    if tz is not None:
        return pd.date_range(start=last_date, periods=h + 1, freq=f, tz=tz)[1:]
    return pd.date_range(start=last_date, periods=h + 1, freq=f)[1:]


def _all_missing(values: pd.Series) -> bool:
    """True when every value is NaN, None or a blank string."""
    missing = values.isna()
    if not pd.api.types.is_numeric_dtype(values):
        missing = missing | values.astype(str).str.strip().eq("")
    return bool(missing.all())


@dataclass
class WorkflowFit:
    """
    Fitted workflow containing preprocessing and model fit.

    Attributes:
        workflow: Original Workflow specification
        pre: Fitted preprocessor (formula or recipe)
        fit: ModelFit object from parsnip
        post: Optional Postprocessor applied after predict (bound, clip, round, threshold)
        formula: Formula used for model fitting (stored for convenience)
        recipe_prepped_without_outcome: Whether recipe was prepped excluding outcome column

    Examples:
        >>> wf_fit = workflow().add_formula("y ~ x").add_model(spec).fit(train)
        >>> predictions = wf_fit.predict(test)
        >>> outputs, coeffs, stats = wf_fit.extract_outputs()
    """

    workflow: "Workflow"  # string: workflow_spec imports this module
    pre: Any  # Fitted preprocessor (formula string or PreparedRecipe)
    fit: ModelFit
    post: Optional[Any] = None
    calibrator: Optional[Any] = None
    formula: Optional[str] = None  # Formula used for model fitting
    recipe_prepped_without_outcome: bool = False  # True only for per-group preprocessing
    is_global_fit: bool = False  # True if created via fit_global()
    group_col: Optional[str] = None  # Group column name for global fits (for plotting)
    _train_group_values: Optional[pd.DataFrame] = None  # Original group values from training data
    _test_group_values: Optional[pd.DataFrame] = None  # Original group values from test data
    _raw_training_data: Optional[pd.DataFrame] = None  # Raw training data for lag-aware baking

    @property
    def training_data(self) -> Optional[pd.DataFrame]:
        """Raw training frame kept for lag-aware baking and training-range checks.

        This is the stored frame itself, not a copy, so it is cheap to read and must
        not be mutated. It is ``None`` when the workflow did not keep one (for example
        a fit restored from a file that predates the field). Read-only; the backing
        field is ``_raw_training_data``.
        """
        return self._raw_training_data

    @property
    def expected_signs(self) -> Dict[str, int]:
        """Expected coefficient signs declared on the workflow (empty when unset)."""
        signs = getattr(self.workflow, "expected_signs", None) or {}
        return dict(signs)

    def multi_predict(self, new_data: pd.DataFrame, type: str = "numeric", **grid):
        """Predict from several sub-models of this fit (``neighbors=`` or ``trees=``).

        See :func:`py_parsnip.multi_predict.multi_predict`.
        """
        from py_parsnip.multi_predict import multi_predict

        return multi_predict(self, new_data, type=type, **grid)

    def predict(self, new_data: pd.DataFrame, type: str = "numeric") -> pd.DataFrame:
        """
        Generate predictions using the fitted workflow.

        Automatically applies preprocessing before prediction.

        Args:
            new_data: New data for prediction
            type: Prediction type ("numeric", "conf_int", "pred_int", etc.)

        Returns:
            DataFrame with predictions

        Examples:
            >>> predictions = wf_fit.predict(test_data)
            >>> # With prediction intervals
            >>> predictions = wf_fit.predict(test_data, type="pred_int")
        """
        # Apply preprocessing to new data
        if isinstance(self.pre, str):
            # Formula - pass data directly to model (forge() handles it)
            processed_data = new_data
        elif isinstance(self.pre, PreparedRecipe):
            # Recipe - apply fitted transformations. Lag/diff/lead steps need
            # training history so the first OOS rows get valid lag values
            # (same contract as evaluate(); ultrareview WF-LAG-PRED).
            preserve = bool(getattr(self, "_preserve_horizon_rows", False))
            if self._recipe_has_lag_steps(self.pre) and self._raw_training_data is not None:
                processed_data = self._bake_with_lag_context(new_data, preserve_new_rows=preserve)
            elif preserve:
                from py_workflows.history_bake import bake_with_history

                processed_data = bake_with_history(self.pre, new_data, None, preserve_new_rows=True)
            else:
                processed_data = self.pre.bake(new_data)
            processed_data = attach_source_dates(processed_data, new_data)
        else:
            raise ValueError(f"Unknown preprocessor type: {type(self.pre)}")

        # Model prediction (handles forge() internally)
        # Pass original new_data as prediction_data for hierarchical models
        # that need access to group columns not in the model matrix
        predict_type = type
        if (
            type == "class"
            and self.post is not None
            and self.post.threshold is not None
            and self.post.buffer is not None
        ):
            predict_type = "prob"
        predictions = self.fit.predict(processed_data, type=predict_type, prediction_data=new_data)
        if self.calibrator is not None:
            predictions = cal_apply(self.calibrator, predictions)
        adjusted = apply_postprocessor(predictions, self.post)
        if type == "class" and predict_type == "prob" and ".pred_class" in adjusted.columns:
            return adjusted.loc[:, [".pred_class"]]
        return adjusted

    def extract_postprocessor(self) -> Dict[str, Any]:
        """Report the postprocessor and, when fit, the calibrator.

        ``calibration_rows`` is the number of out-of-sample rows used to fit
        the calibrator. Class metrics drop the ``equivocal`` label and record
        how many rows that removed on ``attrs['n_equivocal']``.
        """
        info: Dict[str, Any] = {}
        post = self.post
        if post is not None:
            if post.bound_prediction is not None:
                info["bound_prediction"] = post.bound_prediction
            if post.clip is not None:
                info["clip"] = post.clip
            if post.round_digits is not None:
                info["round"] = post.round_digits
            if post.threshold is not None:
                info["threshold"] = post.threshold
            if post.buffer is not None:
                info["buffer"] = post.buffer
            if post.calibration_prop is not None:
                info["calibration_prop"] = post.calibration_prop
            if post.calibrate is not None:
                info["calibrate"] = post.calibrate
        if self.calibrator is not None:
            info["calibrate"] = self.calibrator.method
            info["calibration_rows"] = self.calibrator.calibration_rows
        return info

    def update(self, new_data: pd.DataFrame) -> "WorkflowFit":
        """
        Sequentially update the fitted model's Bayesian posterior with a new
        batch of data -- the current posterior becomes the prior for the
        next MCMC fit, instead of a full batch refit over the combined
        history. Only supported by engines that implement ``ModelFit.update()``
        (the four py_bayes PyMC engines: ``linear_reg`` pymc /
        pymc_hierarchical, ``poisson_bayes``, ``logistic_bayes``); other
        engines (including ``dynamic_reg``) raise ``NotImplementedError``.

        Applies the SAME already-fitted preprocessing as ``predict()`` (bake
        for a recipe, pass-through for a formula) -- the new batch is
        transformed with the training-time statistics, not refit, so it
        stays on the same scale as the original fit.

        Returns a NEW WorkflowFit; the original is left unchanged.

        Examples:
            >>> wf_fit = workflow().add_formula("y ~ x").add_model(pymc_spec).fit(batch_1)
            >>> wf_fit = wf_fit.update(batch_2)  # batch_1's posterior becomes the prior
        """
        if isinstance(self.pre, str):
            processed_data = new_data
        elif isinstance(self.pre, PreparedRecipe):
            if self._recipe_has_lag_steps(self.pre) and self._raw_training_data is not None:
                processed_data = self._bake_with_lag_context(new_data)
            else:
                processed_data = self.pre.bake(new_data)
        else:
            raise ValueError(f"Unknown preprocessor type: {type(self.pre)}")

        updated_fit = self.fit.update(processed_data, prediction_data=new_data)

        return replace(self, fit=updated_fit)

    def conformal_predict(
        self,
        new_data: pd.DataFrame,
        alpha: Union[float, list] = 0.05,
        method: str = "auto",
        calibration_data: Optional[pd.DataFrame] = None,
        cv: int = 5,
        gamma: float = 0.005,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate conformal prediction intervals using the fitted workflow.

        ``method='aci'`` (adaptive conformal inference, Gibbs & Candes) updates the
        miscoverage level online, alpha_{t+1} = alpha_t + gamma*(alpha - err_t);
        new_data must then contain the outcome, in time order. ``gamma`` is only
        used by 'aci'; extra kwargs ``window`` and ``outcome_col`` are accepted.

        Automatically applies preprocessing before generating conformal predictions.

        Args:
            new_data: New data for prediction
            alpha: Significance level(s) (default: 0.05 for 95% intervals)
                   Can be a single float or list of floats
            method: Conformal method ('split', 'cv+', 'jackknife+', 'enbpi', 'auto')
            calibration_data: Optional separate calibration data
            cv: Number of CV folds for cv+ method
            gamma: ACI step size (used only when method='aci')
            **kwargs: Additional arguments passed to conformal prediction

        Returns:
            DataFrame with predictions and conformal intervals:
            - .pred: Point predictions
            - .pred_lower: Lower bound(s)
            - .pred_upper: Upper bound(s)
            - .conf_method: Method used

        Examples:
            >>> # Basic usage with 95% intervals
            >>> conformal_preds = wf_fit.conformal_predict(test_data, alpha=0.05)
            >>>
            >>> # Multiple confidence levels
            >>> conformal_preds = wf_fit.conformal_predict(
            ...     test_data,
            ...     alpha=[0.05, 0.1, 0.2]
            ... )
            >>>
            >>> # Specify method
            >>> conformal_preds = wf_fit.conformal_predict(
            ...     test_data,
            ...     alpha=0.05,
            ...     method='cv+',
            ...     cv=10
            ... )
        """
        if method == "aci":
            return aci_conformal_predict(
                self,
                new_data,
                alpha=alpha,
                gamma=gamma,
                calibration_data=calibration_data,
                window=kwargs.pop("window", 365),
                outcome_col=kwargs.pop("outcome_col", None),
            )
        # Apply preprocessing to new data
        if isinstance(self.pre, str):
            # Formula - pass data directly to model (forge() handles it)
            processed_data = new_data
        elif isinstance(self.pre, PreparedRecipe):
            # Recipe - apply fitted transformations.
            # When recipe was prepped without the outcome (per-group case), strip the
            # outcome before baking so that normalisation steps cannot contaminate it.
            from py_workflows.history_bake import bake_with_history, recipe_needs_history

            has_lag_steps = recipe_needs_history(self.pre)
            if self.recipe_prepped_without_outcome:
                outcome_col = self.workflow._get_outcome_from_recipe(self.pre)
                if outcome_col is None:
                    outcome_col = self.workflow._detect_outcome(new_data)
                drop_cols = [outcome_col] if outcome_col and outcome_col in new_data.columns else []
                if has_lag_steps and self._raw_training_data is not None:
                    processed_data = bake_with_history(
                        self.pre,
                        new_data,
                        self._raw_training_data,
                        drop_columns=drop_cols,
                        preserve_new_rows=bool(getattr(self, "_preserve_horizon_rows", False)),
                    )
                else:
                    bake_frame = new_data.drop(columns=drop_cols) if drop_cols else new_data
                    processed_data = self.pre.bake(bake_frame)
            elif has_lag_steps and self._raw_training_data is not None:
                processed_data = bake_with_history(
                    self.pre,
                    new_data,
                    self._raw_training_data,
                    preserve_new_rows=bool(getattr(self, "_preserve_horizon_rows", False)),
                )
            else:
                processed_data = self.pre.bake(new_data)
        else:
            raise ValueError(f"Unknown preprocessor type: {type(self.pre)}")

        # Apply preprocessing to calibration data if provided
        processed_calibration = None
        if calibration_data is not None:
            if isinstance(self.pre, str):
                processed_calibration = calibration_data
            elif isinstance(self.pre, PreparedRecipe):
                from py_workflows.history_bake import bake_with_history, recipe_needs_history

                needs_hist = recipe_needs_history(self.pre)
                drop_cols: list = []
                if self.recipe_prepped_without_outcome:
                    outcome_col = self.workflow._get_outcome_from_recipe(self.pre)
                    if outcome_col is None:
                        outcome_col = self.workflow._detect_outcome(calibration_data)
                    if outcome_col and outcome_col in calibration_data.columns:
                        drop_cols = [outcome_col]
                if needs_hist and self._raw_training_data is not None:
                    processed_calibration = bake_with_history(
                        self.pre,
                        calibration_data,
                        self._raw_training_data,
                        drop_columns=drop_cols,
                    )
                elif drop_cols:
                    processed_calibration = self.pre.bake(calibration_data.drop(columns=drop_cols))
                else:
                    processed_calibration = self.pre.bake(calibration_data)

        # Get conformal predictions from underlying ModelFit
        conformal_preds = self.fit.conformal_predict(
            processed_data,
            alpha=alpha,
            method=method,
            calibration_data=processed_calibration,
            cv=cv,
            **kwargs,
        )

        # Ensure date column is included if available in original data.
        # processed_data (the baked frame actually fed to fit.conformal_predict)
        # can both (a) lose the 'date' column during baking (e.g.
        # step_date(..., keep_original_date=False), step_rm(['date'])) and
        # (b) have fewer rows than new_data when a NaN-handling step (e.g.
        # step_naomit) drops rows. Row-dropping recipe steps deliberately
        # preserve the original row index of the survivors (see
        # py_recipes/steps/naomit.py / outlier.py and the matching
        # align_truth_to_baked() pattern in py_workflows/parallel_utils.py) so
        # that correspondence can be recovered here instead of assuming a
        # naive 1:1 positional match, which raises ValueError when the row
        # counts differ.
        if "date" not in conformal_preds.columns and "date" in new_data.columns:
            if len(conformal_preds) == len(new_data):
                conformal_preds.insert(0, "date", new_data["date"].values)
            elif (
                len(conformal_preds) == len(processed_data)
                and processed_data.index.isin(new_data.index).all()
            ):
                surviving_dates = new_data.loc[processed_data.index, "date"].values
                conformal_preds.insert(0, "date", surviving_dates)
            # else: row correspondence between new_data and conformal_preds
            # cannot be safely established (e.g. a recipe step reset the
            # index) — skip attaching dates rather than mis-align or crash.

        return apply_postprocessor(conformal_preds, self.post)

    def _conformal_outcome_column(self, data: pd.DataFrame) -> Optional[str]:
        """Resolve the outcome name used to strip y before a per-group bake."""
        if not self.recipe_prepped_without_outcome or not isinstance(self.pre, PreparedRecipe):
            return None
        outcome_col = self.workflow._get_outcome_from_recipe(self.pre)
        if outcome_col is None:
            outcome_col = self.workflow._detect_outcome(data)
        return outcome_col

    def forecast(
        self,
        horizon: int = None,
        new_data: pd.DataFrame = None,
        conf_level: float = None,
        actual_data: pd.DataFrame = None,
        conf_interval: float = None,
        alpha: float = None,
        h: int = None,
        conf_method: str = None,
        keep_data: bool = False,
        arrange_index: bool = False,
        conf_by_id: str = None,
    ) -> pd.DataFrame:
        """Generate h-step ahead forecasts.

        Convenience method that builds future date DataFrame, calls predict(),
        and optionally adds prediction intervals via conformal prediction.

        Args:
            horizon: Number of steps to forecast (must be > 0). ``h`` is an alias.
                Either may be a phrase such as ``"1 year"``, counted from the
                training dates. When both are omitted and ``new_data`` is given,
                the horizon is the number of rows in ``new_data``.
            new_data: Optional exogenous data for future periods. Must have
                ``horizon`` rows with the same predictor columns used in training.
                If provided, dates are taken from new_data.
            conf_level: Optional confidence level for prediction intervals
                (e.g., 0.95 for 95% intervals). Uses conformal prediction when set.
            actual_data: Optional reference rows stacked ahead of the forecast.
                They are labeled ``.key = "actual"`` and forecast rows
                ``.key = "prediction"``. Omitted, the result has no ``.key`` column.
            conf_interval: Alias of ``conf_level`` (coverage in (0, 1)).
            alpha: Two-sided tail. Coverage is ``1 - alpha``. Must agree with
                ``conf_level`` / ``conf_interval`` when more than one is set.
            h: Alias of ``horizon``. An integer or a phrase such as ``"1 year"``.
            conf_method: ``None`` keeps conformal-then-native intervals.
                ``"conformal_split"`` uses split conformal only.
                ``"conformal_default"`` uses ``predict(type="conf_int")`` only.
            keep_data: When True, copy columns from ``new_data`` onto forecast
                rows and from ``actual_data`` onto actual rows. Default False
                leaves the column set unchanged.
            arrange_index: When True, sort by ``.key`` (actual, then prediction)
                and ``date``. Default False keeps input order.
            conf_by_id: Not accepted. This fit has no calibration id.

        Returns:
            DataFrame with columns: date, .pred (and .pred_lower/.pred_upper
            if conf_level is set). ``.key`` is added only when ``actual_data``
            is provided.

        Raises:
            ValueError: If horizon <= 0, new_data has the wrong number of rows,
                or the coverage arguments disagree.

        Examples:
            >>> # 12-step ahead forecast
            >>> fcast = wf_fit.forecast(horizon=12)
            >>> # With exogenous variables
            >>> fcast = wf_fit.forecast(horizon=6, new_data=future_exog)
            >>> # With 95% prediction intervals
            >>> fcast = wf_fit.forecast(horizon=12, conf_level=0.95)
        """
        if conf_by_id is not None:
            raise ValueError("this fit has no calibration id (conf_by_id={0!r})".format(conf_by_id))

        # Infer training dates from fit_data or _raw_training_data
        training_dates = None

        # Try to get dates from model's fit_data
        if hasattr(self.fit, "fit_data") and isinstance(self.fit.fit_data, dict):
            dates = self.fit.fit_data.get("dates")
            if dates is not None and len(dates) > 0:
                training_dates = pd.to_datetime(pd.Series(dates))

        # Fallback: try _raw_training_data
        if training_dates is None and self._raw_training_data is not None:
            for col in self._raw_training_data.columns:
                if pd.api.types.is_datetime64_any_dtype(self._raw_training_data[col]):
                    training_dates = pd.to_datetime(self._raw_training_data[col])
                    break

        horizon = resolve_horizon(
            horizon, h, new_data, infer_from_new_data=True, dates=training_dates
        )
        conf_level = resolve_conf_level(conf_level, conf_interval, alpha)
        if conf_method is not None and conf_method not in (
            "conformal_default",
            "conformal_split",
        ):
            raise ValueError(
                "conf_method must be 'conformal_default' or 'conformal_split', "
                "got {0!r}".format(conf_method)
            )
        if conf_method is not None and conf_level is None:
            raise ValueError(
                "an interval method needs a coverage; pass conf_level, conf_interval, or alpha"
            )
        if horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {horizon}")

        if new_data is not None and len(new_data) != horizon:
            raise ValueError(f"new_data must have {horizon} rows (horizon), got {len(new_data)}")

        # F-015: validate conf_level is a fraction in (0, 1) exclusive, before
        # any prediction work. A common mistake is passing 95 (meaning 95%),
        # which would yield a negative alpha = 1 - 95 = -94 and produce invalid
        # intervals. alpha = 1 - conf_level is only computed after this check.
        if conf_level is not None:
            if not isinstance(conf_level, (int, float)) or isinstance(conf_level, bool):
                raise ValueError(
                    f"conf_level must be a number in (0, 1), got {conf_level!r}. "
                    "Pass a fraction like 0.95 for a 95% interval."
                )
            if not (0.0 < conf_level < 1.0):
                raise ValueError(
                    f"conf_level must be a fraction in (0, 1) exclusive, got "
                    f"{conf_level}. Use a fraction like 0.95 for a 95% interval, "
                    "not a percentage like 95."
                )

        # Infer frequency from the training dates resolved above.
        freq = None
        exact_freq = None
        if training_dates is not None and len(training_dates) > 1:
            try:
                exact_freq = pd.infer_freq(training_dates)
            except (ValueError, TypeError):
                exact_freq = None
            freq = exact_freq
            # pd.infer_freq finds nothing on trading days with holidays. One
            # series (unique dates) falls back to business days or its common
            # step (infer_forecast_frequency); a stacked panel does not.
            if freq is None and pd.Series(training_dates).is_unique:
                freq = infer_forecast_frequency(training_dates)
            # M-W4: irregular or DST-affected series still have no frequency.
            # Warn so callers know the date index will silently fall back to
            # an integer sequence rather than actual calendar dates.
            if freq is None:
                warnings.warn(
                    "forecast(): could not infer a frequency from training dates "
                    "(pd.infer_freq returned None). The generated forecast will "
                    "use an integer date index. Consider passing `new_data` with "
                    "explicit dates or ensuring training dates follow a regular "
                    "frequency (e.g. daily without DST jumps).",
                    UserWarning,
                    stacklevel=2,
                )

        # Build future DataFrame
        has_date_col = False
        if new_data is not None:
            future_df = new_data.copy()
            # If new_data has no date column but we have training dates, add dates
            for col in future_df.columns:
                if pd.api.types.is_datetime64_any_dtype(future_df[col]):
                    has_date_col = True
                    break
            if not has_date_col and training_dates is not None and freq is not None:
                last_date = training_dates.iloc[-1]
                future_dates = _future_dates_from(last_date, horizon, freq)
                future_df.insert(0, "date", future_dates)
        else:
            # Build minimal future DataFrame with dates
            if training_dates is not None and freq is not None:
                last_date = training_dates.iloc[-1]
                future_dates = _future_dates_from(last_date, horizon, freq)
            else:
                # No date information available; use integer sequence
                future_dates = pd.RangeIndex(horizon)

            future_df = pd.DataFrame({"date": future_dates})

        # R-N03: lag recipes bake the outcome (e.g. step_lag(["sales"])). A
        # date-only future frame makes that column look "genuinely absent",
        # history_bake drops it from training history, and bake raises
        # Column(s) ['sales'] not found. Carry the outcome as NaN so lags can
        # be formed from history. Supplied future rows (exogenous predictors)
        # usually carry no outcome either. When a history step reads the
        # outcome, those rows take the same recursion as the auto-built
        # horizon: each prediction becomes the outcome the next row's lags
        # read. A global fit is left out, because its training history mixes
        # groups. Skip row-droppers only on those two paths; other
        # user-supplied new_data with interior NaNs must still drop.
        outcome_col = self._forecast_outcome_column()
        auto_horizon = new_data is None
        lags_outcome = bool(
            outcome_col
            and isinstance(self.pre, PreparedRecipe)
            and self._recipe_lags_column(self.pre, outcome_col)
        )
        # CSV and JSON rows carry an empty outcome as "" or null, which makes
        # an object column that step_lag would read as categories. Every
        # value missing means no outcome was supplied.
        if (
            not auto_horizon
            and lags_outcome
            and outcome_col in future_df.columns
            and _all_missing(future_df[outcome_col])
        ):
            future_df[outcome_col] = float("nan")
        supplied_rows_lag_outcome = bool(
            not auto_horizon
            and not self.is_global_fit
            and lags_outcome
            and (outcome_col not in future_df.columns or future_df[outcome_col].isna().all())
        )
        if (
            (auto_horizon or supplied_rows_lag_outcome)
            and outcome_col
            and outcome_col not in future_df.columns
        ):
            future_df[outcome_col] = float("nan")
        if has_date_col:
            # Supplied rows are checked only against an exact frequency: a
            # fallback one (business days) cannot know the holidays they skip.
            self._check_rows_follow_history(future_df, exact_freq)

        lag_auto = supplied_rows_lag_outcome or (
            auto_horizon
            and outcome_col
            and isinstance(self.pre, PreparedRecipe)
            and self._recipe_has_lag_steps(self.pre)
        )
        preserve_rows = auto_horizon or supplied_rows_lag_outcome
        self._preserve_horizon_rows = preserve_rows
        try:
            if lag_auto:
                predictions = self._forecast_lag_recipe_recursive(future_df, outcome_col)
            else:
                predictions = self.predict(future_df)
        finally:
            self._preserve_horizon_rows = False

        # Intervals are built on the frame the point forecast used. On the
        # recursive lag path that is the horizon with each predicted outcome
        # filled in, so the outcome's lag features exist for every row (a
        # NaN-outcome frame loses every row to step_naomit and the interval
        # call gets an empty frame).
        interval_df = future_df
        if lag_auto and ".pred" in predictions.columns and len(predictions) == len(future_df):
            interval_df = future_df.copy()
            interval_df[outcome_col] = predictions[".pred"].to_numpy(dtype=float)

        # Add date column to result
        result = predictions.copy()
        if "date" not in result.columns:
            if "date" in future_df.columns:
                if len(result) == len(future_df):
                    result.insert(0, "date", future_df["date"].values)
                else:
                    # A recipe/forge step (e.g. step_naomit on NaN exogenous
                    # values) dropped ARBITRARY interior rows, not necessarily
                    # a trailing block -- a positional prefix slice of
                    # future_df["date"] silently mislabels every surviving
                    # row after the first dropped one. Re-derive exactly
                    # which future_df rows survived predict()'s own
                    # preprocessing and align dates by row label instead
                    # (ultrareview FORECAST-DATE-ALIGN).
                    surviving_index = self._surviving_predict_index(future_df)
                    if surviving_index is not None and len(surviving_index) == len(result):
                        result.insert(0, "date", future_df.loc[surviving_index, "date"].values)
                    else:
                        raise RuntimeError(
                            f"forecast(): predict() returned {len(result)} row(s) for "
                            f"{len(future_df)} input row(s), and the surviving rows "
                            "could not be reliably re-derived to align calendar "
                            "dates to predictions. Refusing to guess a positional "
                            "date slice, which would silently mislabel forecasts. "
                            "Inspect which rows a preprocessing step (e.g. "
                            "step_naomit) is dropping from `new_data`."
                        )

        # Add prediction intervals if requested (conf_level already validated above)
        if conf_level is not None:
            alpha = 1.0 - conf_level
            self._preserve_horizon_rows = preserve_rows
            try:
                if conf_method == "conformal_split":
                    conf_preds = self.conformal_predict(interval_df, alpha=alpha, method="split")
                    if ".pred_lower" in conf_preds.columns:
                        result[".pred_lower"] = conf_preds[".pred_lower"].values
                    if ".pred_upper" in conf_preds.columns:
                        result[".pred_upper"] = conf_preds[".pred_upper"].values
                elif conf_method == "conformal_default":
                    native_ci = self.predict(interval_df, type="conf_int")
                    if ".pred_lower" in native_ci.columns and ".pred_upper" in native_ci.columns:
                        result[".pred_lower"] = native_ci[".pred_lower"].values
                        result[".pred_upper"] = native_ci[".pred_upper"].values
                else:
                    try:
                        conf_preds = self.conformal_predict(interval_df, alpha=alpha)
                        if ".pred_lower" in conf_preds.columns:
                            result[".pred_lower"] = conf_preds[".pred_lower"].values
                        if ".pred_upper" in conf_preds.columns:
                            result[".pred_upper"] = conf_preds[".pred_upper"].values
                    except NotImplementedError as e:
                        # F-014: only the genuinely-unsupported case is caught.
                        # conformal_predict() raises NotImplementedError when the model
                        # (e.g. raw-path / time-series engines) does not support
                        # conformal prediction. Real bugs (NameError, AttributeError,
                        # TypeError) and invalid-argument / not-fitted errors
                        # (ValueError, RuntimeError) propagate so they are not masked.
                        # For raw-path (time series) models, fall back to native
                        # prediction intervals via predict(type='conf_int')
                        _got_native_ci = False
                        if hasattr(self.fit, "fit_data") and isinstance(self.fit.fit_data, dict):
                            try:
                                native_ci = self.predict(interval_df, type="conf_int")
                                if (
                                    ".pred_lower" in native_ci.columns
                                    and ".pred_upper" in native_ci.columns
                                ):
                                    result[".pred_lower"] = native_ci[".pred_lower"].values
                                    result[".pred_upper"] = native_ci[".pred_upper"].values
                                    _got_native_ci = True
                            except Exception:
                                pass  # truly no intervals available
                        if not _got_native_ci:
                            warnings.warn(
                                f"Prediction intervals failed: {e}. "
                                f"Returning point forecasts only.",
                                stacklevel=2,
                            )

            finally:
                self._preserve_horizon_rows = False

        result = apply_postprocessor(result, self.post)
        if keep_data:
            result = attach_kept_columns(result, new_data)
        result = prepend_actuals(result, actual_data, self._forecast_outcome_column())
        if keep_data and actual_data is not None and ".key" in result.columns:
            result = attach_kept_columns(result, actual_data, result[".key"].eq("actual"))
        return arrange_forecast_index(result, arrange_index)

    def _surviving_predict_index(self, new_data: pd.DataFrame) -> Optional[pd.Index]:
        """Re-derive which rows of ``new_data`` survive predict()'s preprocessing.

        Mirrors predict()'s own branching -- recipe bake (with or without lag
        context) or formula pass-through, then forge() for the standard
        (non-raw-path) engines -- purely to recover the ORIGINAL row labels
        that survive row-dropping steps like ``step_naomit``. Those labels are
        what ``forecast()`` needs to attach the correct calendar date to each
        surviving prediction; the predictions DataFrame itself cannot be used
        for this because most engines return a fresh 0..n-1 RangeIndex rather
        than propagating the baked frame's index (ultrareview FORECAST-DATE-ALIGN).

        Returns None when the surviving index cannot be determined -- e.g.
        raw-path time series engines, which consume the (already-dropped)
        data directly with no further forging and attach their own dates, so
        they never reach the caller's fallback in the first place.
        """
        from py_parsnip.engine_registry import get_engine

        if isinstance(self.pre, str):
            processed = new_data
        elif isinstance(self.pre, PreparedRecipe):
            if self._recipe_has_lag_steps(self.pre) and self._raw_training_data is not None:
                processed = self._bake_with_lag_context(new_data)
            else:
                processed = self.pre.bake(new_data)
        else:
            return None

        engine = get_engine(self.fit.spec.model_type, self.fit.spec.engine)
        if hasattr(engine, "predict_raw"):
            # Raw-path engines consume `processed` directly (no forging) and
            # build their own dates internally -- no further rows can be
            # dropped between here and their output.
            return processed.index

        from py_hardhat import forge

        try:
            # forge() already ran (and warned) once inside the original
            # predict() call above; this re-derivation is solely to recover
            # the surviving row labels, so suppress its duplicate warning.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                forged = forge(processed, self.fit.blueprint)
        except Exception:
            return None
        return forged.predictors.index

    def _forecast_lag_recipe_recursive(
        self, future_df: pd.DataFrame, outcome_col: str
    ) -> pd.DataFrame:
        """One-step-ahead recursion so lag-1 features exist for h>1.

        Each predicted outcome is appended to the bake history before the
        next horizon row is predicted. ``_preserve_horizon_rows`` stays on
        so ``step_naomit`` does not delete the NaN-outcome seed row.
        """
        orig_hist = self._raw_training_data
        acc = orig_hist.copy() if orig_hist is not None else pd.DataFrame()
        parts: List[pd.DataFrame] = []
        # Each row's outcome is NaN until it is predicted, so forge() would
        # warn once per row that the outcome column is all NaN.
        outcome_only_nan = (
            r"Found 1 column\(s\) in new_data where all values are NaN: \[{0}\]".format(
                re.escape(repr(outcome_col))
            )
        )
        try:
            for i in range(len(future_df)):
                row = future_df.iloc[[i]].copy()
                self._raw_training_data = acc if len(acc) else orig_hist
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=outcome_only_nan)
                    pred = self.predict(row)
                yhat = float(pred[".pred"].iloc[0])
                row[outcome_col] = yhat
                acc = pd.concat([acc, row], ignore_index=True)
                parts.append(pred.reset_index(drop=True))
        finally:
            self._raw_training_data = orig_hist
        return pd.concat(parts, ignore_index=True)

    def _forecast_outcome_column(self) -> Optional[str]:
        """Best-effort outcome name for building a lag-recipe future frame."""
        if self.formula and "~" in str(self.formula):
            return str(self.formula).split("~")[0].strip()
        if isinstance(self.pre, str) and "~" in self.pre:
            return self.pre.split("~")[0].strip()
        if self.workflow is not None:
            try:
                col = self.workflow._get_outcome_from_recipe(self.pre)
                if col:
                    return col
            except Exception:
                pass
            if self._raw_training_data is not None:
                try:
                    return self.workflow._detect_outcome(self._raw_training_data)
                except Exception:
                    return None
        return None

    def _recipe_has_lag_steps(self, recipe: "PreparedRecipe") -> bool:
        """Check if a prepared recipe needs historical context to bake OOS rows.

        Ultrareview FEAT-HIST: delegates to ``py_workflows.history_bake`` so
        lag / lead / diff / rolling / ewm / expanding / pct_change / stationary
        are all detected (not only lag/diff/lead substrings).
        """
        from py_workflows.history_bake import recipe_needs_history

        return recipe_needs_history(recipe)

    @staticmethod
    def _recipe_lags_column(recipe: "PreparedRecipe", column: str) -> bool:
        """True when a history step (lag, rolling, diff, ...) reads ``column``.

        Steps prepared with ``apply_at_inference=False`` are left out: they
        NaN-fill a missing column instead of raising, and keep that behaviour.
        """
        from py_recipes.history_registry import is_history_step

        for step in getattr(recipe, "prepared_steps", None) or []:
            if not is_history_step(step):
                continue
            if getattr(step, "apply_at_inference", True) is False:
                continue
            columns = getattr(step, "columns", None)
            if isinstance(columns, str):
                columns = [columns]
            if column in (columns or []):
                return True
        return False

    def _check_rows_follow_history(self, future_df: pd.DataFrame, freq: Any) -> None:
        """Raise when supplied future rows do not continue the fitted history.

        History-aware baking stacks the future rows under the fitted history
        by position, so a lag of the first future row reads the last history
        row. That is the right date only when the rows start one period after
        the history ends and step one period at a time; otherwise every lag,
        window or difference reads a value from the wrong date. Checked when
        the recipe reads earlier rows and the future rows carry a column the
        history has (a column they lack is not read from history). Not
        checked without an inferred frequency, or for a global fit, whose
        history stacks every group.

        Raises:
            ForecastHistoryGapError: naming the date the rows must start at.
        """
        from py_recipes.history_registry import history_need

        history = self._raw_training_data
        if (
            freq is None
            or self.is_global_fit
            or history is None
            or not len(history)
            or not isinstance(self.pre, PreparedRecipe)
        ):
            return
        need = history_need(getattr(self.pre, "prepared_steps", None) or [])
        if need.rows <= 0 and not need.unbounded:
            return

        def is_date(frame: pd.DataFrame, column: Any) -> bool:
            return pd.api.types.is_datetime64_any_dtype(frame[column])

        date_col = next((c for c in future_df.columns if is_date(future_df, c)), None)
        if date_col is None:
            return
        if date_col in history.columns and is_date(history, date_col):
            history_dates = history[date_col]
        else:
            history_dates = next((history[c] for c in history.columns if is_date(history, c)), None)
        if history_dates is None:
            return
        shared = [
            column
            for column in future_df.columns
            if column in history.columns
            and not is_date(future_df, column)
            and not is_date(history, column)
        ]
        if not shared:
            return

        history_end = pd.Timestamp(history_dates.iloc[-1])
        supplied = pd.DatetimeIndex(future_df[date_col])
        if (history_end.tz is None) != (supplied.tz is None):
            return
        try:
            expected = _future_dates_from(history_end, len(future_df), freq)
        except (TypeError, ValueError):
            return
        for row, (want, got) in enumerate(zip(expected, supplied)):
            if want != got:
                raise ForecastHistoryGapError(
                    history_end, expected[0], supplied[0], row, want, got, freq
                )

    def _bake_with_lag_context(
        self,
        test_data: pd.DataFrame,
        outcome_col: Optional[str] = None,
        preserve_new_rows: bool = False,
    ) -> pd.DataFrame:
        """
        Bake test data with training data context for history-dependent features.

        For recipes with lag/diff/rolling/… steps, combines training + test data
        before baking, then filters to test rows only. This ensures features at
        the start of test data can use values from the training period.

        Args:
            test_data: Test data to bake
            outcome_col: Outcome column name (for alignment; currently unused —
                kept for call-site compatibility)
            preserve_new_rows: If True, skip row-dropping steps (step_naomit)
                so a NaN-outcome forecast horizon is not deleted.

        Returns:
            Baked test data with complete history-dependent features
        """
        from py_workflows.history_bake import bake_with_history

        return bake_with_history(
            self.pre,
            test_data,
            self._raw_training_data,
            preserve_new_rows=preserve_new_rows
            or bool(getattr(self, "_preserve_horizon_rows", False)),
        )

    def evaluate(
        self,
        test_data: pd.DataFrame,
        outcome_col: Optional[str] = None,
        inplace: Optional[bool] = None,
    ) -> "WorkflowFit":
        """
        Evaluate workflow on test data.

        Stores test predictions for comprehensive train/test metrics.

        .. note::
            With ``inplace=True`` (the current default) this method
            **mutates** ``self.fit`` and returns ``self``; it is **not
            idempotent**: calling ``evaluate()`` a second time with
            different test data overwrites the previous evaluation state.
            Pass ``inplace=False`` to leave this fit untouched and get back a
            copy that carries the test split.

        .. versionchanged:: 1.1.0
            Added ``inplace``. The default will flip to ``False`` in a later
            release; omitting ``inplace`` raises a ``FutureWarning`` until then.
            Pass ``inplace=True`` to keep today's behaviour explicitly.

        Args:
            test_data: Test data with actual outcomes
            outcome_col: Name of outcome column (auto-detected if None)
            inplace: ``True`` mutates this fit and returns it. ``False`` returns
                a new ``WorkflowFit`` with the test split attached and leaves
                this one unchanged, so a shared fit is safe. When omitted the
                behaviour is ``True`` and a ``FutureWarning`` announces the flip.

        Returns:
            ``self`` (mutated) when ``inplace`` is true, else a new
            ``WorkflowFit``.

        Examples:
            >>> wf_fit = wf.fit(train).evaluate(test, inplace=True)
            >>> outputs, coeffs, stats = wf_fit.extract_outputs()
            >>> # Now outputs includes both train and test observations
            >>> scored = wf_fit.evaluate(other_test, inplace=False)  # wf_fit unchanged
        """
        if inplace is None:
            import warnings

            warnings.warn(
                "WorkflowFit.evaluate() currently mutates the fit and returns it "
                "(inplace=True). The default will change to inplace=False, which "
                "returns an evaluated copy. Pass inplace=True to keep the current "
                "behaviour or inplace=False to opt in to the new one.",
                FutureWarning,
                stacklevel=2,
            )
            inplace = True
        if not inplace:
            import copy

            target = copy.copy(self)
            target.fit = copy.copy(self.fit)
            # Start from a clean evaluation slot so the copy does not report an
            # overwrite of a split it only inherited.
            target.fit.evaluation_data = {
                key: value
                for key, value in self.fit.evaluation_data.items()
                if key not in ("test_data", "test_predictions", "outcome_col", "original_test_data")
            }
            return target._evaluate_in_place(test_data, outcome_col)
        return self._evaluate_in_place(test_data, outcome_col)

    def _evaluate_in_place(
        self, test_data: pd.DataFrame, outcome_col: Optional[str] = None
    ) -> "WorkflowFit":
        """Attach the test split to ``self.fit`` (the mutating body of ``evaluate``)."""
        if (
            getattr(self.fit, "evaluation_data", None)
            and self.fit.evaluation_data.get("test_data") is not None
        ):
            import warnings

            warnings.warn(
                "WorkflowFit.evaluate() called again; previous test evaluation "
                "state will be overwritten. Copy the fit before a second "
                "evaluate() if you need to keep both results.",
                UserWarning,
                stacklevel=2,
            )

        # Apply preprocessing to test data
        if isinstance(self.pre, str):
            # Formula - pass data directly to model (forge() handles it)
            processed_test_data = test_data
        elif isinstance(self.pre, PreparedRecipe):
            # Recipe - apply fitted transformations

            # Check if recipe has lag steps that need historical context
            has_lag_steps = self._recipe_has_lag_steps(self.pre)

            # Only separate outcome if recipe was prepped WITHOUT outcome (per-group case)
            if self.recipe_prepped_without_outcome:
                # Per-group preprocessing: recipe prepped on predictors only
                # IMPORTANT: Preserve outcome column during baking

                # Detect outcome column if not provided
                if outcome_col is None:
                    # For supervised steps, get outcome from recipe; otherwise auto-detect
                    outcome_col = self.workflow._get_outcome_from_recipe(self.pre)
                    if outcome_col is None:
                        outcome_col = self.workflow._detect_outcome(test_data)

                # Check if outcome exists in test data
                if outcome_col in test_data.columns:
                    # Check if recipe has supervised steps that need outcome during bake
                    needs_outcome = self.workflow._recipe_requires_outcome(self.pre)

                    if needs_outcome:
                        # Bake with outcome included (for supervised feature selection)
                        if has_lag_steps and self._raw_training_data is not None:
                            processed_test_data = self._bake_with_lag_context(
                                test_data, outcome_col
                            )
                        else:
                            processed_test_data = self.pre.bake(test_data)
                    else:
                        # Separate outcome from predictors
                        outcome = test_data[outcome_col]
                        predictors = test_data.drop(columns=[outcome_col])

                        # Bake predictors only (with lag context if needed)
                        if has_lag_steps and self._raw_training_data is not None:
                            # Need to also prepare training data without outcome for context
                            train_predictors = self._raw_training_data.drop(
                                columns=[outcome_col], errors="ignore"
                            )
                            # Mirror bake_with_history: a column in the history
                            # but absent from the test frame (e.g. the nested
                            # group column, already stripped) must not survive
                            # the concat as NaN, or a group_by step treats the
                            # test rows as a NaN group and step_naomit drops them.
                            train_predictors = train_predictors.drop(
                                columns=[
                                    c
                                    for c in train_predictors.columns
                                    if c not in predictors.columns
                                ]
                            )
                            train_predictors["__is_test__"] = False
                            test_predictors = predictors.copy()
                            test_predictors["__is_test__"] = True
                            combined = pd.concat(
                                [train_predictors, test_predictors], ignore_index=True
                            )
                            baked_combined = self.pre.bake(combined)
                            if "__is_test__" in baked_combined.columns:
                                processed_predictors = baked_combined[
                                    baked_combined["__is_test__"] == True
                                ].copy()
                                processed_predictors = processed_predictors.drop(
                                    columns=["__is_test__"]
                                )
                            else:
                                processed_predictors = baked_combined.tail(len(predictors))
                            processed_predictors = processed_predictors.reset_index(drop=True)
                        else:
                            processed_predictors = self.pre.bake(predictors)

                        # H-W4: recombine with outcome using TAIL alignment.
                        # step_lag + step_naomit drops rows from the *start* of
                        # the test data (NaN-padded lag values), so the baked
                        # predictors correspond to the LAST N rows of the
                        # original outcome, not the first N. Front-trimming
                        # misaligned truth vs. prediction by the lag horizon.
                        processed_test_data = processed_predictors.copy()
                        if len(processed_predictors) <= len(outcome):
                            processed_test_data[outcome_col] = outcome.iloc[
                                -len(processed_predictors) :
                            ].values
                        else:
                            processed_test_data[outcome_col] = outcome.values
                else:
                    # No outcome in test data (prediction only scenario)
                    if has_lag_steps and self._raw_training_data is not None:
                        processed_test_data = self._bake_with_lag_context(test_data)
                    else:
                        processed_test_data = self.pre.bake(test_data)
            else:
                # Standard workflow: recipe prepped on all data including outcome
                # Bake normally (recipe expects outcome to be present)
                if has_lag_steps and self._raw_training_data is not None:
                    processed_test_data = self._bake_with_lag_context(test_data, outcome_col)
                else:
                    processed_test_data = self.pre.bake(test_data)
        else:
            raise ValueError(f"Unknown preprocessor type: {type(self.pre)}")

        # Delegate to the underlying ModelFit with both original and preprocessed data
        # Pass original test data so engines can access raw datetime/categorical values
        self.fit = self.fit.evaluate(processed_test_data, outcome_col, original_test_data=test_data)
        stamp_evaluation_predictions(self.fit, self.post)

        # For global fits, store test group values for plotting
        if self.is_global_fit and self.group_col and self.group_col in test_data.columns:
            self._test_group_values = test_data[[self.group_col]].copy()

        return self

    def extract_fit_parsnip(self) -> ModelFit:
        """
        Extract the underlying parsnip ModelFit.

        Returns:
            ModelFit object

        Examples:
            >>> model_fit = wf_fit.extract_fit_parsnip()
            >>> # Access underlying model
            >>> sklearn_model = model_fit.fit_data["model"]
        """
        return self.fit

    def extract_preprocessor(self) -> Any:
        """
        Extract the fitted preprocessor.

        Returns:
            Formula string or PreparedRecipe
        """
        return self.pre

    def extract_spec_parsnip(self) -> ModelSpec:
        """
        Extract the model specification.

        Returns:
            ModelSpec object
        """
        return self.workflow.spec

    def extract_outputs(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame outputs.

        Returns:
            Tuple of (outputs, coefficients, stats) DataFrames per
            .claude_plans/model_outputs.md specification

        Examples:
            >>> outputs, coefficients, stats = wf_fit.extract_outputs()
            >>>
            >>> # Outputs: observation-level results
            >>> print(outputs[["actuals", "fitted", "forecast", "split"]])
            >>>
            >>> # Coefficients: variable-level parameters
            >>> print(coefficients[["variable", "coefficient", "p_value"]])
            >>>
            >>> # Stats: model-level metrics by split
            >>> print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])])
        """
        outputs, coefficients, stats = self.fit.extract_outputs()

        # For global fits, replace the 'group' column with original group values
        if self.is_global_fit and self.group_col and "group" in outputs.columns:
            # Combine train and test group values
            if self._train_group_values is not None or self._test_group_values is not None:
                # Create combined group DataFrame indexed by original data indices
                all_group_values = []
                if self._train_group_values is not None:
                    all_group_values.append(self._train_group_values)
                if self._test_group_values is not None:
                    all_group_values.append(self._test_group_values)

                if all_group_values:
                    combined_groups = pd.concat(all_group_values)
                    # Map original indices to group values
                    # outputs index should match the original data indices
                    if len(outputs) == len(combined_groups):
                        outputs["group"] = combined_groups[self.group_col].values

        # Reorder columns for consistent ordering: date first, then core columns
        from py_parsnip.utils.output_ordering import (
            reorder_outputs_columns,
            reorder_coefficients_columns,
            reorder_stats_columns,
        )

        outputs = reorder_outputs_columns(outputs, group_col=None)
        coefficients = reorder_coefficients_columns(coefficients, group_col=None)
        stats = reorder_stats_columns(stats, group_col=None)
        if self.expected_signs:
            coefficients = attach_sign_columns(coefficients, self.expected_signs)

        return outputs, coefficients, stats

    def glance(self) -> pd.DataFrame:
        """One-row broom-style summary of the fitted model.

        Unpenalized ``linear_reg`` matches ``broom::glance.lm``. Other models
        widen the train rows of ``extract_outputs()``.
        """
        return broom_glance(self)

    def augment(self, new_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Original rows plus ``.pred`` / ``.resid`` (and intervals when available).

        ``new_data`` is preprocessed by this workflow before prediction. The
        returned frame keeps the original columns. When ``new_data`` is
        omitted, the stored training frame is used. The input is not modified.
        """
        return broom_augment(self, new_data=new_data)

    def selected_features(self) -> Dict[str, List[str]]:
        """Rollup of features retained by recipe selection steps (empty if none)."""
        pre = self.pre
        if hasattr(pre, "selected_features"):
            try:
                return pre.selected_features()
            except TypeError:
                return dict(pre.selected_features)
        return {}

    def extract_formula(self) -> str:
        """
        Extract the formula used for model fitting.

        Returns:
            Formula string (e.g., "y ~ x1 + x2")

        Examples:
            >>> wf_fit = workflow().add_formula("sales ~ price").add_model(spec).fit(train)
            >>> formula = wf_fit.extract_formula()
            >>> print(formula)
            'sales ~ price'
            >>>
            >>> # For recipes, returns auto-generated formula
            >>> rec = recipe().step_normalize()
            >>> wf_fit = workflow().add_recipe(rec).add_model(spec).fit(train)
            >>> formula = wf_fit.extract_formula()
            >>> print(formula)
            'y ~ x1 + x2 + x3'
        """
        if self.formula is None:
            raise ValueError("No formula stored in WorkflowFit")
        return self.formula

    def extract_preprocessed_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted preprocessor to data and return transformed data.

        This is a convenience function to get the preprocessed data that would
        be used by the model, useful for:
        - Inspecting transformed features
        - Understanding what the model actually sees
        - Debugging preprocessing pipelines
        - Manual analysis of transformed data

        Args:
            data: Data to preprocess (train or test data)

        Returns:
            DataFrame with preprocessing applied

        Examples:
            >>> # With formula
            >>> wf_fit = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(train)
            >>> train_transformed = wf_fit.extract_preprocessed_data(train)
            >>> test_transformed = wf_fit.extract_preprocessed_data(test)
            >>>
            >>> # With recipe
            >>> rec = recipe().step_normalize().step_dummy()
            >>> wf_fit = workflow().add_recipe(rec).add_model(spec).fit(train)
            >>> train_transformed = wf_fit.extract_preprocessed_data(train)
            >>>
            >>> # Inspect transformed columns
            >>> print(train_transformed.columns)
            >>> print(train_transformed.head())
        """
        if isinstance(self.pre, str):
            # Formula - use mold() to get preprocessed data
            from py_hardhat import mold

            molded = mold(self.pre, data)
            # Return predictors and outcomes combined
            result = molded.predictors.copy()
            # Add outcome column(s) if present
            if molded.outcomes is not None and not molded.outcomes.empty:
                for col in molded.outcomes.columns:
                    result[col] = molded.outcomes[col]
            return result
        elif isinstance(self.pre, PreparedRecipe):
            # Recipe - use bake()
            return self.pre.bake(data)
        else:
            raise ValueError(f"Unknown preprocessor type: {type(self.pre)}")

    def explain(
        self,
        data: pd.DataFrame,
        method: Literal["auto", "tree", "linear", "kernel"] = "auto",
        background_size: int = 100,
        background: Literal["sample", "kmeans"] = "sample",
        background_data: Optional[pd.DataFrame] = None,
        check_additivity: bool = True,
    ) -> pd.DataFrame:
        """
        Compute SHAP values to explain workflow predictions.

        Automatically applies recipe preprocessing before computing SHAP values.

        Args:
            data: Data to explain (unprocessed, will be preprocessed by recipe)
            method: Explainer method ("auto", "tree", "linear", or "kernel")
            background_size: Number of background samples for KernelExplainer
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (overrides background_size)
            check_additivity: Verify SHAP values sum to prediction - base_value

        Returns:
            DataFrame with SHAP values per variable per observation.
            Variables are the PREPROCESSED features (after recipe transformation).

        Examples:
            >>> # Workflow with recipe
            >>> from py_recipes import recipe
            >>> rec = recipe().step_normalize().step_pca(num_comp=5)
            >>> wf = workflow().add_recipe(rec).add_model(linear_reg())
            >>> wf_fit = wf.fit(train_data)
            >>>
            >>> # SHAP on transformed features (PCA components)
            >>> shap_df = wf_fit.explain(test_data)
            >>> print(shap_df["variable"].unique())  # ['PC1', 'PC2', ...]
        """
        from py_interpret import ShapEngine
        from py_recipes.recipe import PreparedRecipe

        # For workflows WITH recipes: apply preprocessing (creates polynomial features, etc.)
        # For workflows WITHOUT recipes (formula-only): pass raw data (preserves columns like 'country')
        if isinstance(self.pre, PreparedRecipe):
            # Has a recipe - must preprocess to create derived features (step_poly, step_pca, etc.)
            processed_data = self.extract_preprocessed_data(data)
            shap_df = ShapEngine.explain(
                fit=self.fit,
                data=processed_data,
                method=method,
                background_size=background_size,
                background=background,
                background_data=background_data,
                check_additivity=check_additivity,
            )
        else:
            # Formula-only workflow - pass raw data (forge will handle it)
            shap_df = ShapEngine.explain(
                fit=self.fit,
                data=data,
                method=method,
                background_size=background_size,
                background=background,
                background_data=background_data,
                check_additivity=check_additivity,
            )

        return shap_df

    def explain_plot(
        self,
        data: pd.DataFrame,
        plot_type: Literal["summary", "waterfall", "force", "dependence", "temporal"] = "summary",
        observation_id: Optional[int] = None,
        feature: Optional[str] = None,
        method: Literal["auto", "tree", "linear", "kernel"] = "auto",
        **kwargs,
    ):
        """
        Generate SHAP visualization for workflow predictions.

        Convenience method that combines explain() with visualization functions.
        Automatically handles recipe preprocessing before computing SHAP values.

        Args:
            data: Data to explain (unprocessed, will be preprocessed by recipe)
            plot_type: Type of visualization:
                - "summary": Global feature importance (beeswarm or bar)
                - "waterfall": Local explanation for single observation
                - "force": Interactive force plot for single observation
                - "dependence": Partial dependence for single feature
                - "temporal": SHAP values over time (requires date column)
            observation_id: Required for waterfall/force plots
            feature: Required for dependence plots (preprocessed feature name)
            method: SHAP explainer method ("auto", "tree", "linear", "kernel")
            **kwargs: Additional arguments passed to plotting function

        Returns:
            matplotlib Figure object (or HTML for force plot with matplotlib=False)

        Examples:
            >>> # Global feature importance for preprocessed features
            >>> fig = wf_fit.explain_plot(test_data, plot_type="summary")
            >>>
            >>> # For PCA workflow, features are "PC1", "PC2", etc.
            >>> fig = wf_fit.explain_plot(test_data, plot_type="dependence", feature="PC1")
        """
        from py_interpret.visualizations import (
            summary_plot,
            waterfall_plot,
            force_plot,
            dependence_plot,
            temporal_plot,
        )

        # Get SHAP values (with preprocessing applied)
        shap_df = self.explain(data, method=method)

        # Route to appropriate plot function
        if plot_type == "summary":
            # Extract plot_type_detail if provided (for summary plot variants: beeswarm or bar)
            plot_type_detail = kwargs.pop("plot_type_detail", "beeswarm")
            return summary_plot(shap_df, plot_type=plot_type_detail, **kwargs)

        elif plot_type == "waterfall":
            if observation_id is None:
                raise ValueError(
                    "observation_id required for waterfall plot. "
                    "Specify which observation to explain (e.g., observation_id=0)"
                )
            return waterfall_plot(shap_df, observation_id=observation_id, **kwargs)

        elif plot_type == "force":
            if observation_id is None:
                raise ValueError(
                    "observation_id required for force plot. "
                    "Specify which observation to explain (e.g., observation_id=0)"
                )
            return force_plot(shap_df, observation_id=observation_id, **kwargs)

        elif plot_type == "dependence":
            if feature is None:
                raise ValueError(
                    "feature required for dependence plot. "
                    "Specify which feature to analyze (e.g., feature='temperature')"
                )
            return dependence_plot(shap_df, feature=feature, **kwargs)

        elif plot_type == "temporal":
            if "date" not in data.columns:
                raise ValueError(
                    "Temporal plot requires 'date' column in data. "
                    "Ensure your data has a date/datetime column."
                )
            # Extract temporal_plot_type if provided (for temporal plot variants: line, area, bar)
            temporal_plot_type = kwargs.pop("temporal_plot_type", "line")
            return temporal_plot(shap_df, plot_type=temporal_plot_type, **kwargs)

        else:
            raise ValueError(
                f"Unknown plot_type: {plot_type}. "
                f"Must be 'summary', 'waterfall', 'force', 'dependence', or 'temporal'"
            )

    def explain_interactions(
        self,
        data: pd.DataFrame,
        background_size: int = 100,
        background: Literal["sample", "kmeans"] = "sample",
        background_data: Optional[pd.DataFrame] = None,
    ):
        """
        Compute SHAP interaction values for workflow predictions.

        Only works with tree-based models. Returns 3D array showing how
        preprocessed features interact.

        Args:
            data: Data to explain (unprocessed, will be preprocessed by recipe)
            background_size: Number of background samples
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (optional)

        Returns:
            3D numpy array of shape (n_observations, n_features, n_features)
            for preprocessed features

        Raises:
            NotImplementedError: If model doesn't support interaction values

        Examples:
            >>> # For workflow with PCA preprocessing
            >>> interactions = wf_fit.explain_interactions(test_data)
            >>> # Shape: (n_obs, n_pca_components, n_pca_components)
        """
        from py_interpret import ShapEngine

        # Apply preprocessing
        processed_data = self.extract_preprocessed_data(data)

        # Compute interactions
        return ShapEngine.explain_interactions(
            fit=self.fit,
            data=processed_data,
            background_size=background_size,
            background=background,
            background_data=background_data,
        )

    def sensitivity(
        self,
        data: pd.DataFrame,
        method: str = "pfi",
        variables: Optional[list] = None,
        target: Optional[str] = None,
        perturb: Optional[str] = None,
        history_buffer: Optional[pd.DataFrame] = None,
        exclude_deterministic: bool = True,
        **method_kwargs: Any,
    ):
        """
        Run a model sensitivity analysis on this fitted workflow.

        Computes how prediction outputs respond to perturbations in input
        variables. Recipe-aware: user-facing variable names like ``"sales"``
        are automatically resolved to their baked descendants
        (``sales_lag_7``, ``sales_rolling_28_mean``, ...) and the per-feature
        importances are rolled up to the user name.

        Supports every method in ``py_sensitivity.SUPPORTED_METHODS``:
        ``'pfi'``, ``'pdp'``, ``'pdp_2d'``, ``'ice'``, ``'ale'``,
        ``'ale_2d'``, ``'oat'``, ``'tornado'``, ``'elasticity'`` and
        ``'morris'``.

        Args:
            data: Evaluation DataFrame including the outcome column.
            method: Sensitivity method (default ``'pfi'``).
            variables: User-facing variable names to score. ``None`` = all
                resolvable, non-deterministic variables.
            target: Outcome column name (auto-inferred from formula if None).
            perturb: ``'baked'`` (default for PFI, fast) or ``'raw'``
                (perturbs raw inputs and re-bakes; required when downstream
                lag/rolling features must stay coherent).
            history_buffer: Required when ``perturb='raw'`` AND the workflow
                contains lag/rolling steps. Falls back to the workflow's
                stored ``_raw_training_data`` when None.
            exclude_deterministic: Drop calendar-derived features (Fourier /
                date / holiday) from the sweep. Default True.
            **method_kwargs: Forwarded to the engine. Common kwargs:
                ``n_repeats`` (int, default 10), ``sample_size`` (int),
                ``random_state`` (int), ``exclude_features`` (list[str]),
                ``n_jobs`` (int).

        Returns:
            ``SensitivityResult`` with tidy ``scores`` (and optionally
            ``curves``) DataFrames. See ``py_sensitivity.SensitivityResult``.

        Examples:
            >>> from py_workflows import workflow
            >>> from py_parsnip import linear_reg
            >>> wf = workflow().add_formula("sales ~ price + temp").add_model(linear_reg())
            >>> wf_fit = wf.fit(train_df)
            >>> result = wf_fit.sensitivity(test_df, method="pfi")
            >>> print(result.scores[["feature", "importance", "rank"]])
            >>>
            >>> # With recipe
            >>> from py_recipes import recipe
            >>> rec = recipe().step_normalize(["price", "temp"])
            >>> wf = workflow().add_recipe(rec).add_formula("sales ~ price + temp").add_model(linear_reg())
            >>> wf_fit = wf.fit(train_df)
            >>> result = wf_fit.sensitivity(test_df, variables=["price", "temp"])
        """
        from py_sensitivity import sensitivity as _sensitivity

        return _sensitivity(
            fit=self,
            data=data,
            method=method,
            variables=variables,
            target=target,
            perturb=perturb,
            history_buffer=history_buffer,
            exclude_deterministic=exclude_deterministic,
            **method_kwargs,
        )

    def save_mlflow(
        self,
        path: str,
        conda_env: Optional[Any] = None,
        signature: Optional[Any] = None,
        input_example: Optional[pd.DataFrame] = None,
        registered_model_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save workflow (preprocessing + model) to MLflow format.

        This method saves the complete workflow including recipe/formula
        preprocessing and fitted model to MLflow's standard format.

        Args:
            path: Directory path where model will be saved
            conda_env: Conda environment specification (optional)
            signature: Model signature for input/output schema validation.
                      Use "auto" to infer from input_example.
            input_example: Example input DataFrame for signature inference (optional)
            registered_model_name: Name to register model in MLflow Model Registry (optional)
            metadata: Additional custom metadata dict (optional)

        Returns:
            None

        Examples:
            >>> # Workflow with recipe
            >>> rec = recipe().step_normalize().step_pca(num_comp=5)
            >>> wf = workflow().add_recipe(rec).add_model(linear_reg())
            >>> wf_fit = wf.fit(train_data)
            >>>
            >>> # Save full pipeline
            >>> wf_fit.save_mlflow(
            ...     path="models/my_pipeline",
            ...     input_example=train_data.head(5),
            ...     signature="auto"
            ... )
            >>>
            >>> # Load and predict (recipe applied automatically)
            >>> from py_mlflow import load_model
            >>> loaded = load_model("models/my_pipeline")
            >>> predictions = loaded.predict(test_data)
        """
        from py_mlflow import save_model

        save_model(
            model=self,
            path=path,
            conda_env=conda_env,
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
            metadata=metadata,
        )


def _estimate_fit_calibrator(wf_fit: "WorkflowFit", calibration_frame: pd.DataFrame):
    """Fit the calibrator on predictions of ``calibration_frame``.

    The temporary fit has no postprocessor and no calibrator, so the scores
    are the model's own out-of-sample predictions.
    """
    method = wf_fit.post.calibrate
    bare = replace(wf_fit, post=None, calibrator=None)
    pred_type = "numeric" if method == "linear" else "prob"
    predictions = bare.predict(calibration_frame, type=pred_type)
    if wf_fit.formula is None or "~" not in wf_fit.formula:
        raise ValueError("calibration requires a formula with an outcome column")
    outcome = wf_fit.formula.split("~", 1)[0].strip()
    if outcome not in calibration_frame.columns:
        raise ValueError("calibration data is missing outcome column {!r}".format(outcome))
    if len(predictions) != len(calibration_frame):
        raise ValueError(
            "calibrator saw {} predictions for {} calibration rows".format(
                len(predictions), len(calibration_frame)
            )
        )
    return estimate_calibrator(
        method,
        predictions,
        calibration_frame[outcome].to_numpy(),
        positive_class=wf_fit.post.positive_class,
    )
