"""
ModelFit and NestedModelFit containers.

Conformal prediction lives in ``py_parsnip.conformal``. SHAP bridges live in
``py_parsnip.explain``. Sensitivity and MLflow bridges live in
``py_parsnip.optional_methods``. Methods on these classes are the public
surface and delegate to those modules.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Literal, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd

from py_parsnip.conformal import (
    add_conformal_intervals_to_outputs,
    create_sklearn_compatible_estimator,
    model_fit_conformal_predict,
    nested_conformal_predict,
    prepare_data_for_mapie,
    prepare_features_for_mapie,
)
from py_parsnip.explain import (
    model_fit_explain,
    model_fit_explain_interactions,
    model_fit_explain_plot,
    nested_explain,
)
from py_parsnip.optional_methods import (
    model_fit_save_mlflow,
    model_fit_sensitivity,
    nested_save_mlflow,
)
from py_parsnip.broom import augment as broom_augment
from py_parsnip.broom import glance as broom_glance
from py_parsnip.spec import ModelSpec
from py_parsnip.tidy import tidy_coefficients


def _restore_prediction_row_labels(
    predictions: Any, forged_index: pd.Index, input_index: pd.Index
) -> Any:
    """Relabel standard-path predictions with the surviving input rows' labels.

    ``forge()`` keeps the original index labels of the rows it retains (it only
    drops NaN-predictor rows), while most engines build their output with
    ``pd.DataFrame({".pred": ...})`` and therefore a fresh ``RangeIndex``. This
    puts the forged labels back so predictions align by label with the input
    frame — both when rows were dropped and for a non-RangeIndex input with no
    NaN. Only a positional (default ``RangeIndex``) prediction frame of the same
    length is relabelled; an engine that set its own index is left untouched.
    """
    if not isinstance(predictions, (pd.DataFrame, pd.Series)):
        return predictions
    n = len(predictions)
    idx = predictions.index
    if not (isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1):
        return predictions
    if len(forged_index) == n and forged_index.isin(input_index).all():
        target = forged_index
    elif len(input_index) == n:
        target = input_index
    else:
        return predictions
    if idx.equals(target):
        return predictions
    return predictions.set_axis(target, axis=0)


class _CloudPickled:
    """A ``fit_data`` value that plain pickle cannot store, held as cloudpickle bytes.

    A PyMC ``Model`` (kept by every PyMC engine under ``fit_data["model"]``)
    binds ``functools.partial`` methods that the standard pickler refuses
    (``'functools.partial' object has no attribute '__name__'``), so a fitted
    PyMC model could not be saved with ``pickle``/``joblib`` at all. cloudpickle
    stores it; ``ModelFit.__setstate__`` turns it back into the original object.
    """

    __slots__ = ("payload",)

    def __init__(self, payload: bytes):
        self.payload = payload

    def __getstate__(self):
        return self.payload

    def __setstate__(self, state):
        self.payload = state


def _cloudpickle_module():
    try:
        import cloudpickle
    except ImportError:  # pragma: no cover - joblib vendors a copy
        from joblib.externals import cloudpickle
    return cloudpickle


def _needs_cloudpickle(value: Any) -> bool:
    """True for objects of the PyMC package (a ``pm.Model``), which plain pickle refuses."""
    module = getattr(type(value), "__module__", "") or ""
    return module == "pymc" or module.startswith("pymc.")


@dataclass
class ModelFit:
    """
    Fitted model container.

    Unlike ModelSpec, ModelFit is MUTABLE and contains fitted artifacts.
    It stores everything needed for prediction and extraction.

    Attributes:
        spec: Original ModelSpec used for fitting
        fit_data: Dict containing engine-specific fitted objects
        blueprint: Blueprint from mold() for consistent prediction
        fit_time: Optional fit time in seconds
        evaluation_data: Dict storing evaluation results from evaluate()
        model_name: Optional name for this model
        model_group_name: Optional group name for organizing models

    Example:
        >>> fit = spec.fit(train_data, "sales ~ price")
        >>> fit = fit.evaluate(test_data)  # Add test data evaluation
        >>> predictions = fit.predict(test_data)
        >>> outputs, coefs, stats = fit.extract_outputs()
    """

    spec: ModelSpec
    fit_data: Dict[str, Any]
    blueprint: Any  # Blueprint from hardhat
    fit_time: Optional[float] = None
    evaluation_data: Dict[str, Any] = field(default_factory=dict)
    model_name: Optional[str] = None
    model_group_name: Optional[str] = None

    def __getstate__(self):
        state = self.__dict__.copy()
        fit_data = state.get("fit_data")
        if isinstance(fit_data, dict) and any(_needs_cloudpickle(v) for v in fit_data.values()):
            dumps = _cloudpickle_module().dumps
            state["fit_data"] = {
                k: _CloudPickled(dumps(v)) if _needs_cloudpickle(v) else v
                for k, v in fit_data.items()
            }
        return state

    def __setstate__(self, state):
        fit_data = state.get("fit_data")
        if isinstance(fit_data, dict) and any(
            isinstance(v, _CloudPickled) for v in fit_data.values()
        ):
            loads = _cloudpickle_module().loads
            state = dict(state)
            state["fit_data"] = {
                k: loads(v.payload) if isinstance(v, _CloudPickled) else v
                for k, v in fit_data.items()
            }
        self.__dict__.update(state)

    def __copy__(self):
        # A shallow copy shares ``fit_data`` (and its PyMC model) as before;
        # only pickling converts PyMC objects.
        new = type(self).__new__(type(self))
        new.__dict__.update(self.__dict__)
        return new

    def multi_predict(self, new_data: pd.DataFrame, type: str = "numeric", **grid):
        """Predict from several sub-models of this fit (``neighbors=`` or ``trees=``).

        See :func:`py_parsnip.multi_predict.multi_predict`.
        """
        from py_parsnip.multi_predict import multi_predict

        return multi_predict(self, new_data, type=type, **grid)

    def predict(
        self,
        new_data: pd.DataFrame,
        type: str = "numeric",
        prediction_data: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Predict on new data.

        Args:
            new_data: New data DataFrame
            type: Prediction type:
                - "numeric": Numeric predictions (regression)
                - "class": Class predictions (classification)
                - "prob": Class probabilities (classification)
                - "conf_int": Confidence intervals (if supported)
                - "quantile": Quantile forecasts (time series, requires alpha)
                - "posterior": Posterior samples (Bayesian models)
                - "predictive": Posterior predictive samples (Bayesian models)
            prediction_data: Original data before preprocessing (for hierarchical models
                that need access to group columns not in the model matrix)
            **kwargs: Additional keyword arguments stored in fit_data['predict_kwargs']
                for engine access. Supported kwargs:
                - alpha: float or list of floats for quantile predictions (0-1)
                - n_samples: int for Bayesian predictions

        Returns:
            DataFrame with predictions. On the standard (mold/forge) path the
            result is indexed by the ORIGINAL labels of the rows that were
            predicted: rows forge() drops for NaN predictors are absent, and a
            non-RangeIndex input keeps its labels, so
            ``df["p"] = fit.predict(df)[".pred"]`` aligns by label. Raw-path
            (time series) engines keep their own output index.

        Example:
            >>> predictions = fit.predict(test_data)
            >>> predictions.head()
                 .pred
            0   123.45
            1   234.56
        """
        from py_parsnip.engine_registry import get_engine
        from py_hardhat import forge
        import inspect

        # Store extra kwargs in fit_data for engine access (ModelFit is mutable)
        if kwargs:
            self.fit_data["_predict_kwargs"] = kwargs

        try:
            # Get engine
            engine = get_engine(self.spec.model_type, self.spec.engine)

            # Check if engine uses raw data (like Prophet)
            if hasattr(engine, "predict_raw"):
                # Engine handles data directly without forging
                # Pass alpha through for quantile predictions if provided
                predict_kwargs = {}
                if kwargs.get("alpha") is not None:
                    predict_kwargs["alpha"] = kwargs["alpha"]
                # Pass original prediction data so engines can recover
                # date columns that may have been removed by recipe baking.
                # Only pass if the engine's predict_raw accepts the kwarg.
                if prediction_data is not None:
                    predict_sig = inspect.signature(engine.predict_raw)
                    if "original_prediction_data" in predict_sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in predict_sig.parameters.values()
                    ):
                        predict_kwargs["original_prediction_data"] = prediction_data
                predictions = engine.predict_raw(self, new_data, type=type, **predict_kwargs)
            else:
                # Standard forging path
                forged = forge(new_data, self.blueprint)

                # Check if engine's predict method accepts prediction_data parameter
                # (needed for hierarchical models that need group column access)
                predict_sig = inspect.signature(engine.predict)
                predict_kwargs = {}
                if "prediction_data" in predict_sig.parameters:
                    # Pass prediction_data (original data before preprocessing)
                    # Use provided prediction_data or fall back to new_data
                    predict_kwargs["prediction_data"] = (
                        prediction_data if prediction_data is not None else new_data
                    )
                if "source_data" in predict_sig.parameters:
                    # Pre-forge frame. Hybrid submodels need the baked columns
                    # named by the formula, not the design-matrix names.
                    predict_kwargs["source_data"] = new_data
                if predict_kwargs:
                    predictions = engine.predict(self, forged, type=type, **predict_kwargs)  # type: ignore[arg-type]
                else:
                    predictions = engine.predict(self, forged, type=type)  # type: ignore[arg-type]

                # Engines build their output frame with a fresh RangeIndex.
                # Restore the ORIGINAL row labels of the rows that survived
                # forge() (which drops NaN-predictor rows but keeps labels), so
                # ``df["p"] = fit.predict(df)[".pred"]`` aligns by label.
                predictions = _restore_prediction_row_labels(
                    predictions, forged.predictors.index, new_data.index
                )

            # Warn if predictions have fewer rows than input (NaN rows dropped)
            if len(predictions) < len(new_data):
                dropped = len(new_data) - len(predictions)
                warnings.warn(
                    f"predict() returned {len(predictions)} predictions for "
                    f"{len(new_data)} input rows ({dropped} row(s) were excluded, "
                    f"likely due to NaN values in predictor columns).",
                    UserWarning,
                    stacklevel=2,
                )

            return predictions
        finally:
            # Clean up temporary kwargs
            if kwargs:
                self.fit_data.pop("_predict_kwargs", None)

    def update(
        self, new_data: pd.DataFrame, prediction_data: Optional[pd.DataFrame] = None
    ) -> "ModelFit":
        """
        Sequentially update the fitted Bayesian posterior with a new batch of
        data -- the current posterior becomes the prior for a fresh MCMC fit
        on just the new batch, instead of a full batch refit over the
        combined history.

        Only engines that implement ``update()`` support this. Currently that
        is the four py_bayes PyMC engines: ``linear_reg`` (``pymc`` /
        ``pymc_hierarchical``), ``poisson_bayes`` (``pymc``), and
        ``logistic_bayes`` (``pymc``). Other engines (including raw-path
        ``dynamic_reg``) raise ``NotImplementedError`` so the unsupported case
        is explicit rather than a silent no-op or an opaque ``AttributeError``.

        Args:
            new_data: New batch of data (same schema as the original training
                data -- includes the outcome column)
            prediction_data: Original unpreprocessed new batch, for engines
                that need it (mirrors ``predict()``'s ``prediction_data``)

        Returns:
            A NEW ModelFit with the updated posterior. The original ModelFit
            is left unchanged.

        Example:
            >>> fit = spec.fit(batch_1, "y ~ x1 + x2")
            >>> fit = fit.update(batch_2)  # posterior from batch_1 becomes the prior
        """
        from py_parsnip.engine_registry import get_engine
        from py_hardhat import forge

        engine = get_engine(self.spec.model_type, self.spec.engine)
        if not hasattr(engine, "update"):
            raise NotImplementedError(
                f"Sequential updating is not supported by the '{self.spec.engine}' "
                f"engine for model type '{self.spec.model_type}'. Supported: "
                f"linear_reg (pymc / pymc_hierarchical), poisson_bayes (pymc), "
                f"logistic_bayes (pymc). dynamic_reg does not implement update()."
            )

        molded_new = forge(new_data, self.blueprint, outcomes=True)
        new_fit_data = engine.update(
            self.spec,
            molded_new,
            self.fit_data,
            original_training_data=prediction_data if prediction_data is not None else new_data,
        )

        return replace(self, fit_data=new_fit_data, evaluation_data={})

    def extract_fit_engine(self) -> Any:
        """
        Extract the underlying fitted engine object.

        Returns:
            The fitted model object from the engine (e.g., sklearn model)

        Example:
            >>> sklearn_model = fit.extract_fit_engine()
            >>> sklearn_model.coef_
        """
        return self.fit_data.get("model")

    def evaluate(
        self,
        test_data: pd.DataFrame,
        outcome_col: Optional[str] = None,
        original_test_data: Optional[pd.DataFrame] = None,
    ) -> "ModelFit":
        """
        Evaluate model on test data with actuals.

        This method stores test predictions and actuals for later extraction
        via extract_outputs(). It enables comprehensive train/test metrics.

        Args:
            test_data: Test data DataFrame with actuals (may be preprocessed)
            outcome_col: Name of outcome column (auto-detected if None)
            original_test_data: Original test data before preprocessing (for raw values)

        Returns:
            Self (for method chaining)

        Example:
            >>> fit = spec.fit(train, "sales ~ price")
            >>> fit = fit.evaluate(test)  # test has 'sales' column
            >>> outputs, coefs, stats = fit.extract_outputs()  # Now has test metrics
        """
        if self.evaluation_data.get("test_data") is not None:
            warnings.warn(
                "ModelFit.evaluate() called again; previous test evaluation state "
                "will be overwritten. Copy the fit before a second evaluate() if "
                "you need to keep both results.",
                UserWarning,
                stacklevel=2,
            )

        # Copy before any alignment or storage. evaluation_data keeps these
        # frames, and engines later read them by reference; without the copy
        # that aliases the caller's DataFrame (C7).
        test_data = test_data.copy()
        if original_test_data is not None:
            original_test_data = original_test_data.copy()

        # Detect outcome column from blueprint if not provided
        if outcome_col is None:
            # For standard hardhat blueprints
            if hasattr(self.blueprint, "roles"):
                outcome_col = self.blueprint.roles.get("outcome", [None])[0]
            # For raw data models (Prophet, ARIMA) that use dict blueprints
            elif isinstance(self.blueprint, dict) and "outcome_name" in self.blueprint:
                outcome_col = self.blueprint["outcome_name"]
            # For other blueprints with outcome_name attribute
            elif hasattr(self.blueprint, "outcome_name"):
                outcome_col = self.blueprint.outcome_name
            else:
                raise ValueError("Cannot auto-detect outcome column. Please specify outcome_col.")

        # Strip one-hot encoding suffix from outcome column name
        # e.g., "species[setosa]" -> "species"
        if outcome_col and "[" in outcome_col:
            outcome_col = outcome_col.split("[")[0]

        if outcome_col not in test_data.columns:
            raise ValueError(f"Outcome column '{outcome_col}' not found in test_data")

        # Determine prediction type based on mode
        if self.spec.mode == "regression" or self.spec.mode == "censored":
            pred_type = "numeric"
        elif self.spec.mode == "classification":
            pred_type = "class"
        else:
            # Default to numeric for unknown mode
            pred_type = "numeric"

        # Make predictions on test data. predict() now carries the surviving
        # rows' original index labels; evaluation internals (and every engine's
        # extract_outputs) pair predictions with the reset/positional test frame
        # built below, so store them positionally as before.
        predictions = self.predict(test_data, type=pred_type)
        if isinstance(predictions, pd.DataFrame):
            predictions = predictions.reset_index(drop=True)

        # Align test_data with predictions when NaN rows were dropped during predict
        if len(predictions) < len(test_data):
            dropped = len(test_data) - len(predictions)
            warnings.warn(
                f"evaluate(): {dropped} test row(s) had NaN predictor values and "
                f"were excluded from predictions. Residuals will be computed on "
                f"{len(predictions)} of {len(test_data)} test rows.",
                UserWarning,
                stacklevel=2,
            )
            # Build a mask of rows with no NaN in predictor columns
            predictor_cols = [
                c
                for c in test_data.columns
                if c != outcome_col and not pd.api.types.is_datetime64_any_dtype(test_data[c])
            ]
            if predictor_cols:
                valid_mask = ~test_data[predictor_cols].isna().any(axis=1)
            else:
                # Fallback: keep first N rows (shouldn't happen in practice)
                valid_mask = pd.Series(
                    [True] * len(predictions) + [False] * dropped, index=test_data.index
                )
            # Verify mask count matches predictions; fall back to a TAIL slice
            # if not. P-2/BUG-002: recipes drop LEADING warm-up rows, so the
            # surviving predictions correspond to the trailing rows — head-slicing
            # the fallback would pair residuals with the wrong (early) rows.
            if valid_mask.sum() == len(predictions):
                test_data_aligned = test_data[valid_mask].reset_index(drop=True)
            else:
                # Fallback: take the LAST len(predictions) rows
                test_data_aligned = test_data.iloc[-len(predictions) :].reset_index(drop=True)
            # Also align original_test_data
            if original_test_data is not None and len(original_test_data) > len(predictions):
                if valid_mask.sum() == len(predictions) and len(original_test_data) == len(
                    test_data
                ):
                    original_test_data = original_test_data[valid_mask].reset_index(drop=True)
                else:
                    original_test_data = original_test_data.iloc[-len(predictions) :].reset_index(
                        drop=True
                    )
            test_data = test_data_aligned

        # Store evaluation results (including original test data for raw values)
        self.evaluation_data["test_data"] = test_data
        self.evaluation_data["test_predictions"] = predictions
        self.evaluation_data["outcome_col"] = outcome_col
        # Store original test data (defaults to test_data for consistency)
        self.evaluation_data["original_test_data"] = (
            original_test_data if original_test_data is not None else test_data
        )

        return self

    def extract_outputs(
        self, conformal_alpha: Optional[Union[float, list]] = None, conformal_method: str = "auto"
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract standardized three-DataFrame output.

        Args:
            conformal_alpha: Optional confidence level(s) for conformal prediction intervals.
                If provided, adds conformal interval columns to outputs DataFrame.
                Examples: 0.05 (95% intervals), [0.05, 0.1] (95% and 90% intervals)
            conformal_method: Conformal prediction method to use when conformal_alpha is provided.
                Options: 'auto', 'split', 'cv+', 'jackknife+', 'enbpi'
                Default: 'auto' (selects based on model type and data size)

        Returns:
            Tuple of (outputs, coefficients, stats) DataFrames

        The Outputs DataFrame contains observation-level results with:
        - date (for time series)
        - actuals: observed outcome where known
        - fitted: in-sample model prediction (equals ``predict()[".pred"]`` on train)
        - forecast: **combined actual/fitted series** — actuals where they exist,
          fitted/predicted values filling any remaining rows. This is the tested
          contract (``tests/test_architecture/test_output_consistency.py``), not
          "fitted on train / prediction on test". Downstream scoring of holdout
          error should use ``fitted`` (or ``evaluate()`` / ``.pred``), not
          ``forecast``.
        - residuals
        - split (train/test/forecast)
        - .pred_lower, .pred_upper (if conformal_alpha provided)

        Example:
            >>> # Standard output without conformal intervals
            >>> outputs, coefs, stats = fit.extract_outputs()
            >>> print(outputs)  # Observation-level results
            >>> print(coefs)  # Coefficients with p-values, CI
            >>> print(stats)  # Metrics by split

            >>> # Output with conformal intervals
            >>> outputs, coefs, stats = fit.extract_outputs(conformal_alpha=0.05)
            >>> print(outputs[['actuals', 'fitted', '.pred_lower', '.pred_upper']])
        """
        from py_parsnip.engine_registry import get_engine

        engine = get_engine(self.spec.model_type, self.spec.engine)
        outputs, coefficients, stats = engine.extract_outputs(self)

        # ARCH-01: enforce the three-DataFrame contract as a warn-only check.
        # The validator (defined on the Engine ABC) emits a UserWarning for
        # each contract violation but does not raise — it is a cheap defense
        # against engine drift (a new/edited engine returning the wrong
        # columns) that never blocks a successful extraction.
        try:
            engine._validate_extract_outputs(
                outputs,
                coefficients,
                stats,
                engine_label=f"{self.spec.model_type}/{self.spec.engine}",
            )
        except Exception as _validate_err:  # pragma: no cover - defensive only
            warnings.warn(
                f"extract_outputs() contract validation could not run for "
                f"{self.spec.model_type}/{self.spec.engine}: {_validate_err}",
                UserWarning,
                stacklevel=2,
            )

        # Add conformal prediction intervals if requested
        if conformal_alpha is not None:
            outputs = self._add_conformal_intervals_to_outputs(
                outputs, conformal_alpha, conformal_method
            )

        # Reorder columns for consistent ordering: date first, then core columns
        from py_parsnip.utils.output_ordering import (
            reorder_outputs_columns,
            reorder_coefficients_columns,
            reorder_stats_columns,
        )

        outputs = reorder_outputs_columns(outputs, group_col=None)
        coefficients = reorder_coefficients_columns(coefficients, group_col=None)
        stats = reorder_stats_columns(stats, group_col=None)

        return outputs, coefficients, stats

    def tidy(self) -> pd.DataFrame:
        """Broom-style coefficient table.

        Columns are ``term``, ``estimate``, ``std_error``, ``statistic``,
        and ``p_value``. Tree importances travel in the coefficient column
        and become ``estimate``. This reads ``extract_outputs()``; it is not
        a separate tidy implementation on every engine.
        """
        _outputs, coefficients, _stats = self.extract_outputs()
        return tidy_coefficients(coefficients)

    def glance(self) -> pd.DataFrame:
        """One-row broom-style model summary. See ``py_parsnip.glance``."""
        return broom_glance(self)

    def augment(self, new_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Training or ``new_data`` rows plus ``.pred`` / ``.resid``.

        Interval columns are included when this fit can produce them.
        See ``py_parsnip.augment``. The input frame is not modified.
        """
        return broom_augment(self, new_data=new_data)

    def _add_conformal_intervals_to_outputs(
        self, outputs: pd.DataFrame, conformal_alpha: Union[float, list], conformal_method: str
    ) -> pd.DataFrame:
        """
        Add conformal prediction intervals to outputs DataFrame.

        Internal method that computes conformal intervals for training data
        and merges them into the outputs DataFrame.

        Args:
            outputs: Outputs DataFrame from engine.extract_outputs()
            conformal_alpha: Confidence level(s) for conformal prediction
            conformal_method: Conformal prediction method

        Returns:
            Outputs DataFrame with conformal interval columns added
        """
        return add_conformal_intervals_to_outputs(
            self,
            outputs=outputs,
            conformal_alpha=conformal_alpha,
            conformal_method=conformal_method,
        )

    def conformal_predict(
        self,
        new_data: pd.DataFrame,
        alpha: Union[float, list] = 0.05,
        method: str = "auto",
        calibration_data: Optional[pd.DataFrame] = None,
        _prepared_recipe: Optional[Any] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate conformal prediction intervals.

        Conformal prediction provides distribution-free uncertainty quantification
        with finite-sample coverage guarantees. The intervals are valid under
        the exchangeability assumption (i.i.d. or specific time series methods).

        Parameters
        ----------
        new_data : DataFrame
            Test data for predictions
        alpha : float or list of float, default=0.05
            Significance level(s). 0.05 gives 95% prediction intervals.
            Can provide multiple values: [0.05, 0.1] for 95% and 90% intervals.
        method : str, default='auto'
            Conformal method to use:
            - 'auto': Automatically select based on model type and data size
            - 'split': Split conformal (O(1), best for large datasets)
            - 'cv+': Cross-validation+ (O(K), balanced approach)
            - 'jackknife+': Jackknife+ (O(n), data-efficient for small datasets)
            - 'enbpi': Ensemble Batch Prediction Intervals (block bootstrap for
              time-series-shaped data; requires an sklearn-compatible estimator,
              so it is *not* available for raw-path TS models — see Notes)
            - 'cqr': Conformalized Quantile Regression (for heteroscedastic data)
        calibration_data : DataFrame, optional
            Separate calibration dataset. If None, automatically splits from
            training data stored in fit_data.
        **kwargs : dict
            Additional arguments passed to MAPIE:
            - cv: Number of folds for CV+ (default: 5 for medium, 10 for large datasets)
            - n_resamplings: Number of bootstrap samples for EnbPI (default: 10)
            - n_jobs: Number of parallel jobs (default: -1, uses all CPUs)
            - random_state: Random seed for reproducibility

        Returns
        -------
        DataFrame
            Predictions with conformal intervals:
            - .pred: Point predictions
            - .pred_lower: Lower bound (single alpha) or .pred_lower_{coverage}
            - .pred_upper: Upper bound (single alpha) or .pred_upper_{coverage}
            - .conf_method: Method used
            - .conf_alpha: Significance level (single alpha only)
            - .conf_coverage: Target coverage = 1 - alpha (single alpha only)

        Examples
        --------
        Basic usage with automatic method selection:

        >>> from py_parsnip import linear_reg
        >>> spec = linear_reg()
        >>> fit = spec.fit(train_data, 'y ~ x1 + x2')
        >>> preds = fit.conformal_predict(test_data, alpha=0.05)
        >>> print(preds[['.pred', '.pred_lower', '.pred_upper']].head())

        Multiple confidence levels:

        >>> preds = fit.conformal_predict(test_data, alpha=[0.05, 0.1, 0.2])
        >>> # Returns 95%, 90%, and 80% intervals

        Time series with EnbPI:

        >>> from py_parsnip import prophet_reg
        >>> fit = prophet_reg().fit(ts_data, 'sales ~ date')
        >>> preds = fit.conformal_predict(
        ...     test_data,
        ...     method='enbpi',
        ...     n_resamplings=10
        ... )

        With explicit calibration set:

        >>> preds = fit.conformal_predict(
        ...     test_data,
        ...     calibration_data=calibration_set,
        ...     method='split'
        ... )

        Notes
        -----
        **Coverage Guarantees:**
        - Split, Jackknife-minmax: Exact 1-α coverage
        - CV+, Jackknife+: At least 1-2α coverage
        - EnbPI: Approximate 1-α for time series with distribution shifts

        **Method Selection Guidelines:**
        - Use 'split' for large datasets (n > 10k) or expensive models
        - Use 'cv+' for medium datasets (1k-10k)
        - Use 'jackknife+' for small datasets (< 1k)
        - Use 'enbpi' only for *standard-path* models that happen to be
          time-series-shaped (e.g. a tree/boosting model fit on lagged
          features). EnbPI's block bootstrap must refit the estimator on each
          resample, so it requires an sklearn-compatible ``fit``/``predict``
          interface. **Raw-path time series models** (prophet_reg, arima_reg,
          exp_smoothing, seasonal_reg, tbats_reg, theta_reg, croston_reg,
          stl_reg, varmax_reg, neural_prophet_reg, arima_boost, prophet_boost,
          recursive_reg) do *not* expose that interface — conformal_predict
          raises ``NotImplementedError`` for them. Use
          ``predict(type='conf_int')`` for their native intervals instead.
          ``method='auto'`` therefore never selects 'enbpi' for raw-path models.

        **Calibration Set Sizing:**
        - Aim for 1000+ samples when possible
        - Minimum 100 samples acceptable
        - Typically use 10-20% of training data

        References
        ----------
        - Vovk et al. (2005): Algorithmic Learning in a Random World
        - Barber et al. (2021): Predictive inference with the jackknife+
        - Xu & Xie (2021): Conformal Prediction Interval for Dynamic Time-Series
        - Romano et al. (2019): Conformalized Quantile Regression
        """
        return model_fit_conformal_predict(
            self,
            new_data=new_data,
            alpha=alpha,
            method=method,
            calibration_data=calibration_data,
            _prepared_recipe=_prepared_recipe,
            **kwargs,
        )

    def _prepare_data_for_mapie(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for MAPIE (features and outcome).

        Parameters
        ----------
        data : DataFrame
            Data with both features and outcome

        Returns
        -------
        X : DataFrame
            Features
        y : Series
            Outcome variable
        """
        return prepare_data_for_mapie(
            self,
            data=data,
        )

    def _prepare_features_for_mapie(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for MAPIE prediction.

        Parameters
        ----------
        data : DataFrame
            New data with features

        Returns
        -------
        X : DataFrame
            Features
        """
        return prepare_features_for_mapie(
            self,
            data=data,
        )

    def _create_sklearn_compatible_estimator(self) -> Any:
        """
        Create an sklearn-compatible estimator from the fitted model.

        This wraps the fitted engine model in an sklearn-compatible interface
        that MAPIE can use for refitting during calibration.

        Returns
        -------
        estimator
            sklearn-compatible estimator
        """
        return create_sklearn_compatible_estimator(
            self,
        )

    def summary(self) -> Optional[str]:
        """
        Get the statsmodels summary text (if available).

        For models fitted with statsmodels engine, returns the full summary
        output including coefficient table, diagnostic tests, and fit statistics.

        Returns:
            str: Full summary text if available (statsmodels engine)
            None: If summary not available (non-statsmodels engine)

        Examples:
            >>> # Fit with statsmodels engine
            >>> spec = linear_reg().set_engine("statsmodels")
            >>> fit = spec.fit(data, "y ~ x1 + x2")
            >>> print(fit.summary())
                                OLS Regression Results
            ==============================================================================
            Dep. Variable:                    y   R-squared:                       0.985
            Model:                          OLS   Adj. R-squared:                  0.984
            ...
        """
        return self.fit_data.get("summary_text", None)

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
        Compute SHAP values to explain model predictions.

        Uses SHAP (SHapley Additive exPlanations) to compute feature contributions
        for each observation. Auto-selects best explainer based on model type.

        Hybrid time-series fits (arima_boost, prophet_boost, ...) are routed to a
        per-component attribution path: the XGBoost residual booster is explained
        with genuine tree SHAP, while the trend is attributed on its own terms —
        real ARIMA exogenous coefficients where available, otherwise reported as a
        single undecomposed component flagged ``explainability_flag=
        "undecomposable_trend"`` (Prophet / exog-free ARIMA have no honest
        per-feature trend attribution). Such results carry extra
        ``attribution_path`` and ``explainability_flag`` columns.

        Args:
            data: Data to explain (must contain all features used in model)
            method: Explainer method:
                - "auto": Auto-select based on model type (default)
                - "tree": TreeExplainer (for tree-based models)
                - "linear": LinearExplainer (for linear models)
                - "kernel": KernelExplainer (model-agnostic, slower)
            background_size: Number of background samples for KernelExplainer
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (overrides background_size)
            check_additivity: Verify SHAP values sum to prediction - base_value

        Returns:
            DataFrame with SHAP values per variable per observation.
            Columns: observation_id, variable, shap_value, abs_shap, feature_value,
                     base_value, prediction, model, model_group_name

        Examples:
            >>> # Auto-select best explainer
            >>> shap_df = fit.explain(test_data)
            >>>
            >>> # Global feature importance
            >>> importance = shap_df.groupby("variable")["abs_shap"].mean()
            >>>
            >>> # Force specific method
            >>> shap_df = fit.explain(test_data, method="kernel")
        """
        return model_fit_explain(
            self,
            data=data,
            method=method,
            background_size=background_size,
            background=background,
            background_data=background_data,
            check_additivity=check_additivity,
        )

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
        Generate SHAP visualization for model interpretability.

        Convenience method that combines explain() with visualization functions.
        Supports 5 plot types for different analysis needs.

        Args:
            data: Data to explain
            plot_type: Type of visualization:
                - "summary": Global feature importance (beeswarm or bar)
                - "waterfall": Local explanation for single observation
                - "force": Interactive force plot for single observation
                - "dependence": Partial dependence for single feature
                - "temporal": SHAP values over time (requires date column)
            observation_id: Required for waterfall/force plots (which observation to explain)
            feature: Required for dependence plots (which feature to analyze)
            method: SHAP explainer method ("auto", "tree", "linear", "kernel")
            **kwargs: Additional arguments passed to plotting function:
                - summary: plot_type="beeswarm"|"bar", max_display=20
                - waterfall: max_display=10
                - force: matplotlib=False
                - dependence: interaction_feature="auto"
                - temporal: features=None, aggregation="mean", plot_type="line"

        Returns:
            matplotlib Figure object (or HTML for force plot with matplotlib=False)

        Raises:
            ValueError: If required arguments missing (e.g., observation_id for waterfall)

        Examples:
            >>> # Global feature importance
            >>> fig = fit.explain_plot(test_data, plot_type="summary")
            >>>
            >>> # Explain single prediction
            >>> fig = fit.explain_plot(test_data, plot_type="waterfall", observation_id=0)
            >>>
            >>> # Partial dependence
            >>> fig = fit.explain_plot(test_data, plot_type="dependence", feature="temperature")
            >>>
            >>> # Time series evolution
            >>> fig = fit.explain_plot(test_data, plot_type="temporal")
        """
        return model_fit_explain_plot(
            self,
            data=data,
            plot_type=plot_type,
            observation_id=observation_id,
            feature=feature,
            method=method,
            **kwargs,
        )

    def explain_interactions(
        self,
        data: pd.DataFrame,
        background_size: int = 100,
        background: Literal["sample", "kmeans"] = "sample",
        background_data: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """
        Compute SHAP interaction values showing feature pair interactions.

        Only works with tree-based models (rand_forest, decision_tree, boost_tree).
        Returns 3D array where interaction_values[i, j, k] is the interaction
        between features j and k for observation i.

        Args:
            data: Data to explain
            background_size: Number of background samples (for fallback methods)
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (optional)

        Returns:
            3D numpy array of shape (n_observations, n_features, n_features)

        Raises:
            NotImplementedError: If model type doesn't support interaction values

        Examples:
            >>> # Compute interactions for random forest
            >>> spec = rand_forest().set_mode('regression')
            >>> fit = spec.fit(train_data, 'y ~ x1 + x2 + x3')
            >>> interactions = fit.explain_interactions(test_data)
            >>>
            >>> # Get interaction between x1 and x2 for first observation
            >>> x1_x2_interaction = interactions[0, 0, 1]
        """
        return model_fit_explain_interactions(
            self,
            data=data,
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
        **method_kwargs: Any,
    ):
        """
        Run a model sensitivity analysis on this fit.

        Computes how prediction outputs respond to perturbations in input
        variables. Supports every method in
        ``py_sensitivity.SUPPORTED_METHODS``: ``'pfi'``, ``'pdp'``,
        ``'pdp_2d'``, ``'ice'``, ``'ale'``, ``'ale_2d'``, ``'oat'``,
        ``'tornado'``, ``'elasticity'`` and ``'morris'``.

        Args:
            data: Evaluation DataFrame including the outcome column.
            method: Sensitivity method (default ``'pfi'``).
            variables: User-facing variable names to score. ``None`` = all.
            target: Outcome column name (auto-inferred from formula if None).
            perturb: ``'baked'`` (default for PFI) or ``'raw'``.
            **method_kwargs: Forwarded to the engine. Common kwargs:
                - ``n_repeats`` (int, default 10) for PFI
                - ``sample_size`` (int) to subsample the eval data
                - ``random_state`` (int)
                - ``exclude_deterministic`` (bool)
                - ``exclude_features`` (list[str])

        Returns:
            ``SensitivityResult`` with tidy ``scores`` (and optionally
            ``curves``) DataFrames. See ``py_sensitivity.SensitivityResult``.

        Examples:
            >>> from py_parsnip import linear_reg
            >>> spec = linear_reg().set_engine("sklearn")
            >>> fit = spec.fit(train_df, "sales ~ price + temp")
            >>> result = fit.sensitivity(test_df, method="pfi")
            >>> print(result.scores[["feature", "importance", "rank"]])
        """
        return model_fit_sensitivity(
            self,
            data=data,
            method=method,
            variables=variables,
            target=target,
            perturb=perturb,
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
        Save model to MLflow format for versioning and deployment.

        This method provides a convenient way to persist the ModelFit object
        using MLflow's model format, which enables:
        - Model versioning and lineage tracking
        - Deployment to various serving platforms
        - Model registry integration
        - Reproducible model artifacts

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
            >>> # Basic save
            >>> fit = spec.fit(train_data, "y ~ x1 + x2")
            >>> fit.save_mlflow("models/my_model")
            >>>
            >>> # Save with auto signature and registry
            >>> fit.save_mlflow(
            ...     path="models/my_model",
            ...     input_example=train_data.head(5),
            ...     signature="auto",
            ...     registered_model_name="MyModel"
            ... )
            >>>
            >>> # Load later
            >>> from py_mlflow import load_model
            >>> loaded = load_model("models/my_model")
            >>> predictions = loaded.predict(test_data)
        """
        return model_fit_save_mlflow(
            self,
            path=path,
            conda_env=conda_env,
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
            metadata=metadata,
        )


@dataclass
class NestedModelFit:
    """
    Fitted model with separate fits for each group (panel/grouped modeling).

    This class is parallel to NestedWorkflowFit but operates at the ModelSpec level,
    enabling grouped/panel modeling without requiring workflow wrapper.
    It holds multiple fitted models, one per group, while maintaining a unified interface.

    Attributes:
        spec: Original ModelSpec specification
        group_col: Column name containing group identifiers
        group_fits: Dict mapping group values to ModelFit objects
        formula: Formula used for fitting
        group_train_data: Dict mapping group values to original training data (for date extraction)

    Examples:
        >>> spec = linear_reg()
        >>> nested_fit = spec.fit_nested(data, "sales ~ date", group_col="store_id")
        >>>
        >>> # Predict for all groups
        >>> predictions = nested_fit.predict(test_data)
        >>>
        >>> # Extract outputs with group column
        >>> outputs, coeffs, stats = nested_fit.extract_outputs()
        >>> print(outputs[["date", group_col, "actuals", "forecast"]])
    """

    spec: ModelSpec
    group_col: str
    group_fits: Dict[Any, ModelFit]
    formula: str
    group_train_data: Dict[Any, pd.DataFrame]

    def predict(
        self,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int"] = "numeric",
    ) -> pd.DataFrame:
        """
        Generate predictions for all groups.

        Automatically routes each row to the appropriate group model.

        Args:
            new_data: New data with group column
            type: Prediction type ("numeric", "conf_int", "pred_int", etc.)

        Returns:
            DataFrame with predictions and group column

        Raises:
            ValueError: If group_col not in new_data or no matching groups found

        Examples:
            >>> predictions = nested_fit.predict(test_data)
            >>> predictions = nested_fit.predict(test_data, type="conf_int")
        """
        if self.group_col not in new_data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in new_data")

        # Get predictions for each group
        all_predictions = []
        is_recursive = self.spec.model_type == "recursive_reg"

        for group, group_fit in self.group_fits.items():
            # Filter data for this group
            group_data = new_data[new_data[self.group_col] == group].copy()

            if len(group_data) == 0:
                continue  # Skip groups not in new_data

            # For recursive models, set date as index if needed
            if (
                is_recursive
                and "date" in group_data.columns
                and not isinstance(group_data.index, pd.DatetimeIndex)
            ):
                # Set date as index before removing group column (recursive models need this)
                group_data = group_data.set_index("date")
                group_data_no_group = group_data.drop(columns=[self.group_col])
            else:
                # Remove group column before prediction
                group_data_no_group = group_data.drop(columns=[self.group_col])

            # Get predictions
            group_preds = group_fit.predict(group_data_no_group, type=type)

            # Add group column back
            group_preds[self.group_col] = group

            all_predictions.append(group_preds)

        if len(all_predictions) == 0:
            raise ValueError("No matching groups found in new_data")

        # Combine predictions from all groups
        return pd.concat(all_predictions, ignore_index=True)

    def evaluate(
        self, test_data: pd.DataFrame, outcome_col: Optional[str] = None
    ) -> "NestedModelFit":
        """
        Evaluate all group models on test data.

        Args:
            test_data: Test data with actual outcomes and group column
            outcome_col: Name of outcome column (auto-detected if None)

        Returns:
            Self for method chaining

        Examples:
            >>> nested_fit = spec.fit_nested(train, "y ~ x", "store_id")
            >>> nested_fit = nested_fit.evaluate(test)
            >>> outputs, coeffs, stats = nested_fit.extract_outputs()
        """
        if self.group_col not in test_data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in test_data")

        # Evaluate each group model
        is_recursive = self.spec.model_type == "recursive_reg"

        for group, group_fit in self.group_fits.items():
            # Filter data for this group
            group_data = test_data[test_data[self.group_col] == group].copy()

            if len(group_data) == 0:
                continue  # Skip groups not in test_data

            # For recursive models, set date as index if needed
            if (
                is_recursive
                and "date" in group_data.columns
                and not isinstance(group_data.index, pd.DatetimeIndex)
            ):
                # Set date as index before removing group column (recursive models need this)
                group_data = group_data.set_index("date")
                group_data_no_group = group_data.drop(columns=[self.group_col])
            else:
                # Remove group column before evaluation
                group_data_no_group = group_data.drop(columns=[self.group_col])

            # Evaluate this group's model.
            # NOTE: this mutates self.group_fits in place (intentional; evaluate()
            # returns the updated ModelFit and we store it back by group key so that
            # subsequent extract_outputs() calls see the evaluation results).
            self.group_fits[group] = group_fit.evaluate(group_data_no_group, outcome_col)

        return self

    def glance(self) -> pd.DataFrame:
        """One-row-per-group broom-style summary. See ``py_parsnip.glance``."""
        return broom_glance(self)

    def augment(self, new_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Rows plus ``.pred`` columns. Pass ``new_data`` with the group column.

        See ``py_parsnip.augment``. The input frame is not modified.
        """
        return broom_augment(self, new_data=new_data)

    def extract_outputs(
        self, conformal_alpha: Optional[Union[float, list]] = None, conformal_method: str = "auto"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame outputs for all groups.

        Combines outputs from all group models and adds group column.

        Args:
            conformal_alpha: Optional confidence level(s) for conformal prediction intervals.
                If provided, adds per-group conformal interval columns to outputs DataFrame.
                Examples: 0.05 (95% intervals), [0.05, 0.1] (95% and 90% intervals)
            conformal_method: Conformal prediction method to use when conformal_alpha is provided.
                Options: 'auto', 'split', 'cv+', 'jackknife+', 'enbpi'
                Default: 'auto' (selects based on model type and data size per group)

        Returns:
            Tuple of (outputs, coefficients, stats) DataFrames
            - outputs: Includes group_col showing which group each row belongs to
            - coefficients: Includes group_col
            - stats: Includes group_col

        Examples:
            >>> # Standard output without conformal intervals
            >>> outputs, coefficients, stats = nested_fit.extract_outputs()
            >>>
            >>> # With per-group conformal intervals
            >>> outputs, coeffs, stats = nested_fit.extract_outputs(conformal_alpha=0.05)
            >>> print(outputs[['group', 'actuals', 'fitted', '.pred_lower', '.pred_upper']])
            >>>
            >>> # Filter to specific group
            >>> store_a_outputs = outputs[outputs[group_col] == "A"]
            >>>
            >>> # Compare metrics across groups
            >>> test_rmse = stats[
            ...     (stats["metric"] == "rmse") &
            ...     (stats["split"] == "test")
            ... ][[group_col, "value"]]
        """
        all_outputs = []
        all_coefficients = []
        all_stats = []

        for group, group_fit in self.group_fits.items():
            # Extract outputs for this group (with optional conformal intervals)
            outputs, coefficients, stats = group_fit.extract_outputs(
                conformal_alpha=conformal_alpha, conformal_method=conformal_method
            )

            # Preserve date information if available
            # This is needed for plot_forecast() to work
            if "date" not in outputs.columns:
                # Make a copy to avoid SettingWithCopyWarning
                outputs = outputs.copy()

                # Try to get training dates from stored original training data
                if hasattr(self, "group_train_data") and group in self.group_train_data:
                    train_data_orig = self.group_train_data[group]
                    if "date" in train_data_orig.columns:
                        train_dates = train_data_orig["date"].values
                        train_mask = outputs["split"] == "train"
                        if train_mask.sum() == len(train_dates):
                            outputs.loc[train_mask, "date"] = train_dates
                # Fallback: recover train dates from the per-group ModelFit itself.
                #
                # F-012 fix: the previous fallback was gated on ``group_fit.molded``,
                # an attribute that ModelFit never defines (it stores everything in
                # ``fit_data`` / ``evaluation_data``), so the branch was dead code and
                # nested outputs could silently lack a 'date' column. A per-group fit
                # records the date column name under ``fit_data['date_col']`` (the same
                # source used by predict() and conformal_predict()), and the training
                # frame it was fit on under one of the ``fit_data`` training-data keys
                # (or carries a DatetimeIndex). We read those real sources here.
                elif isinstance(getattr(group_fit, "fit_data", None), dict):
                    fit_data = group_fit.fit_data
                    train_mask = outputs["split"] == "train"
                    date_col_name = fit_data.get("date_col")

                    def _frame_dates(frame):
                        """Extract a date array from a training frame, or None."""
                        if not isinstance(frame, pd.DataFrame):
                            return None
                        # Named date column takes precedence (matches predict()/
                        # conformal_predict()), then a literal 'date' column, then a
                        # DatetimeIndex on the frame.
                        if isinstance(date_col_name, str) and date_col_name in frame.columns:
                            return frame[date_col_name].values
                        if "date" in frame.columns:
                            return frame["date"].values
                        if isinstance(frame.index, pd.DatetimeIndex):
                            return frame.index.values
                        return None

                    # Try each candidate training frame the engine may have stored,
                    # using the first that actually yields dates. (_baked_training_data
                    # is preprocessed and may have dropped the date column, so we must
                    # keep looking rather than commit to the first frame present.)
                    train_dates = None
                    for _key in ("original_training_data", "training_data", "_baked_training_data"):
                        train_dates = _frame_dates(fit_data.get(_key))
                        if train_dates is not None:
                            break

                    if train_dates is not None and train_mask.sum() == len(train_dates):
                        outputs.loc[train_mask, "date"] = train_dates

                # Try to get test dates from evaluation data
                if (
                    hasattr(group_fit, "evaluation_data")
                    and "test_data" in group_fit.evaluation_data
                ):
                    test_data = group_fit.evaluation_data["test_data"]
                    if "date" in test_data.columns:
                        test_dates = test_data["date"].values
                        test_mask = outputs["split"] == "test"
                        if test_mask.sum() == len(test_dates):
                            outputs.loc[test_mask, "date"] = test_dates
                    elif isinstance(test_data.index, pd.DatetimeIndex):
                        test_dates = test_data.index.values
                        test_mask = outputs["split"] == "test"
                        if test_mask.sum() == len(test_dates):
                            outputs.loc[test_mask, "date"] = test_dates

            # Add group column
            outputs[self.group_col] = group
            coefficients[self.group_col] = group
            stats[self.group_col] = group

            all_outputs.append(outputs)
            all_coefficients.append(coefficients)
            all_stats.append(stats)

        # Combine all groups (preserve dates if present)
        combined_outputs = pd.concat(all_outputs, ignore_index=True)
        combined_coefficients = pd.concat(all_coefficients, ignore_index=True)
        combined_stats = pd.concat(all_stats, ignore_index=True)

        # Reorder columns for consistent ordering: date first, group second, then core columns
        from py_parsnip.utils.output_ordering import (
            reorder_outputs_columns,
            reorder_coefficients_columns,
            reorder_stats_columns,
        )

        combined_outputs = reorder_outputs_columns(combined_outputs, group_col=self.group_col)
        combined_coefficients = reorder_coefficients_columns(
            combined_coefficients, group_col=self.group_col
        )
        combined_stats = reorder_stats_columns(combined_stats, group_col=self.group_col)

        return combined_outputs, combined_coefficients, combined_stats

    def conformal_predict(
        self,
        new_data: pd.DataFrame,
        alpha: Union[float, list] = 0.05,
        method: str = "auto",
        calibration_data: Optional[pd.DataFrame] = None,
        per_group_calibration: bool = True,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate conformal prediction intervals for all groups.

        This method performs per-group conformal prediction by default, where each
        group gets its own calibration set and conformal intervals. This respects
        group-specific patterns and heterogeneity.

        Parameters
        ----------
        new_data : DataFrame
            Test data for predictions with group column
        alpha : float or list of float, default=0.05
            Significance level(s). 0.05 gives 95% prediction intervals.
        method : str, default='auto'
            Conformal method to use (see ModelFit.conformal_predict for options)
        calibration_data : DataFrame, optional
            Separate calibration dataset with group column. If None, automatically
            splits from training data stored in group_fits.
        per_group_calibration : bool, default=True
            If True, each group gets its own calibration set (respects heterogeneity).
            If False, pools calibration data across groups (stronger assumptions).
        **kwargs : dict
            Additional arguments passed to conformal prediction

        Returns
        -------
        DataFrame
            Predictions with conformal intervals and group column:
            - .pred: Point predictions
            - .pred_lower: Lower bound
            - .pred_upper: Upper bound
            - .conf_method: Method used
            - .conf_alpha: Significance level
            - group_col: Group identifier

        Examples
        --------
        Basic per-group conformal prediction:

        >>> spec = linear_reg()
        >>> nested_fit = spec.fit_nested(train_data, 'y ~ x1 + x2', group_col='store_id')
        >>> preds = nested_fit.conformal_predict(test_data, alpha=0.05)
        >>> # Each store gets its own intervals

        With pooled calibration across groups:

        >>> preds = nested_fit.conformal_predict(
        ...     test_data,
        ...     alpha=0.05,
        ...     per_group_calibration=False
        ... )

        Multiple confidence levels per group:

        >>> preds = nested_fit.conformal_predict(
        ...     test_data,
        ...     alpha=[0.05, 0.1, 0.2]
        ... )

        Notes
        -----
        **Per-Group vs Pooled Calibration:**
        - per_group_calibration=True (default): Each group has separate coverage.
          Use when groups have different uncertainty patterns.
        - per_group_calibration=False: All groups share calibration data.
          Use when groups are similar and you need more calibration samples.

        **Method Selection:**
        - Time series groups automatically use EnbPI
        - Auto-selection considers group-level sample sizes
        """
        return nested_conformal_predict(
            self,
            new_data=new_data,
            alpha=alpha,
            method=method,
            calibration_data=calibration_data,
            per_group_calibration=per_group_calibration,
            **kwargs,
        )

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
        Compute SHAP values for all group models.

        Computes SHAP values separately for each group and combines results
        with group column for comparison across groups.

        Args:
            data: Data to explain (must include group column)
            method: Explainer method ("auto", "tree", "linear", or "kernel")
            background_size: Number of background samples for KernelExplainer
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (overrides background_size)
            check_additivity: Verify SHAP values sum to prediction - base_value

        Returns:
            DataFrame with SHAP values per variable per observation per group.
            Includes "group" column to identify which group each row belongs to.

        Examples:
            >>> # Compute SHAP for all groups
            >>> shap_df = nested_fit.explain(test_data)
            >>>
            >>> # Compare feature importance across groups
            >>> importance_by_group = shap_df.groupby(["group", "variable"])["abs_shap"].mean()
            >>> print(importance_by_group.unstack())
            >>>
            >>> # Filter to specific group
            >>> group_a_shap = shap_df[shap_df["group"] == "A"]
        """
        return nested_explain(
            self,
            data=data,
            method=method,
            background_size=background_size,
            background=background,
            background_data=background_data,
            check_additivity=check_additivity,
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
        Save nested model (per-group models) to MLflow format.

        This method saves all group models into a single MLflow model package,
        preserving the grouped structure for later restoration.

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
            >>> # Fit nested model
            >>> spec = linear_reg()
            >>> nested_fit = spec.fit_nested(data, "sales ~ date", group_col="store_id")
            >>>
            >>> # Save nested model
            >>> nested_fit.save_mlflow("models/store_models")
            >>>
            >>> # Load and predict
            >>> from py_mlflow import load_model
            >>> loaded = load_model("models/store_models")
            >>> predictions = loaded.predict(test_data)  # Routes to correct group models
        """
        return nested_save_mlflow(
            self,
            path=path,
            conda_env=conda_env,
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
            metadata=metadata,
        )


# pickle resolves classes as module.qualname. The public module stays
# py_parsnip.model_spec, which re-exports these classes.
ModelFit.__module__ = "py_parsnip.model_spec"
NestedModelFit.__module__ = "py_parsnip.model_spec"
