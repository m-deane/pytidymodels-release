"""
Hybrid ETS + XGBoost engine

This engine implements a two-stage hybrid forecasting model:
1. Stage 1: Fit ETS (Exponential Smoothing) to capture level, trend, and seasonal patterns
2. Stage 2: Fit XGBoost on ETS residuals to capture non-linear structure
3. Prediction: ets_pred + xgb_pred

The hybrid approach is effective when time series data has both exponential smoothing
patterns and complex non-linear residual structure. For best results, supply exogenous
features so that XGBoost can generalise to future periods.

Parameter mapping:
ETS (Stage 1): error, trend, season, damping, smooth_level, smooth_trend, smooth_seasonal,
               season_period -> statsmodels ETSModel (innovations state space ETS;
               ``error`` selects an explicit additive/multiplicative error term, which
               Holt-Winters-style ExponentialSmoothing cannot model)
XGBoost (Stage 2):
    trees         -> n_estimators
    tree_depth    -> max_depth
    learn_rate    -> learning_rate
    min_n         -> min_child_weight
    loss_reduction -> gamma
    sample_size   -> subsample
    mtry          -> colsample_bytree
    stop_iter     -> early_stopping_rounds
"""

import warnings
from typing import Dict, Any, List, Literal, Optional, Union

import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils import _parse_ts_formula, _expand_dot_notation, ensure_dates_for_fit


@register_engine("ets_boost", "hybrid_ets_xgboost")
class HybridETSBoostEngine(TimeSeriesEngine):
    """
    Hybrid ETS + XGBoost engine for time series forecasting.

    Stage 1 fits statsmodels ETSModel (the innovations-state-space ETS estimator,
    which models an explicit additive/multiplicative error term in addition to
    trend/seasonal — unlike Holt-Winters ExponentialSmoothing).
    Stage 2 fits XGBoost on the ETS in-sample residuals, optionally conditioned
    on user-supplied exogenous predictors.  Final predictions are the sum of
    both components.

    Parameter mapping:
    ETS parameters -> statsmodels ETSModel
    XGBoost parameters -> xgboost.XGBRegressor
        - trees          -> n_estimators
        - tree_depth     -> max_depth
        - learn_rate     -> learning_rate
        - min_n          -> min_child_weight
        - loss_reduction -> gamma
        - sample_size    -> subsample
        - mtry           -> colsample_bytree
        - stop_iter      -> early_stopping_rounds
    """

    param_map = {
        # ETS params
        "trend": "trend",
        "season": "seasonal",
        "damping": "damped_trend",
        "smooth_level": "smoothing_level",
        "smooth_trend": "smoothing_trend",
        "smooth_seasonal": "smoothing_seasonal",
        "season_period": "seasonal_periods",
        # XGBoost params
        "trees": "n_estimators",
        "tree_depth": "max_depth",
        "learn_rate": "learning_rate",
        "min_n": "min_child_weight",
        "loss_reduction": "gamma",
        "sample_size": "subsample",
        "mtry": "colsample_bytree",
        "stop_iter": "early_stopping_rounds",
    }

    # ------------------------------------------------------------------ #
    #  Standard path (not used — raw path only for TS engines)             #
    # ------------------------------------------------------------------ #

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for hybrid ETS+XGBoost — use fit_raw() instead."""
        raise NotImplementedError("HybridETSBoostEngine uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for hybrid ETS+XGBoost — use predict_raw() instead."""
        raise NotImplementedError("HybridETSBoostEngine uses predict_raw() instead of predict()")

    # ------------------------------------------------------------------ #
    #  Seasonal-period inference (overfit-safe defaults helper)            #
    # ------------------------------------------------------------------ #

    def _infer_seasonal_period(self, data: pd.DataFrame, inferred_date_col: str) -> Optional[int]:
        """Infer an ETS seasonal period from the date-column frequency.

        Used only when the central resolver turns the seasonal component ON but no
        ``seasonal_period`` was supplied, so we can honour the resolved seasonality
        instead of crashing. Reuses ``TimeSeriesEngine._infer_frequency`` (pd.infer_freq
        semantics) and maps the frequency family to a canonical period. Returns None when
        the frequency cannot be inferred (caller then disables seasonality with a warning).
        """
        try:
            if inferred_date_col == "__index__":
                dates = pd.Series(pd.to_datetime(data.index))
            elif inferred_date_col in data.columns:
                dates = pd.Series(pd.to_datetime(data[inferred_date_col]))
            else:
                return None
            freq = self._infer_frequency(dates)
            if not freq:
                return None
            f = str(freq).strip().upper()
            # Strip a leading multiplier (e.g. "2W-SUN" -> "W-SUN").
            i = 0
            while i < len(f) and (f[i].isdigit() or f[i] in "+-"):
                i += 1
            root = f[i:].split("-", 1)[0]
            if root.startswith(("A", "Y")):
                return 1  # yearly: no sub-year cycle
            if root.startswith("Q"):
                return 4
            # Minute/other sub-daily handled before the "M" monthly check.
            if root.startswith(("MIN", "MI")) or root == "T":
                return 7
            if root.startswith("M"):
                return 12
            if root.startswith("W"):
                return 52
            if root.startswith(("D", "B", "C")):
                return 7
            if root.startswith(("H", "S", "L", "U", "N")):
                return 7
            return None
        except Exception:
            return None

    # ------------------------------------------------------------------ #
    #  Raw path                                                            #
    # ------------------------------------------------------------------ #

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit hybrid ETS + XGBoost model using raw data.

        Strategy:
        1. Infer date column and parse formula
        2. Fit ETS model via statsmodels ExponentialSmoothing
        3. Compute ETS residuals
        4. Fit XGBoost on residuals (with exogenous variables if available)
        5. Store both fitted models and all metadata required for predict_raw()

        Args:
            spec: ModelSpec with ets_boost configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "sales ~ date" or "sales ~ date + x1 + x2")
            date_col: Name of date column, or '__index__' for DatetimeIndex
            original_training_data: Original training data before recipe preprocessing
                (used to recover date column if removed by recipe)

        Returns:
            Tuple of (fit_data dict, blueprint dict)
        """
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        from xgboost import XGBRegressor

        # ---------------------------------------------------------- #
        # 1. Resolve date column                                       #
        # ---------------------------------------------------------- #
        data, inferred_date_col = ensure_dates_for_fit(
            data,
            original_training_data,
            spec.args.get("date_col") if spec.args else None,
            date_col,
        )

        # ---------------------------------------------------------- #
        # 2. Parse formula                                             #
        # ---------------------------------------------------------- #
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        if not exog_vars:
            warnings.warn(
                "ets_boost fitted without exogenous variables. XGBoost residual "
                "correction trains on time index only, which is unreliable for "
                "out-of-sample forecasting. Consider using exp_smoothing instead "
                "for pure ETS.",
                UserWarning,
                stacklevel=2,
            )

        # ---------------------------------------------------------- #
        # 3. Build target series and exogenous array                   #
        # ---------------------------------------------------------- #
        if inferred_date_col == "__index__":
            y = data[outcome_name]
            exog = data[exog_vars] if exog_vars else None
        else:
            y = data.set_index(inferred_date_col)[outcome_name]
            exog = data.set_index(inferred_date_col)[exog_vars] if exog_vars else None

        args = spec.args

        # ---------------------------------------------------------- #
        # 4. Stage 1 — Fit ETS                                         #
        # ---------------------------------------------------------- #
        # Overfit-safe defaults: ``trend`` / ``seasonal`` are the ETS base-model components.
        # Read the SPEC arg names (``seasonal`` / ``seasonal_period``) first, falling back to
        # the legacy engine-internal aliases (``season`` / ``season_period``) for backward
        # compatibility. The central resolver fills ``trend`` / ``seasonal`` (None on short
        # series, "additive" once enough cycles exist) when unset; explicit user values win.
        trend = args.get("trend", None)
        # Spec arg is ``seasonal``; legacy engine read ``season`` — accept both.
        season = args.get("seasonal", args.get("season", None))
        # ETS error type ("add"/"mul") — models the innovation term itself (unlike
        # trend/seasonal, which are optional components, ETS always has an error term,
        # so this may never resolve to None). See ``ETSModel`` below.
        error = args.get("error", "add")
        damping = args.get("damping", False)
        smooth_level = args.get("smooth_level", None)
        smooth_trend = args.get("smooth_trend", None)
        smooth_seasonal = args.get("smooth_seasonal", None)
        # Spec arg is ``seasonal_period``; legacy engine read ``season_period`` — accept both.
        season_period = args.get("seasonal_period", args.get("season_period", None))

        # Normalise tidymodels component strings to statsmodels' short aliases. The resolver
        # (and the project convention) emits "additive"/"multiplicative"; statsmodels
        # ExponentialSmoothing only accepts "add"/"mul"/None. NEVER the forbidden "none".
        def _ets_component(value):
            if value is None:
                return None
            v = str(value).strip().lower()
            if v in ("additive", "add"):
                return "add"
            if v in ("multiplicative", "mul"):
                return "mul"
            if v in ("none", ""):
                return None
            return value

        trend = _ets_component(trend)
        season = _ets_component(season)
        # ``error`` is mandatory for ETSModel (never None) — fall back to "add" if
        # normalisation yields None (e.g. an unrecognised/empty value was passed).
        error = _ets_component(error) or "add"

        # statsmodels ExponentialSmoothing does not accept seasonal_period=None when a
        # seasonal component is requested. The resolver may turn ``seasonal`` on (medium/long
        # series) without a period being supplied; rather than crash (CONTRACT: never break a
        # fit), try to infer the period from the date frequency, and if that is unavailable
        # fall back to disabling the seasonal component with a warning.
        if season is not None and season_period is None:
            inferred_period = self._infer_seasonal_period(data, inferred_date_col)
            if inferred_period is not None and inferred_period >= 2:
                season_period = inferred_period
            else:
                warnings.warn(
                    "ets_boost resolved a seasonal component but no seasonal_period could "
                    "be supplied or inferred; disabling the seasonal component. Pass "
                    "seasonal_period=... explicitly to force a seasonal ETS.",
                    UserWarning,
                    stacklevel=2,
                )
                season = None

        ets_kwargs: Dict[str, Any] = {
            "error": error,
            "trend": trend,
            "seasonal": season,
            "damped_trend": damping,
        }
        if season_period is not None:
            ets_kwargs["seasonal_periods"] = season_period

        ets_model = ETSModel(y, **ets_kwargs)

        # ETSModel has no ExponentialSmoothing-style ``fit(smoothing_level=...)``
        # kwargs — fixing a smoothing parameter instead requires fit_constrained()
        # with a {param_name: value} constraint dict.
        ets_constraints: Dict[str, Any] = {}
        if smooth_level is not None:
            ets_constraints["smoothing_level"] = smooth_level
        if smooth_trend is not None:
            ets_constraints["smoothing_trend"] = smooth_trend
        if smooth_seasonal is not None:
            ets_constraints["smoothing_seasonal"] = smooth_seasonal

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ets_constraints:
                fitted_ets = ets_model.fit_constrained(ets_constraints, disp=False)
            else:
                fitted_ets = ets_model.fit(disp=False)

        ets_fitted = fitted_ets.fittedvalues.values
        ets_residuals = y.values - ets_fitted

        # ---------------------------------------------------------- #
        # 5. Stage 2 — Fit XGBoost on ETS residuals                   #
        # ---------------------------------------------------------- #
        if exog is not None:
            X_boost = exog.values
        else:
            X_boost = np.arange(len(y)).reshape(-1, 1)

        y_boost = ets_residuals

        seed = args.get("seed", None)
        stop_iter = args.get("stop_iter", None)

        # Overfit-safe defaults: read the (already-resolved) spec.args directly — the central
        # resolver fills any unset (None) knob with a conservative freq/length-aware value
        # before this engine runs, so we MUST NOT re-impose a library overfit default here.
        xgb_params: Dict[str, Any] = {
            "n_estimators": args.get("trees"),
            "max_depth": args.get("tree_depth"),
            "learning_rate": args.get("learn_rate"),
            "min_child_weight": args.get("min_n"),
            "gamma": args.get("loss_reduction"),
            "subsample": args.get("sample_size"),
            "colsample_bytree": args.get("mtry"),
            "random_state": seed,
            "verbosity": 0,
        }
        xgb_params = {
            k: v
            for k, v in xgb_params.items()
            if v is not None or k in ("random_state", "verbosity")
        }

        # One thread inside an outer parallel_map worker, like arima_boost's XGBoost stage.
        xgb_params = self.apply_ensemble_n_jobs(xgb_params, spec, "xgboost", n_rows=len(X_boost))

        xgb_model = XGBRegressor(**xgb_params)

        # Early stopping requires a validation set
        if stop_iter is not None and stop_iter > 0:
            n_val = max(1, int(len(X_boost) * 0.1))
            X_tr, X_val = X_boost[:-n_val], X_boost[-n_val:]
            y_tr, y_val = y_boost[:-n_val], y_boost[-n_val:]
            try:
                xgb_model.set_params(early_stopping_rounds=stop_iter)
                xgb_model.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
            # F-102: re-raise programming errors before the broad catch
            except (NameError, AttributeError, ImportError, SyntaxError):
                raise
            except Exception:
                # Fall back to fitting without early stopping
                xgb_model = XGBRegressor(**xgb_params)
                xgb_model.fit(X_boost, y_boost)
        else:
            xgb_model.fit(X_boost, y_boost)

        xgb_fitted = xgb_model.predict(X_boost)

        # ---------------------------------------------------------- #
        # 6. Combine                                                   #
        # ---------------------------------------------------------- #
        final_fitted = ets_fitted + xgb_fitted
        actuals = y.values
        final_residuals = actuals - final_fitted

        if inferred_date_col == "__index__":
            dates = data.index.values
        else:
            dates = data[inferred_date_col].values

        # ---------------------------------------------------------- #
        # 7. Build fit_data and blueprint                              #
        # ---------------------------------------------------------- #
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "ets_kwargs": ets_kwargs,
            "fit_kwargs": ets_constraints,
            "xgb_params": xgb_params,
        }

        fit_data = {
            "ets_model": fitted_ets,
            "xgb_model": xgb_model,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "ets_kwargs": ets_kwargs,
            "n_obs": len(y),
            "y_train": actuals,
            "ets_fitted": ets_fitted,
            "xgb_fitted": xgb_fitted,
            "fitted": final_fitted,
            "residuals": final_residuals,
            "dates": dates,
            "xgb_params": xgb_params,
            "stop_iter": stop_iter,
        }

        return fit_data, blueprint

    # ------------------------------------------------------------------ #
    #  Predictions                                                         #
    # ------------------------------------------------------------------ #

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted hybrid ETS + XGBoost model.

        Strategy:
        1. Forecast ETS forward h steps
        2. Build XGBoost feature matrix (exogenous or time index)
        3. Combine: ets_pred + xgb_pred

        For type="conf_int", ETS simulation intervals are returned centred
        on the combined (ETS + XGBoost) point forecast.

        Args:
            fit: ModelFit containing fitted ETS and XGBoost models
            new_data: DataFrame with same structure as training data
            type: Prediction type
                - "numeric": Point forecasts
                - "conf_int": Confidence intervals (ETS-based, centred on hybrid mean)
            alpha: Significance level for conf_int (default 0.05, i.e., 95% CI)

        Returns:
            DataFrame with .pred (and .pred_lower/.pred_upper for conf_int)
        """
        if type not in ("numeric", "conf_int"):
            raise ValueError(f"ets_boost supports type='numeric' and type='conf_int', got '{type}'")

        fitted_ets = fit.fit_data["ets_model"]
        xgb_model = fit.fit_data["xgb_model"]
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]
        n_obs = fit.fit_data["n_obs"]

        n_periods = len(new_data)

        # ---- Exogenous features for XGBoost ----
        if exog_vars:
            missing = [v for v in exog_vars if v not in new_data.columns]
            if missing:
                raise ValueError(
                    f"Exogenous variables {missing} not found in new_data. "
                    f"Required: {exog_vars}"
                )
            exog_new = new_data[exog_vars]
            X_boost = exog_new.values
        else:
            exog_new = None
            X_boost = np.arange(n_obs, n_obs + n_periods).reshape(-1, 1)

        xgb_forecast = xgb_model.predict(X_boost)

        # ---- Date index helper ----
        if date_col == "__index__":
            date_index = new_data.index
        elif date_col in new_data.columns:
            date_index = new_data[date_col]
        else:
            date_index = None

        # ---- ETS forecast ----
        if type == "conf_int":
            ci_alpha = alpha if alpha is not None else 0.05

            # Use simulate for prediction intervals (statsmodels ETSModel). anchor="end"
            # is required so the simulation starts forecasting after the end of the
            # training sample (ETSModel defaults to anchoring at the start otherwise).
            try:
                sim = fitted_ets.simulate(
                    nsimulations=n_periods,
                    anchor="end",
                    repetitions=500,
                    random_errors="bootstrap",
                )
                ets_mean = sim.mean(axis=1).values
                ets_lower = np.quantile(sim.values, ci_alpha / 2, axis=1)  # type: ignore[operator]
                ets_upper = np.quantile(sim.values, 1 - ci_alpha / 2, axis=1)  # type: ignore[operator]
            # F-102: re-raise programming errors before the broad catch
            except (NameError, AttributeError, ImportError, SyntaxError):
                raise
            except Exception as exc:
                # F2: ETS simulation failed. Do NOT fabricate an interval —
                # a flat 10%-of-mean band ignores ci_alpha and would be
                # presented as a real prediction interval. Emit the point
                # forecast and NaN bounds so callers can detect that
                # intervals are genuinely unavailable.
                warnings.warn(
                    f"[ets_boost] ETS simulate() failed ({exc}); prediction "
                    "intervals are unavailable for this forecast. Returning "
                    "the point forecast with NaN interval bounds.",
                    UserWarning,
                    stacklevel=2,
                )
                ets_mean = fitted_ets.forecast(steps=n_periods).values
                ets_lower = np.full(n_periods, np.nan)
                ets_upper = np.full(n_periods, np.nan)

            combined_mean = ets_mean + xgb_forecast
            # Centre intervals on the hybrid point forecast
            combined_lower = ets_lower + xgb_forecast
            combined_upper = ets_upper + xgb_forecast

            result = pd.DataFrame(
                {
                    ".pred": combined_mean,
                    ".pred_lower": combined_lower,
                    ".pred_upper": combined_upper,
                }
            )

            if date_index is not None:
                result.index = date_index

            return result

        # type == "numeric"
        ets_forecast = fitted_ets.forecast(steps=n_periods).values
        final_forecast = ets_forecast + xgb_forecast

        result = pd.DataFrame({".pred": final_forecast})
        if date_index is not None:
            result.index = date_index

        return result

    # ------------------------------------------------------------------ #
    #  extract_outputs                                                     #
    # ------------------------------------------------------------------ #

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - outputs: Observation-level results with actuals, ets_fitted, xgb_fitted,
              fitted (combined), forecast, residuals, split
            - coefficients: ETS smoothing parameters (alpha, beta, gamma, phi)
            - stats: Model-level metrics, ETS information criteria, XGBoost
              hyperparameters, date ranges
        """
        fitted_ets = fit.fit_data["ets_model"]
        xgb_model = fit.fit_data["xgb_model"]

        y_train = fit.fit_data.get("y_train")
        ets_fitted = fit.fit_data.get("ets_fitted")
        xgb_fitted_train = fit.fit_data.get("xgb_fitted")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        dates = fit.fit_data.get("dates")
        xgb_params = fit.fit_data.get("xgb_params", {})

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else ""

        outputs_list = []

        # ---------------------------------------------------------- #
        # 1. OUTPUTS — training split                                  #
        # ---------------------------------------------------------- #
        if y_train is not None and fitted is not None:
            n = len(fitted)

            y_aligned = (
                np.asarray(y_train)[-n:] if len(np.asarray(y_train)) > n else np.asarray(y_train)
            )

            train_dates = dates if dates is not None else np.arange(len(y_train))
            train_dates = np.asarray(train_dates)
            if len(train_dates) > n:
                train_dates = train_dates[-n:]

            res = (
                np.asarray(residuals)[-n:]
                if residuals is not None and len(np.asarray(residuals)) > n
                else (
                    np.asarray(residuals)
                    if residuals is not None
                    else y_aligned - np.asarray(fitted)
                )
            )

            ets_aligned = (
                np.asarray(ets_fitted)[-n:]
                if ets_fitted is not None and len(np.asarray(ets_fitted)) > n
                else ets_fitted
            )
            xgb_aligned = (
                np.asarray(xgb_fitted_train)[-n:]
                if xgb_fitted_train is not None and len(np.asarray(xgb_fitted_train)) > n
                else xgb_fitted_train
            )

            train_df = pd.DataFrame(
                {
                    "date": train_dates,
                    "actuals": y_aligned,
                    "ets_fitted": ets_aligned,
                    "xgb_fitted": xgb_aligned,
                    "fitted": fitted,
                    "forecast": fitted,
                    "residuals": res,
                    "split": "train",
                }
            )
            train_df["model"] = model_name
            train_df["model_group_name"] = model_group_name
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # ---------------------------------------------------------- #
        # 2. OUTPUTS — test split (if evaluate() was called)           #
        # ---------------------------------------------------------- #
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]
            date_col = fit.fit_data["date_col"]
            exog_vars = fit.fit_data.get("exog_vars", [])

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            # Resolve test dates
            test_dates = None
            if date_col == "__index__" and isinstance(test_data.index, pd.DatetimeIndex):
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                for col in test_data.columns:
                    if pd.api.types.is_datetime64_any_dtype(test_data[col]):
                        test_dates = test_data[col].values
                        break

            if test_dates is None:
                test_dates = np.arange(len(test_actuals))

            # Compute per-component test values
            test_ets_fitted = None
            test_xgb_fitted = None
            n_periods = len(test_data)

            try:
                test_ets_fitted = fitted_ets.forecast(steps=n_periods).values

                if exog_vars:
                    missing = [v for v in exog_vars if v not in test_data.columns]
                    if not missing:
                        X_boost_test = test_data[exog_vars].values
                    else:
                        n_obs = fit.fit_data["n_obs"]
                        X_boost_test = np.arange(n_obs, n_obs + n_periods).reshape(-1, 1)
                else:
                    n_obs = fit.fit_data["n_obs"]
                    X_boost_test = np.arange(n_obs, n_obs + n_periods).reshape(-1, 1)

                test_xgb_fitted = xgb_model.predict(X_boost_test)

            # F-102: re-raise programming errors before the broad catch
            except (NameError, AttributeError, ImportError, SyntaxError):
                raise
            except Exception as exc:
                warnings.warn(
                    f"[ets_boost] Component recomputation for test split failed: {exc}",
                    UserWarning,
                    stacklevel=2,
                )

            # Align all arrays to prediction length
            n_test = len(test_predictions)

            def _trim(arr, n):
                arr = np.asarray(arr)
                return arr[-n:] if len(arr) > n else arr

            test_actuals_al = _trim(test_actuals, n_test)
            test_dates_al = _trim(test_dates, n_test)
            test_residuals_al = _trim(test_residuals, n_test)

            test_ets_val = _trim(test_ets_fitted, n_test) if test_ets_fitted is not None else np.nan
            test_xgb_val = _trim(test_xgb_fitted, n_test) if test_xgb_fitted is not None else np.nan

            test_df = pd.DataFrame(
                {
                    "date": test_dates_al,
                    "actuals": test_actuals_al,
                    "ets_fitted": test_ets_val,
                    "xgb_fitted": test_xgb_val,
                    "fitted": test_predictions,
                    "forecast": test_predictions,
                    "residuals": test_residuals_al,
                    "split": "test",
                }
            )
            test_df["model"] = model_name
            test_df["model_group_name"] = model_group_name
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Convert date column to datetime if possible
        if "date" in outputs.columns and len(outputs) > 0:
            try:
                outputs["date"] = pd.to_datetime(outputs["date"])
            except (ValueError, TypeError):
                pass

        # ---------------------------------------------------------- #
        # 3. COEFFICIENTS — ETS smoothing parameters                   #
        # ---------------------------------------------------------- #
        coef_rows = []

        # statsmodels ETSResults exposes parameters as a positional ``params`` array
        # paired with a ``param_names`` list (not a name-keyed dict) — zip them into a
        # dict. fit_constrained() suffixes any fixed parameter's name with " (fixed)",
        # so strip that back off to keep the lookup keys below stable either way.
        _param_names = list(getattr(fitted_ets, "param_names", None) or [])
        _param_values = getattr(fitted_ets, "params", None)
        if _param_values is not None and _param_names:
            ets_params = {
                name.split(" (")[0]: value
                for name, value in zip(_param_names, np.asarray(_param_values))
            }
        else:
            ets_params = {}

        # Scalar smoothing / damping parameters to expose as coefficients
        scalar_param_labels = {
            "smoothing_level": "alpha_level",
            "smoothing_trend": "beta_trend",
            "smoothing_seasonal": "gamma_seasonal",
            "damping_trend": "phi_damping",
            "initial_level": "initial_level",
            "initial_trend": "initial_trend",
        }

        for param_key, label in scalar_param_labels.items():
            val = ets_params.get(param_key, None)
            if val is None:
                continue
            try:
                fval = float(val)
                # Skip NaN entries (e.g., damping_trend when damping=False)
                if np.isnan(fval):
                    continue
                coef_rows.append(
                    {
                        "variable": f"ets_{label}",
                        "coefficient": fval,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )
            except (TypeError, ValueError):
                pass

        coefficients = pd.DataFrame(coef_rows)
        coefficients["model"] = model_name
        coefficients["model_group_name"] = model_group_name
        coefficients["group"] = "global"

        # ---------------------------------------------------------- #
        # 4. STATS                                                     #
        # ---------------------------------------------------------- #
        stats_rows = []

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(y_train, fitted)
            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

            if residuals is not None and len(residuals) > 0:
                resid_diag = self._calculate_residual_diagnostics(residuals)
                for metric_name, value in resid_diag.items():
                    stats_rows.append(
                        {
                            "metric": metric_name,
                            "value": value,
                            "split": "train",
                        }
                    )

        # Test metrics
        if "test_predictions" in fit.evaluation_data:
            _td = fit.evaluation_data["test_data"]
            _oc = fit.evaluation_data["outcome_col"]
            _tp = fit.evaluation_data["test_predictions"]
            _ta = _td[_oc].values
            _tf = _tp[".pred"].values
            test_metrics = self._calculate_metrics(_ta, _tf)
            for metric_name, value in test_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "test",
                    }
                )

        # Model metadata
        blueprint = fit.blueprint
        ets_kwargs = fit.fit_data.get("ets_kwargs", {})

        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.get("formula", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {"metric": "model_type", "value": "ets_boost", "split": ""},
                {
                    "metric": "ets_error",
                    "value": str(ets_kwargs.get("error", None)),
                    "split": "",
                },
                {
                    "metric": "ets_trend",
                    "value": str(ets_kwargs.get("trend", None)),
                    "split": "",
                },
                {
                    "metric": "ets_seasonal",
                    "value": str(ets_kwargs.get("seasonal", None)),
                    "split": "",
                },
                {
                    "metric": "ets_damped_trend",
                    "value": str(ets_kwargs.get("damped_trend", False)),
                    "split": "",
                },
                {
                    "metric": "ets_seasonal_periods",
                    "value": str(ets_kwargs.get("seasonal_periods", None)),
                    "split": "",
                },
            ]
        )

        # ETS information criteria
        for attr in ("aic", "bic", "aicc"):
            val = getattr(fitted_ets, attr, None)
            if val is not None:
                try:
                    stats_rows.append(
                        {
                            "metric": f"ets_{attr}",
                            "value": float(val),
                            "split": "",
                        }
                    )
                except (TypeError, ValueError):
                    pass

        stats_rows.append(
            {
                "metric": "n_obs_train",
                "value": fit.fit_data.get("n_obs", 0),
                "split": "train",
            }
        )

        # XGBoost hyperparameters
        for param_name, param_value in xgb_params.items():
            if param_name not in ("random_state", "verbosity"):
                stats_rows.append(
                    {
                        "metric": f"xgb_{param_name}",
                        "value": param_value,
                        "split": "",
                    }
                )

        # Date range metadata
        if dates is not None and len(dates) > 0:
            stats_rows.extend(
                [
                    {
                        "metric": "train_start_date",
                        "value": str(dates[0]),
                        "split": "train",
                    },
                    {
                        "metric": "train_end_date",
                        "value": str(dates[-1]),
                        "split": "train",
                    },
                ]
            )

        stats = pd.DataFrame(stats_rows)
        stats["model"] = model_name
        stats["model_group_name"] = model_group_name
        stats["group"] = "global"

        return outputs, coefficients, stats

    # ------------------------------------------------------------------ #
    #  Metrics helper (delegates to centralized utility)                  #
    # ------------------------------------------------------------------ #

    def _calculate_metrics(self, actuals: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
        """Calculate standard performance metrics via shared utility."""
        from py_parsnip.utils.metrics_utils import calculate_engine_metrics

        actuals = np.asarray(actuals, dtype=float)
        predictions = np.asarray(predictions, dtype=float)

        # Align lengths
        n = min(len(actuals), len(predictions))
        actuals = actuals[-n:]
        predictions = predictions[-n:]

        return calculate_engine_metrics(actuals, predictions)
