"""
Hybrid STL decomposition + XGBoost engine.

This engine implements a two-stage hybrid time series model:
1. Stage 1: STL decomposition to extract trend, seasonal, and remainder components.
2. Stage 2: XGBoost on the STL remainder to capture non-linear patterns from
   exogenous variables.
3. Prediction: trend + seasonal + XGBoost_remainder_pred.

The hybrid approach is effective when data has clear periodic seasonality and trend
(handled by STL) plus complex non-linear relationships with external covariates
(handled by XGBoost on the remainder).

For out-of-sample forecasting:
- Trend is extrapolated via linear regression on the last `2 * season_period`
  trend values, providing a robust forward projection.
- The seasonal component is cycled by repeating the last full seasonal period.
- XGBoost predicts the remainder from new exogenous data (or time index fallback).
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


def _extrapolate_trend(trend: np.ndarray, h: int, season_period: int) -> np.ndarray:
    """Extrapolate trend h steps ahead using linear regression on recent values.

    Uses the last ``2 * season_period`` trend values (at least 2) to fit a
    simple OLS line, then projects it forward. This is more robust than using
    only the last two trend values.

    Args:
        trend: Array of in-sample trend values.
        h: Number of steps to forecast.
        season_period: Seasonal period (used to determine look-back window).

    Returns:
        Array of h extrapolated trend values.
    """
    window = max(2, 2 * season_period)
    recent = trend[-window:]
    n = len(recent)
    x = np.arange(n, dtype=float)
    # OLS: fit y = a + b*x
    x_mean = x.mean()
    y_mean = recent.mean()
    b = np.sum((x - x_mean) * (recent - y_mean)) / (np.sum((x - x_mean) ** 2) + 1e-12)
    a = y_mean - b * x_mean
    # Project h steps beyond the last observed index
    future_x = np.arange(n, n + h, dtype=float)
    return a + b * future_x  # type: ignore[no-any-return]


def _cycle_seasonal(seasonal: np.ndarray, h: int, season_period: int) -> np.ndarray:
    """Repeat the last full seasonal cycle to cover h future steps.

    Args:
        seasonal: Array of in-sample seasonal values.
        h: Number of steps to forecast.
        season_period: Length of one seasonal cycle.

    Returns:
        Array of h cycled seasonal values.
    """
    # Take the last complete seasonal period as the template
    last_cycle = seasonal[-season_period:]
    # Tile enough repetitions then slice to h
    n_tiles = (h // season_period) + 2
    tiled = np.tile(last_cycle, n_tiles)
    return tiled[:h]


@register_engine("stl_boost", "hybrid_stl_xgboost")
class HybridSTLXGBoostEngine(TimeSeriesEngine):
    """
    Hybrid STL + XGBoost engine for time series forecasting.

    Stage 1 uses statsmodels STL to decompose the series.
    Stage 2 uses XGBoost to model the remainder component.

    Parameter mapping:
    STL parameters -> statsmodels.tsa.seasonal.STL
    - season_period -> period
    - trend_deg     -> trend_deg
    - seasonal_deg  -> seasonal_deg
    - robust        -> robust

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
        # STL params
        "season_period": "period",
        "trend_deg": "trend_deg",
        "seasonal_deg": "seasonal_deg",
        "robust": "robust",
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
    # Raw-path fit                                                         #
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
        Fit the STL + XGBoost hybrid model.

        Strategy:
        1. Parse the formula to identify outcome and exogenous variables.
        2. Fit STL decomposition to extract trend, seasonal, and remainder.
        3. Fit XGBoost on the STL remainder using exogenous variables (or time
           index fallback when none are provided).
        4. Store all components for prediction.

        Args:
            spec: ModelSpec with hybrid configuration.
            data: Training data DataFrame.
            formula: Formula string (e.g., "y ~ date" or "y ~ date + x1 + x2").
            date_col: Name of date column, or '__index__' for DatetimeIndex.
            original_training_data: Original data before recipe preprocessing
                (used to recover a date column removed by a recipe step).

        Returns:
            Tuple of (fit_data dict, blueprint).
        """
        from statsmodels.tsa.seasonal import STL
        from xgboost import XGBRegressor

        data, inferred_date_col = ensure_dates_for_fit(
            data,
            original_training_data,
            spec.args.get("date_col") if spec.args else None,
            date_col,
        )

        # ---- parse formula -----------------------------------------------
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data columns.")

        # Warn when no exogenous variables are supplied — XGBoost will train
        # on a time index only, which is unreliable for out-of-sample forecasting.
        if not exog_vars:
            warnings.warn(
                "stl_boost fitted without exogenous variables. XGBoost remainder "
                "correction trains on time index only, which is unreliable for "
                "out-of-sample forecasting. Consider adding exogenous predictors "
                "to the formula, or use stl_reg for pure STL forecasting.",
                UserWarning,
                stacklevel=2,
            )

        # ---- build time-indexed series and exog matrix -------------------
        if inferred_date_col == "__index__":
            y = data[outcome_name].astype(float)
            dates = data.index.values
            exog = data[exog_vars] if exog_vars else None
        else:
            y = data.set_index(inferred_date_col)[outcome_name].astype(float)
            dates = data[inferred_date_col].values
            exog = data.set_index(inferred_date_col)[exog_vars] if exog_vars else None

        # ---- model parameters --------------------------------------------
        args = spec.args
        season_period = int(args.get("season_period", 12))
        trend_deg = int(args.get("trend_deg", 1))
        seasonal_deg = int(args.get("seasonal_deg", 1))
        # Overfit-safe default: ``robust`` is read from the (already-resolved) spec.args.
        # The central resolver fills it (True for short/medium, False for long) when unset;
        # a still-None value (e.g. freq could not be inferred) falls back to non-robust.
        robust_arg = args.get("robust")
        robust = bool(robust_arg) if robust_arg is not None else False

        # STL requires at least 2 * period + 1 observations
        min_obs = 2 * season_period + 1
        if len(y) < min_obs:
            raise ValueError(
                f"stl_boost requires at least 2 * season_period + 1 = {min_obs} "
                f"observations for STL decomposition, but got {len(y)}."
            )

        # ===================== #
        # STAGE 1: STL          #
        # ===================== #
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stl = STL(
                y,
                period=season_period,
                trend_deg=trend_deg,
                seasonal_deg=seasonal_deg,
                robust=robust,
            )
            stl_result = stl.fit()

        trend_component = stl_result.trend.values  # (n,) float
        seasonal_component = stl_result.seasonal.values  # (n,) float
        remainder = stl_result.resid.values  # (n,) float

        # ============================= #
        # STAGE 2: XGBoost on remainder #
        # ============================= #
        if exog is not None:
            X_boost = exog.values
        else:
            # Fallback: time index as the single feature
            X_boost = np.arange(len(y), dtype=float).reshape(-1, 1)

        seed = args.get("seed", None)
        stop_iter = args.get("stop_iter", None)

        # Overfit-safe defaults: read the (already-resolved) spec.args directly — the central
        # resolver fills any unset (None) knob with a conservative freq/length-aware value
        # before this engine runs, so we MUST NOT re-impose a library overfit default here.
        # Cast each only when present and drop any still-None so XGBoost uses its own default
        # only as a last resort.
        def _cast(value, caster):
            return caster(value) if value is not None else None

        xgb_params = {
            "n_estimators": _cast(args.get("trees"), int),
            "max_depth": _cast(args.get("tree_depth"), int),
            "learning_rate": _cast(args.get("learn_rate"), float),
            "min_child_weight": _cast(args.get("min_n"), int),
            "gamma": _cast(args.get("loss_reduction"), float),
            "subsample": _cast(args.get("sample_size"), float),
            "colsample_bytree": _cast(args.get("mtry"), float),
            "random_state": seed,
            "verbosity": 0,
        }
        xgb_params = {
            k: v
            for k, v in xgb_params.items()
            if v is not None or k in ("random_state", "verbosity")
        }
        if stop_iter is not None:
            xgb_params["early_stopping_rounds"] = int(stop_iter)

        # One thread inside an outer parallel_map worker, like arima_boost's XGBoost stage.
        xgb_params = self.apply_ensemble_n_jobs(xgb_params, spec, "xgboost", n_rows=len(X_boost))

        xgb_model = XGBRegressor(**xgb_params)

        # When early stopping is requested we need a validation set.
        # Use the last 20% of training data as a proxy eval set.
        # Review 2026-04-17 L-T4: the STL ``remainder`` at position t still
        # carries some correlation with future actuals via trend extrapolation,
        # so the 20% tail is a slightly optimistic early-stopping signal;
        # XGBoost also does not train on those observations which can degrade
        # fit quality at an end-of-period regime change. ``val_fraction`` is
        # hard-coded at 0.2 — if a more aggressive / conservative split is
        # desired, use ``stop_iter=None`` and tune via resampling upstream.
        if stop_iter is not None:
            val_fraction = 0.2
            n_val = max(1, int(val_fraction * len(X_boost)))
            X_tr, X_val = X_boost[:-n_val], X_boost[-n_val:]
            y_tr, y_val = remainder[:-n_val], remainder[-n_val:]
            xgb_model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            xgb_model.fit(X_boost, remainder)

        xgb_fitted = xgb_model.predict(X_boost)

        # ========================= #
        # Combine in-sample outputs #
        # ========================= #
        stl_fitted = trend_component + seasonal_component  # STL deterministic part
        final_fitted = stl_fitted + xgb_fitted  # full hybrid fit

        y_array = y.values
        final_residuals = y_array - final_fitted

        # ---- blueprint & fit_data ----------------------------------------
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "season_period": season_period,
            "trend_deg": trend_deg,
            "seasonal_deg": seasonal_deg,
            "robust": robust,
            "xgb_params": xgb_params,
        }

        fit_data = {
            "stl_result": stl_result,
            "xgb_model": xgb_model,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "season_period": season_period,
            "trend_deg": trend_deg,
            "seasonal_deg": seasonal_deg,
            "robust": robust,
            "n_obs": len(y),
            "y_train": y_array,
            # component arrays for extract_outputs
            "trend_component": trend_component,
            "seasonal_component": seasonal_component,
            "remainder": remainder,
            "stl_fitted": stl_fitted,
            "xgb_fitted": xgb_fitted,
            "fitted": final_fitted,
            "residuals": final_residuals,
            "dates": dates,
            "xgb_params": xgb_params,
        }

        return fit_data, blueprint

    # ------------------------------------------------------------------ #
    # Standard path stubs (unused — raw path is active)                   #
    # ------------------------------------------------------------------ #

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for stl_boost — use fit_raw() instead."""
        raise NotImplementedError("stl_boost uses fit_raw() instead of fit().")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for stl_boost — use predict_raw() instead."""
        raise NotImplementedError("stl_boost uses predict_raw() instead of predict().")

    # ------------------------------------------------------------------ #
    # Raw-path predict                                                     #
    # ------------------------------------------------------------------ #

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """
        Make out-of-sample predictions using the fitted STL + XGBoost model.

        Strategy:
        1. Extrapolate trend linearly from the last fitted trend values.
        2. Cycle the seasonal component from the last complete seasonal period.
        3. Apply XGBoost to new exogenous features (or time index fallback) to
           predict the remainder.
        4. Sum: trend_extrap + seasonal_cycled + xgb_remainder_pred.

        Args:
            fit: ModelFit containing the fitted STL and XGBoost models.
            new_data: DataFrame whose row count determines the forecast horizon.
                Must contain the exogenous variables used during training (if any).
            type: ``"numeric"`` for point forecasts. ``"conf_int"`` returns point
                forecasts only (STL has no native interval; a UserWarning is issued).
            alpha: Unused (included for API consistency with other engines).

        Returns:
            DataFrame with column ``.pred`` (and ``.pred_lower`` / ``.pred_upper``
            filled with NaN when ``type='conf_int'``).
        """
        if type not in ("numeric", "conf_int"):
            raise ValueError(f"stl_boost supports type='numeric' and type='conf_int', got '{type}'")

        if type == "conf_int":
            warnings.warn(
                "stl_boost does not produce native prediction intervals. "
                "Returning point forecasts with NaN interval bounds. "
                "Use conformal_predict() for distribution-free intervals.",
                UserWarning,
                stacklevel=2,
            )

        xgb_model = fit.fit_data["xgb_model"]
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]
        season_period = fit.fit_data["season_period"]
        trend_component = fit.fit_data["trend_component"]
        seasonal_component = fit.fit_data["seasonal_component"]

        h = len(new_data)

        # ---- extrapolate trend -----------------------------------------
        trend_forecast = _extrapolate_trend(trend_component, h, season_period)

        # ---- cycle seasonal component ----------------------------------
        seasonal_forecast = _cycle_seasonal(seasonal_component, h, season_period)

        # ---- XGBoost remainder prediction ------------------------------
        if exog_vars:
            missing = [v for v in exog_vars if v not in new_data.columns]
            if missing:
                raise ValueError(
                    f"Exogenous variables {missing} not found in new_data. "
                    f"Required: {exog_vars}"
                )
            X_boost = new_data[exog_vars].values
        else:
            last_train_idx = fit.fit_data["n_obs"]
            X_boost = np.arange(last_train_idx, last_train_idx + h, dtype=float).reshape(-1, 1)

        xgb_remainder = xgb_model.predict(X_boost)

        # ---- combine ---------------------------------------------------
        final_forecast = trend_forecast + seasonal_forecast + xgb_remainder

        # ---- align date index ------------------------------------------
        if date_col == "__index__":
            date_index = new_data.index
        elif date_col and date_col in new_data.columns:
            date_index = new_data[date_col]
        else:
            date_index = None

        if type == "conf_int":
            result = pd.DataFrame(
                {
                    ".pred": final_forecast,
                    ".pred_lower": np.full(h, np.nan),
                    ".pred_upper": np.full(h, np.nan),
                }
            )
        else:
            result = pd.DataFrame({".pred": final_forecast})

        if date_index is not None:
            result.index = date_index

        return result

    # ------------------------------------------------------------------ #
    # extract_outputs                                                      #
    # ------------------------------------------------------------------ #

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract the three-DataFrame output structure.

        Returns:
            Tuple of:
            - **outputs**: Observation-level DataFrame with columns
              ``date``, ``actuals``, ``stl_fitted``, ``xgb_fitted``,
              ``fitted``, ``forecast``, ``residuals``, ``split``,
              ``model``, ``model_group_name``, ``group``.
            - **coefficients**: XGBoost feature importances (gain-based).
            - **stats**: Long-format metrics DataFrame with columns
              ``metric``, ``value``, ``split``, plus metadata columns.
        """
        xgb_model = fit.fit_data["xgb_model"]
        exog_vars = fit.fit_data.get("exog_vars", [])

        y_train = fit.fit_data.get("y_train")
        trend_component = fit.fit_data.get("trend_component")
        seasonal_component = fit.fit_data.get("seasonal_component")
        stl_fitted = fit.fit_data.get("stl_fitted")
        xgb_fitted = fit.fit_data.get("xgb_fitted")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        dates = fit.fit_data.get("dates")
        season_period = fit.fit_data.get("season_period", 12)

        model_label = fit.model_name if fit.model_name else fit.spec.model_type
        model_group = fit.model_group_name if fit.model_group_name else ""

        # ==================== #
        # 1. OUTPUTS DataFrame #
        # ==================== #
        outputs_list = []

        if y_train is not None and fitted is not None:
            # Align all arrays to the length of fitted (predictions drive alignment)
            n = len(fitted)
            y_aligned = np.asarray(y_train)
            if len(y_aligned) > n:
                y_aligned = y_aligned[-n:]

            train_dates = (
                np.asarray(dates)[-n:]
                if dates is not None and len(np.asarray(dates)) > n
                else (dates if dates is not None else np.arange(len(y_train)))
            )
            if dates is None:
                train_dates = np.arange(len(y_train))

            res = np.asarray(residuals) if residuals is not None else y_aligned - np.asarray(fitted)
            if len(res) > n:
                res = res[-n:]

            stl_aligned = (
                np.asarray(stl_fitted)[-n:]
                if stl_fitted is not None and len(np.asarray(stl_fitted)) > n
                else stl_fitted
            )
            xgb_aligned = (
                np.asarray(xgb_fitted)[-n:]
                if xgb_fitted is not None and len(np.asarray(xgb_fitted)) > n
                else xgb_fitted
            )

            train_df = pd.DataFrame(
                {
                    "date": train_dates,
                    "actuals": y_aligned,
                    "stl_fitted": stl_aligned,
                    "xgb_fitted": xgb_aligned,
                    "fitted": fitted,
                    "forecast": np.array(fitted),
                    "residuals": res,
                    "split": "train",
                }
            )
            train_df["model"] = model_label
            train_df["model_group_name"] = model_group
            train_df["group"] = "global"
            outputs_list.append(train_df)

        # ---- test split ------------------------------------------------
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            _date_col = fit.fit_data.get("date_col")
            if _date_col == "__index__" and isinstance(test_data.index, pd.DatetimeIndex):
                test_dates = test_data.index.values
            elif _date_col and _date_col in test_data.columns:
                test_dates = test_data[_date_col].values
            else:
                # Look for any datetime column as fallback
                test_dates = None
                for col in test_data.columns:
                    if pd.api.types.is_datetime64_any_dtype(test_data[col]):
                        test_dates = test_data[col].values
                        break
                if test_dates is None:
                    test_dates = np.arange(len(test_actuals))

            # Recompute STL and XGBoost components for test split
            test_stl_fitted = None
            test_xgb_fitted_arr = None

            try:
                h = len(test_data)
                trend_extrap = _extrapolate_trend(trend_component, h, season_period)  # type: ignore[arg-type]
                seasonal_cycled = _cycle_seasonal(seasonal_component, h, season_period)  # type: ignore[arg-type]
                test_stl_fitted = trend_extrap + seasonal_cycled

                if exog_vars:
                    missing = [v for v in exog_vars if v not in test_data.columns]
                    if not missing:
                        X_boost_test = test_data[exog_vars].values
                        test_xgb_fitted_arr = xgb_model.predict(X_boost_test)
                else:
                    last_train_idx = fit.fit_data["n_obs"]
                    X_boost_test = np.arange(
                        last_train_idx, last_train_idx + h, dtype=float
                    ).reshape(-1, 1)
                    test_xgb_fitted_arr = xgb_model.predict(X_boost_test)
            # F-102: re-raise programming errors before the broad catch
            except (NameError, AttributeError, ImportError, SyntaxError):
                raise
            except Exception as exc:
                warnings.warn(
                    f"[stl_boost] Component recomputation failed for test split: {exc}",
                    UserWarning,
                    stacklevel=2,
                )

            n_test = len(test_predictions)
            test_actuals_aligned = (
                np.asarray(test_actuals)[-n_test:]
                if len(np.asarray(test_actuals)) > n_test
                else np.asarray(test_actuals)
            )
            test_dates_aligned = (
                np.asarray(test_dates)[-n_test:]
                if len(np.asarray(test_dates)) > n_test
                else np.asarray(test_dates)
            )
            test_residuals_aligned = (
                np.asarray(test_residuals)[-n_test:]
                if len(np.asarray(test_residuals)) > n_test
                else np.asarray(test_residuals)
            )

            _stl_val = np.nan
            _xgb_val = np.nan
            if test_stl_fitted is not None:
                _stl_val = (
                    np.asarray(test_stl_fitted)[-n_test:]  # type: ignore[assignment]
                    if len(np.asarray(test_stl_fitted)) > n_test
                    else np.asarray(test_stl_fitted)
                )
            if test_xgb_fitted_arr is not None:
                _xgb_val = (
                    np.asarray(test_xgb_fitted_arr)[-n_test:]  # type: ignore[assignment]
                    if len(np.asarray(test_xgb_fitted_arr)) > n_test
                    else np.asarray(test_xgb_fitted_arr)
                )

            test_df = pd.DataFrame(
                {
                    "date": test_dates_aligned,
                    "actuals": test_actuals_aligned,
                    "stl_fitted": _stl_val,
                    "xgb_fitted": _xgb_val,
                    "fitted": test_predictions,
                    "forecast": np.array(test_predictions),
                    "residuals": test_residuals_aligned,
                    "split": "test",
                }
            )
            test_df["model"] = model_label
            test_df["model_group_name"] = model_group
            test_df["group"] = "global"
            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        if "date" in outputs.columns and len(outputs) > 0:
            try:
                outputs["date"] = pd.to_datetime(outputs["date"])
            except (ValueError, TypeError):
                pass  # integer fallback dates — keep as-is

        # ========================== #
        # 2. COEFFICIENTS DataFrame  #
        # ========================== #
        # Report XGBoost feature importances (gain-based) as "coefficients".
        coef_rows = []
        try:
            importances = xgb_model.feature_importances_
            feature_names = exog_vars if exog_vars else [f"time_index"]
            # XGBoost may pad importances when it sees fewer features; trim/pad defensively
            n_feat = len(importances)
            for i in range(n_feat):
                fname = feature_names[i] if i < len(feature_names) else f"feature_{i}"
                coef_rows.append(
                    {
                        "variable": fname,
                        "coefficient": float(importances[i]),
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )
        # F-102: re-raise programming errors before the broad catch
        except (NameError, AttributeError, ImportError, SyntaxError):
            raise
        except Exception as exc:
            warnings.warn(
                f"[stl_boost] Could not extract XGBoost feature importances: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            coef_rows.append(
                {
                    "variable": "season_period",
                    "coefficient": season_period,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

        coefficients = pd.DataFrame(coef_rows)
        coefficients["model"] = model_label
        coefficients["model_group_name"] = model_group
        coefficients["group"] = "global"

        # ==================== #
        # 3. STATS DataFrame   #
        # ==================== #
        stats_rows = []
        xgb_params = fit.fit_data.get("xgb_params", {})

        # Training metrics (skip NaN-contaminated first element from STL ARIMA)
        if y_train is not None and fitted is not None:
            valid = ~(np.isnan(y_aligned) | np.isnan(np.asarray(fitted)))
            if valid.any():
                train_metrics = self._calculate_metrics(y_aligned[valid], np.asarray(fitted)[valid])
                for metric_name, value in train_metrics.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

            # Residual diagnostics
            if residuals is not None:
                valid_resid = np.asarray(residuals)
                valid_resid = valid_resid[~np.isnan(valid_resid)]
                if len(valid_resid) > 0:
                    resid_diag = self._calculate_residual_diagnostics(valid_resid)
                    for metric_name, value in resid_diag.items():
                        stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        # Test metrics
        if "test_predictions" in fit.evaluation_data:
            _test_data = fit.evaluation_data["test_data"]
            _outcome_col = fit.evaluation_data["outcome_col"]
            _test_preds = fit.evaluation_data["test_predictions"]

            _test_actuals = _test_data[_outcome_col].values
            _test_forecast = _test_preds[".pred"].values

            test_metrics = self._calculate_metrics(_test_actuals, _test_forecast)
            for metric_name, value in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        # Model information
        blueprint = fit.blueprint
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.get("formula", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {"metric": "model_type", "value": "stl_boost", "split": ""},
                {"metric": "season_period", "value": season_period, "split": ""},
                {
                    "metric": "n_obs_train",
                    "value": fit.fit_data.get("n_obs", 0),
                    "split": "train",
                },
            ]
        )

        # XGBoost hyperparameters in stats (not coefficients, following arima_boost pattern)
        for param_name, param_value in xgb_params.items():
            if param_name not in ("random_state", "verbosity"):
                stats_rows.append(
                    {"metric": f"xgb_{param_name}", "value": param_value, "split": ""}
                )

        # Date range
        if dates is not None and len(dates) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(dates[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(dates[-1]), "split": "train"},
                ]
            )

        stats = pd.DataFrame(stats_rows)
        stats["model"] = model_label
        stats["model_group_name"] = model_group
        stats["group"] = "global"

        return outputs, coefficients, stats
