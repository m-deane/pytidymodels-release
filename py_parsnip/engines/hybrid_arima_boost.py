"""
Hybrid ARIMA + XGBoost engine

This engine implements a two-stage hybrid forecasting model:
1. Stage 1: Fit ARIMA to capture linear patterns and autocorrelation
2. Stage 2: Fit XGBoost on ARIMA residuals to capture non-linear patterns
3. Prediction: base_pred (ARIMA) + residual_pred (XGBoost)

The hybrid approach is effective when data has both linear temporal patterns
and complex non-linear relationships. For best results, supply exogenous
features so that XGBoost can generalise to future periods.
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
from py_parsnip.engines.statsmodels_arima import (
    diffuse_burn_in,
    finite_pairs,
    finite_values,
    mask_burn_in,
)


def _forecast_kwargs(exog):
    """Pass a datetime ``index`` when the fit index has no frequency.

    Row drops leave gaps, so statsmodels marks the training index as generated
    and refuses to invent forecast dates. The recovered exog dates are the index.
    """
    kwargs = {"exog": exog}
    if isinstance(getattr(exog, "index", None), pd.DatetimeIndex):
        kwargs["index"] = exog.index
    return kwargs


@register_engine("arima_boost", "hybrid_arima_xgboost")
class HybridARIMABoostEngine(TimeSeriesEngine):
    """
    Hybrid ARIMA + XGBoost engine for time series forecasting.

    Parameter mapping:
    ARIMA parameters -> statsmodels SARIMAX
    XGBoost parameters -> xgboost.XGBRegressor
    - trees -> n_estimators
    - tree_depth -> max_depth
    - learn_rate -> learning_rate
    - min_n -> min_child_weight
    - loss_reduction -> gamma
    - sample_size -> subsample
    - mtry -> colsample_bytree
    """

    param_map = {
        # ARIMA params (inherited from statsmodels_arima)
        "non_seasonal_ar": "p",
        "non_seasonal_differences": "d",
        "non_seasonal_ma": "q",
        "seasonal_ar": "P",
        "seasonal_differences": "D",
        "seasonal_ma": "Q",
        "seasonal_period": "m",
        # XGBoost params
        "trees": "n_estimators",
        "tree_depth": "max_depth",
        "learn_rate": "learning_rate",
        "min_n": "min_child_weight",
        "loss_reduction": "gamma",
        "sample_size": "subsample",
        "mtry": "colsample_bytree",
    }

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
        Fit hybrid ARIMA + XGBoost model using raw data.

        Strategy:
        1. Fit ARIMA model to capture linear patterns
        2. Calculate ARIMA residuals
        3. Fit XGBoost on residuals with same predictors (if any)
        4. Store both models

        Args:
            spec: ModelSpec with hybrid configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "sales ~ date" or "sales ~ date + x1 + x2")
            date_col: Name of date column, or '__index__' for DatetimeIndex
            original_training_data: Original training data before recipe preprocessing
                                   (used to recover date column if removed by recipe)

        Returns:
            Tuple of (fit_data dict, blueprint)
        """
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from xgboost import XGBRegressor

        data, inferred_date_col = ensure_dates_for_fit(
            data,
            original_training_data,
            spec.args.get("date_col") if spec.args else None,
            date_col,
        )

        # Parse formula to get outcome and exogenous variables
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)

        # Expand "." notation to all columns except outcome and date
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        # Validate outcome exists
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # HYBRID-C1: Warn when no exogenous variables are supplied
        if not exog_vars:
            warnings.warn(
                "arima_boost fitted without exogenous variables. XGBoost residual "
                "correction trains on time index only, which is unreliable for "
                "out-of-sample forecasting. Consider using arima_reg instead for "
                "pure ARIMA.",
                UserWarning,
                stacklevel=2,
            )

        # Handle __index__ case
        if inferred_date_col == "__index__":
            # Use DatetimeIndex
            y = data[outcome_name]

            # Get exogenous variables if present
            if exog_vars:
                exog = data[exog_vars] if len(exog_vars) > 1 else data[[exog_vars[0]]]
            else:
                exog = None
        else:
            # Use date column as index
            y = data.set_index(inferred_date_col)[outcome_name]

            # Get exogenous variables if present (excluding date column)
            if exog_vars:
                exog = data.set_index(inferred_date_col)[exog_vars]
            else:
                exog = None

        # ==================
        # STAGE 1: Fit ARIMA
        # ==================
        args = spec.args

        # Build ARIMA order tuples
        order = (
            args.get("non_seasonal_ar", 0),
            args.get("non_seasonal_differences", 0),
            args.get("non_seasonal_ma", 0),
        )

        seasonal_period = args.get("seasonal_period", 0)
        if seasonal_period is None:
            seasonal_period = 0

        seasonal_order = (
            args.get("seasonal_ar", 0),
            args.get("seasonal_differences", 0),
            args.get("seasonal_ma", 0),
            seasonal_period,
        )

        # Create and fit SARIMAX model
        arima_model = SARIMAX(
            y,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        # Fit with minimal output
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted_arima = arima_model.fit(disp=False)

        # Get ARIMA fitted values and residuals. The leading rows come from the
        # diffuse initial state (fitted ~0, residual ~ series level): mask them
        # as unfitted so they neither enter the metrics nor become the
        # XGBoost stage-2 target.
        burn_in = diffuse_burn_in(order, seasonal_order, len(y), fitted_arima)
        arima_fitted = mask_burn_in(fitted_arima.fittedvalues.values, burn_in)
        arima_residuals = mask_burn_in(fitted_arima.resid.values, burn_in)

        # =======================
        # STAGE 2: Fit XGBoost on residuals
        # =======================
        # For XGBoost, we need to create features from the time series
        # We'll use the exogenous variables (if any) plus lagged features

        # Prepare features for XGBoost
        if exog is not None:
            X_boost = exog.values
        else:
            # No exogenous variables - use time index as feature
            X_boost = np.arange(len(y)).reshape(-1, 1)

        # Target for XGBoost is ARIMA residuals
        y_boost = arima_residuals

        # HYBRID-M4: Accept seed from model spec args instead of hardcoded 42
        seed = args.get("seed", None)

        # Extract XGBoost parameters
        # Overfit-safe defaults: read the (already-resolved) spec.args directly — the central
        # resolver fills any unset (None) knob with a conservative freq/length-aware value
        # before this engine runs, so we MUST NOT re-impose a library overfit default here.
        xgb_params = {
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
        # Same rule as boost_tree's xgboost engine: one thread inside an outer
        # parallel_map worker (several workers each starting an all-cores
        # OpenMP pool on these small residual fits made the dashboard's as-of
        # refits many times slower on a busy host); a lone fit keeps XGBoost's
        # all-cores default.
        xgb_params = self.apply_ensemble_n_jobs(xgb_params, spec, "xgboost", n_rows=len(X_boost))

        # Fit XGBoost
        xgb_model = XGBRegressor(**xgb_params)
        boost_rows = np.isfinite(np.asarray(y_boost, dtype=float))
        xgb_model.fit(X_boost[boost_rows], y_boost[boost_rows])

        # Get XGBoost predictions on training data
        xgb_fitted = xgb_model.predict(X_boost)

        # ==================
        # Combine predictions
        # ==================
        # Final fitted values = ARIMA + XGBoost
        final_fitted = arima_fitted + xgb_fitted

        # Final residuals
        actuals = y.values if isinstance(y, pd.Series) else y
        final_residuals = actuals - final_fitted

        # Extract dates
        if inferred_date_col == "__index__":
            dates = data.index.values
        else:
            dates = data[inferred_date_col].values

        # Create blueprint
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": order,
            "seasonal_order": seasonal_order,
            "xgb_params": xgb_params,
        }

        # Return fit data
        fit_data = {
            "arima_model": fitted_arima,
            "xgb_model": xgb_model,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": order,
            "seasonal_order": seasonal_order,
            "n_obs": len(y),
            "y_train": actuals,
            "arima_fitted": arima_fitted,
            "xgb_fitted": xgb_fitted,
            "fitted": final_fitted,
            "residuals": final_residuals,
            "burn_in": burn_in,
            "dates": dates,
            "xgb_params": xgb_params,
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for hybrid ARIMA+XGBoost - use fit_raw() instead"""
        raise NotImplementedError("Hybrid ARIMA+XGBoost uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for hybrid ARIMA+XGBoost - use predict_raw() instead"""
        raise NotImplementedError("Hybrid ARIMA+XGBoost uses predict_raw() instead of predict()")

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted hybrid ARIMA+XGBoost model.

        Strategy:
        1. Get ARIMA predictions
        2. Get XGBoost predictions (on same features)
        3. Combine: arima_pred + xgb_pred

        Args:
            fit: ModelFit with fitted hybrid model
            new_data: DataFrame with same structure as training
            type: Prediction type
                - "numeric": Point forecasts
                - "conf_int": Confidence intervals (ARIMA-only intervals with
                  XGBoost point correction applied to the mean)
            alpha: Significance level for conf_int (default 0.05)

        Returns:
            DataFrame with predictions
        """
        if type not in ("numeric", "conf_int"):
            raise ValueError(
                f"arima_boost supports type='numeric' and type='conf_int', got '{type}'"
            )

        arima_model = fit.fit_data["arima_model"]
        xgb_model = fit.fit_data["xgb_model"]
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]

        # Determine forecast horizon
        n_periods = len(new_data)

        # ==================
        # ARIMA predictions
        # ==================
        # Get exogenous variables for ARIMA if present
        if exog_vars:
            missing = [v for v in exog_vars if v not in new_data.columns]
            if missing:
                raise ValueError(
                    f"Exogenous variables {missing} not found in new_data. "
                    f"Required: {exog_vars}"
                )
            exog = new_data[exog_vars]
            # The fit used the date column as the index. A recipe that kept the
            # original row labels leaves a RangeIndex here, which statsmodels
            # cannot extend. Forecast from the recovered dates instead.
            if date_col and date_col != "__index__" and date_col in new_data.columns:
                exog = exog.copy()
                exog.index = pd.DatetimeIndex(pd.to_datetime(new_data[date_col]))
        else:
            exog = None

        # Get date index from new_data.
        # Review 2026-04-17 M-T3: guard against ``date_col is None`` so that
        # ``None in new_data.columns`` cannot raise ``TypeError`` on certain
        # pandas versions when the date column was never inferred.
        if date_col == "__index__":
            date_index = new_data.index
        elif date_col and date_col in new_data.columns:
            date_index = new_data[date_col]
        else:
            date_index = None

        train_dates = fit.fit_data.get("dates")

        # Review 2026-08-15 (bug fix): both branches below now DATE-MATCH each
        # requested row against ``train_dates`` via ``self._split_in_out()``
        # (base_ts_engine.py) instead of (a) naive-prefix-slicing the in-sample
        # fitted series for type='numeric' — which silently returned the FIRST
        # n_periods training rows' values for any interior in-sample window —
        # or (b) unconditionally calling ``get_forecast()`` for type='conf_int',
        # which had no in-sample detection at all and always continued
        # forecasting past the end of the training window. Mirrors
        # statsmodels_arima.predict_raw()'s date-matching + straddling-window
        # (mixed in-sample/out-of-sample request) handling.

        # HYBRID-H3: Support conf_int via ARIMA's get_forecast()
        if type == "conf_int":
            from scipy.stats import norm

            ci_alpha = alpha if alpha is not None else 0.05
            final_fitted = fit.fit_data.get("fitted")
            train_resid = fit.fit_data.get("residuals")

            if (
                date_index is not None
                and final_fitted is not None
                and train_dates is not None
                and len(train_dates) > 0
            ):
                in_sample_vals, oos_mask = self._split_in_out(date_index, train_dates, final_fitted)
            else:
                in_sample_vals = np.full(n_periods, np.nan)
                oos_mask = np.ones(n_periods, dtype=bool)

            pred_mean = np.asarray(in_sample_vals, dtype=float)
            # In-sample interval half-width: approximate from training residual
            # std (the combined ARIMA+XGBoost fitted series has no analytic CI).
            z = norm.ppf(1 - ci_alpha / 2)  # type: ignore[operator]
            se_in = (
                float(np.nanstd(np.asarray(train_resid, dtype=float)))
                if train_resid is not None and len(train_resid) > 0
                else np.nan
            )
            pred_lower = pred_mean - z * se_in
            pred_upper = pred_mean + z * se_in

            if oos_mask.any():
                n_oos = int(oos_mask.sum())
                oos_exog = exog[oos_mask.tolist()] if exog is not None else None
                forecast_result = arima_model.get_forecast(
                    steps=n_oos, **_forecast_kwargs(oos_exog)
                )
                summary = forecast_result.summary_frame(alpha=ci_alpha)

                arima_mean = summary["mean"].values
                arima_lower = summary["mean_ci_lower"].values
                arima_upper = summary["mean_ci_upper"].values

                # Get XGBoost correction for the mean only
                if oos_exog is not None:
                    X_boost_oos = oos_exog.values
                else:
                    last_train_idx = fit.fit_data["n_obs"]
                    X_boost_oos = np.arange(last_train_idx, last_train_idx + n_oos).reshape(-1, 1)

                xgb_correction = xgb_model.predict(X_boost_oos)

                # Apply XGBoost correction to point forecast only;
                # intervals remain ARIMA-only (XGBoost has no distributional output)
                pred_mean[oos_mask] = arima_mean + xgb_correction
                pred_lower[oos_mask] = arima_lower + xgb_correction
                pred_upper[oos_mask] = arima_upper + xgb_correction

            result = pd.DataFrame(
                {
                    ".pred": pred_mean,
                    ".pred_lower": pred_lower,
                    ".pred_upper": pred_upper,
                }
            )
            if date_index is not None:
                result.index = date_index

            return result

        # type == "numeric"
        final_fitted = fit.fit_data.get("fitted")
        if (
            date_index is not None
            and final_fitted is not None
            and train_dates is not None
            and len(train_dates) > 0
        ):
            in_sample_vals, oos_mask = self._split_in_out(date_index, train_dates, final_fitted)
        else:
            in_sample_vals = np.full(n_periods, np.nan)
            oos_mask = np.ones(n_periods, dtype=bool)

        final_forecast = np.asarray(in_sample_vals, dtype=float)

        if oos_mask.any():
            n_oos = int(oos_mask.sum())
            oos_exog = exog[oos_mask.tolist()] if exog is not None else None

            # ==================
            # ARIMA predictions (out-of-sample tail only)
            # ==================
            arima_oos = arima_model.forecast(steps=n_oos, **_forecast_kwargs(oos_exog))
            arima_oos = arima_oos.values if hasattr(arima_oos, "values") else np.asarray(arima_oos)

            # ==================
            # XGBoost predictions (out-of-sample tail only)
            # ==================
            if oos_exog is not None:
                X_boost_oos = oos_exog.values
            else:
                # Use time index
                last_train_idx = fit.fit_data["n_obs"]
                X_boost_oos = np.arange(last_train_idx, last_train_idx + n_oos).reshape(-1, 1)

            xgb_oos = xgb_model.predict(X_boost_oos)

            # ==================
            # Combine predictions
            # ==================
            final_forecast[oos_mask] = arima_oos + xgb_oos

        # Return predictions
        result = pd.DataFrame({".pred": final_forecast})
        if date_index is not None:
            result.index = date_index
        return result

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Coefficients: ARIMA fitted parameters (with statistical inference)
            - Stats: Comprehensive metrics by split + model info + XGBoost hyperparameters
        """
        arima_model = fit.fit_data["arima_model"]
        xgb_model = fit.fit_data["xgb_model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        # Training data
        y_train = fit.fit_data.get("y_train")
        arima_fitted = fit.fit_data.get("arima_fitted")
        xgb_fitted = fit.fit_data.get("xgb_fitted")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        dates = fit.fit_data.get("dates")

        if y_train is not None and fitted is not None:
            forecast_train = pd.Series(y_train).combine_first(pd.Series(fitted)).values

            # HYBRID-M1: Always include date column, use integer fallback
            train_dates = dates if dates is not None else np.arange(len(y_train))

            # Build train DataFrame
            train_df_data = {
                "date": train_dates,
                "actuals": y_train,
                "arima_fitted": arima_fitted,
                "xgb_fitted": xgb_fitted,
                "fitted": fitted,
                "forecast": forecast_train,
                "residuals": residuals if residuals is not None else y_train - fitted,
                "split": "train",
            }

            train_df = pd.DataFrame(train_df_data)

            # Add model metadata
            train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # HYBRID-H2: Initialize variables before test block to avoid scope issues
        test_data = None
        test_preds = None
        outcome_col = None

        # Test data (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]
            date_col = fit.fit_data["date_col"]
            exog_vars = fit.fit_data.get("exog_vars", [])

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            # Get test dates - try real dates first, fall back to integer indices
            test_dates = None
            if date_col == "__index__" and isinstance(test_data.index, pd.DatetimeIndex):
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                # Try to find any datetime column
                for col in test_data.columns:
                    if pd.api.types.is_datetime64_any_dtype(test_data[col]):
                        test_dates = test_data[col].values
                        break

            # HYBRID-M1: Always include date, use integer fallback
            if test_dates is None:
                test_dates = np.arange(len(test_actuals))

            # Calculate component predictions for test data
            # HYBRID-M6: Cache arima forecast result and reuse
            test_arima_fitted = None
            test_xgb_fitted = None
            cached_arima_forecast = None
            # Review 2026-04-17 C3: ensure `missing` is always defined so line 539
            # (``if exog_vars and not missing``) cannot raise NameError on future
            # code-path changes that skip the ``if exog_vars:`` branch.
            missing = []

            try:
                n_periods = len(test_data)

                # Get ARIMA component for test data
                if exog_vars:
                    missing = [v for v in exog_vars if v not in test_data.columns]
                    if not missing:
                        exog_test = test_data[exog_vars]
                        if date_col and date_col != "__index__" and date_col in test_data.columns:
                            exog_test = exog_test.copy()
                            exog_test.index = pd.DatetimeIndex(pd.to_datetime(test_data[date_col]))
                        cached_arima_forecast = arima_model.forecast(
                            steps=n_periods, **_forecast_kwargs(exog_test)
                        )
                        test_arima_fitted = cached_arima_forecast.values
                else:
                    cached_arima_forecast = arima_model.forecast(steps=n_periods)
                    test_arima_fitted = cached_arima_forecast.values

                # Get XGBoost component for test data
                if exog_vars and not missing:
                    X_boost_test = exog_test.values
                else:
                    # Use time index
                    last_train_idx = fit.fit_data["n_obs"]
                    X_boost_test = np.arange(last_train_idx, last_train_idx + n_periods).reshape(
                        -1, 1
                    )

                test_xgb_fitted = xgb_model.predict(X_boost_test)

            # F-102: re-raise programming errors before the broad catch
            except (NameError, AttributeError, ImportError, SyntaxError):
                raise
            # HYBRID-C2: Log warning instead of silently swallowing exceptions
            except Exception as e:
                warnings.warn(
                    f"[arima_boost] Component recomputation failed: {e}",
                    UserWarning,
                    stacklevel=2,
                )

            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            # Build test DataFrame - always include date column
            test_df_data = {
                "date": test_dates,
                "actuals": test_actuals,
                "arima_fitted": test_arima_fitted if test_arima_fitted is not None else np.nan,
                "xgb_fitted": test_xgb_fitted if test_xgb_fitted is not None else np.nan,
                "fitted": test_predictions,
                "forecast": forecast_test,
                "residuals": test_residuals,
                "split": "test",
            }

            test_df = pd.DataFrame(test_df_data)

            # Add model metadata
            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Ensure date column has proper datetime dtype if it contains datetimes
        if "date" in outputs.columns and len(outputs) > 0:
            try:
                outputs["date"] = pd.to_datetime(outputs["date"])
            except (ValueError, TypeError):
                pass  # Keep as-is if integer fallback dates

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        coef_rows = []

        # HYBRID-H1: Vectorized coefficient extraction instead of fragile .iloc loop
        if hasattr(arima_model, "params") and arima_model.params is not None:
            param_names = (
                arima_model.param_names
                if hasattr(arima_model, "param_names")
                else list(arima_model.params.index)
            )

            params = arima_model.params.values
            std_errors = (
                arima_model.bse.values
                if hasattr(arima_model, "bse")
                else [np.nan] * len(param_names)
            )
            t_stats = (
                arima_model.tvalues.values
                if hasattr(arima_model, "tvalues")
                else [np.nan] * len(param_names)
            )
            p_values = (
                arima_model.pvalues.values
                if hasattr(arima_model, "pvalues")
                else [np.nan] * len(param_names)
            )

            # Get confidence intervals from the ARIMA model
            try:
                ci = arima_model.conf_int()
                ci_lower = ci.iloc[:, 0].values
                ci_upper = ci.iloc[:, 1].values
            except (NameError, AttributeError, ImportError, SyntaxError):
                raise
            except Exception:
                ci_lower = [np.nan] * len(param_names)
                ci_upper = [np.nan] * len(param_names)

            for i, param_name in enumerate(param_names):
                coef_rows.append(
                    {
                        "variable": f"arima_{param_name}",
                        "coefficient": params[i],
                        "std_error": std_errors[i],
                        "t_stat": t_stats[i],
                        "p_value": p_values[i],
                        "ci_0.025": ci_lower[i],
                        "ci_0.975": ci_upper[i],
                        "vif": np.nan,
                    }
                )

        # HYBRID-M2: XGBoost hyperparameters moved to stats DataFrame (not coefficients)

        coefficients = pd.DataFrame(coef_rows)

        # Add model metadata
        coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        coefficients["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []
        xgb_params = fit.fit_data.get("xgb_params", {})

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(*finite_pairs(y_train, fitted))

            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

            # HYBRID-M5: Add residual diagnostics
            if residuals is not None and len(residuals) > 0:
                resid_diag = self._calculate_residual_diagnostics(finite_values(residuals))
                for metric_name, value in resid_diag.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        # Test metrics (if evaluated) - re-fetch from evaluation_data for safety
        if "test_predictions" in fit.evaluation_data:
            _test_data = fit.evaluation_data["test_data"]
            _outcome_col = fit.evaluation_data["outcome_col"]
            _test_preds = fit.evaluation_data["test_predictions"]

            _test_actuals = _test_data[_outcome_col].values
            _test_forecast = _test_preds[".pred"].values

            test_metrics = self._calculate_metrics(_test_actuals, _test_forecast)

            for metric_name, value in test_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "test",
                    }
                )

        # Model information
        order = fit.fit_data.get("order", (0, 0, 0))
        seasonal_order = fit.fit_data.get("seasonal_order", (0, 0, 0, 0))
        blueprint = fit.blueprint

        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.get("formula", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {"metric": "model_type", "value": "arima_boost", "split": ""},
                {"metric": "arima_order", "value": str(order), "split": ""},
                {
                    "metric": "arima_seasonal_order",
                    "value": str(seasonal_order),
                    "split": "",
                },
                {
                    "metric": "arima_aic",
                    "value": arima_model.aic if hasattr(arima_model, "aic") else np.nan,
                    "split": "",
                },
                {
                    "metric": "arima_bic",
                    "value": arima_model.bic if hasattr(arima_model, "bic") else np.nan,
                    "split": "",
                },
                {
                    "metric": "n_obs_train",
                    "value": fit.fit_data.get("n_obs", 0),
                    "split": "train",
                },
            ]
        )

        # HYBRID-M2: XGBoost hyperparameters in stats (not coefficients)
        for param_name, param_value in xgb_params.items():
            if param_name not in ("random_state", "verbosity"):
                stats_rows.append(
                    {"metric": f"xgb_{param_name}", "value": param_value, "split": ""}
                )

        # Add dates if available
        if dates is not None and len(dates) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(dates[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(dates[-1]), "split": "train"},
                ]
            )

        stats = pd.DataFrame(stats_rows)

        # Add model metadata
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
