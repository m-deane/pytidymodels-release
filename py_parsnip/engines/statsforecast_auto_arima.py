"""
Statsforecast engine for auto ARIMA regression

Automatic ARIMA (AutoRegressive Integrated Moving Average) using statsforecast.
Automatically selects optimal (p,d,q)(P,D,Q)[m] parameters using information criteria.

This engine avoids the numpy 2.x compatibility issues present in pmdarima.
"""

import warnings
from typing import Optional, Dict, Any, Literal
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils import _infer_date_column, _parse_ts_formula, _expand_dot_notation
from py_parsnip.engines.statsmodels_arima import (
    diffuse_burn_in,
    finite_pairs,
    finite_values,
    mask_burn_in,
)


@register_engine("arima_reg", "statsforecast")
class StatsforecastAutoARIMAEngine(TimeSeriesEngine):
    """
    Statsforecast engine for automatic ARIMA parameter selection.

    Auto ARIMA automatically searches for optimal (p,d,q)(P,D,Q)[m] values
    using information criteria (AIC, BIC, AICc) to balance fit quality and complexity.

    Parameters from model spec are used as search constraints:
    - seasonal_period: Seasonality period (required for seasonal models)
    - non_seasonal_ar: Max AR order to consider (default: 5)
    - non_seasonal_differences: Max differencing order (default: 2)
    - non_seasonal_ma: Max MA order to consider (default: 5)
    - seasonal_ar: Max seasonal AR order (default: 2)
    - seasonal_differences: Max seasonal differencing (default: 1)
    - seasonal_ma: Max seasonal MA order (default: 2)

    Note: These are MAX values - auto_arima will search for optimal within these limits.

    Advantages over pmdarima:
    - Compatible with numpy 2.x
    - Faster fitting for large datasets
    - Better handling of exogenous variables
    """

    param_map = {
        "non_seasonal_ar": "max_p",
        "non_seasonal_differences": "max_d",
        "non_seasonal_ma": "max_q",
        "seasonal_ar": "max_P",
        "seasonal_differences": "max_D",
        "seasonal_ma": "max_Q",
        "seasonal_period": "season_length",
    }

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit auto ARIMA model using statsforecast's AutoARIMA.

        Args:
            spec: ModelSpec with ARIMA configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "sales ~ date" or "sales ~ 1")
            date_col: Name of date column, or '__index__' for DatetimeIndex

        Returns:
            Tuple of (fit_data dict, blueprint)

        Note:
            Auto ARIMA automatically selects optimal (p,d,q)(P,D,Q)[m] parameters.
            For univariate ARIMA, use formula like "y ~ 1"
            For ARIMAX with exogenous variables, use "y ~ x1 + x2"
        """
        try:
            from statsforecast.models import AutoARIMA
        except ImportError:
            raise ImportError(
                "statsforecast is not installed. " "Install it with: pip install statsforecast"
            )

        # Infer date column from data
        inferred_date_col = _infer_date_column(
            data,
            spec_date_col=spec.args.get("date_col") if spec.args else None,
            fit_date_col=date_col,
        )

        # Parse formula to get outcome and exogenous variables
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)

        # Expand "." notation to all columns except outcome and date
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        # Validate outcome exists
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # Handle __index__ case
        if inferred_date_col == "__index__":
            # Use DatetimeIndex
            y = data[outcome_name]

            # Get exogenous variables if present
            if exog_vars:
                exog = (
                    data[exog_vars].values
                    if len(exog_vars) > 1
                    else data[exog_vars[0]].values.reshape(-1, 1)
                )
            else:
                exog = None
        else:
            # Use date column as index
            y = data.set_index(inferred_date_col)[outcome_name]

            # Get exogenous variables if present (excluding date column)
            if exog_vars:
                exog_df = data.set_index(inferred_date_col)[exog_vars]
                exog = exog_df.values if len(exog_vars) > 1 else exog_df.values.reshape(-1, 1)
            else:
                exog = None

        # Get auto_arima search parameters from spec
        args = spec.args

        # Seasonal period
        seasonal_period = args.get("seasonal_period", 1)
        if seasonal_period is None:
            seasonal_period = 1

        # Determine if seasonal
        seasonal = seasonal_period > 1

        # Max-order CAPS for the auto search. ``non_seasonal_ar`` / ``non_seasonal_ma``
        # are normally filled by the central frequency-adaptive resolver
        # (py_parsnip.utils.default_params) with a conservative, frequency/length-aware
        # cap when the user leaves them unset; the resolved value is AUTHORITATIVE here.
        # The literal fallbacks below are last-resort only — they fire if resolution was
        # bypassed (defensive error path) or the param is genuinely absent/None. We do
        # NOT re-bucket frequency in the engine (per contract); we just consume the
        # resolved spec.args.
        def _cap(name, fallback):
            v = args.get(name)
            return int(v) if v is not None else fallback

        max_p = _cap("non_seasonal_ar", 5)
        max_d = _cap("non_seasonal_differences", 2)
        max_q = _cap("non_seasonal_ma", 5)
        max_P = (_cap("seasonal_ar", 2)) if seasonal else 0
        max_D = (_cap("seasonal_differences", 1)) if seasonal else 0
        max_Q = (_cap("seasonal_ma", 2)) if seasonal else 0

        # Create AutoARIMA model with search constraints
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Create model with parameters
            model = AutoARIMA(
                season_length=seasonal_period if seasonal else 1,
                max_p=max_p,
                max_d=max_d,
                max_q=max_q,
                max_P=max_P if seasonal else 0,
                max_D=max_D if seasonal else 0,
                max_Q=max_Q if seasonal else 0,
                seasonal=seasonal,
                ic="aicc",  # Use AICc (default in statsforecast)
                stepwise=True,
                trace=False,
            )

            # Fit model - statsforecast uses different API
            # Note: statsforecast expects y as pandas Series or numpy array
            y_values = y.values if isinstance(y, pd.Series) else y

            # Fit using X for exogenous variables
            if exog is not None:
                fitted_model = model.fit(y=y_values, X=exog)
            else:
                fitted_model = model.fit(y=y_values)

        # Get fitted values (in-sample predictions)
        # statsforecast uses predict_in_sample or forward method
        if hasattr(fitted_model, "model_"):
            # Get in-sample fitted values
            try:
                fitted_result = fitted_model.predict_in_sample()
                # Review 2026-04-17 H-T2: statsforecast >=1.6 returns a
                # DataFrame from ``predict_in_sample()`` rather than a dict.
                # Without an explicit DataFrame branch the else-path would
                # assign the whole frame to ``fitted_values`` and corrupt
                # residual arithmetic downstream.
                if isinstance(fitted_result, dict):
                    fitted_values = fitted_result.get("fitted", np.full(len(y_values), np.nan))
                elif hasattr(fitted_result, "columns"):
                    col = (
                        "fitted" if "fitted" in fitted_result.columns else fitted_result.columns[0]
                    )
                    fitted_values = fitted_result[col].values
                else:
                    fitted_values = np.asarray(fitted_result)
            except (AttributeError, KeyError, ValueError) as e:
                warnings.warn(
                    f"[statsforecast_auto_arima] In-sample fitted values unavailable: {e}. "
                    "Setting fitted values to NaN.",
                    stacklevel=2,
                )
                fitted_values = np.full(len(y_values), np.nan)
        else:
            warnings.warn(
                "[statsforecast_auto_arima] In-sample fitted values unavailable "
                "(model not fitted properly). Setting fitted values to NaN.",
                stacklevel=2,
            )
            fitted_values = np.full(len(y_values), np.nan)

        actuals = y_values

        # Extract selected orders (if available)
        # statsforecast AutoARIMA stores model info in model_ dict
        try:
            if (
                hasattr(fitted_model, "model_")
                and isinstance(fitted_model.model_, dict)
                and fitted_model.model_.get("arma") is not None
            ):
                # statsforecast stores the selected orders as
                # ``arma = (p, q, P, Q, season_length, d, D)`` (R forecast layout);
                # it has no "p"/"d"/"q" keys, so reading those gave (0, 0, 0).
                p_, q_, P_, Q_, m_, d_, D_ = (int(v) for v in fitted_model.model_["arma"][:7])
                order = (p_, d_, q_)
                seasonal_order = (P_, D_, Q_, seasonal_period if seasonal else 0)
            elif hasattr(fitted_model, "model_") and isinstance(fitted_model.model_, dict):
                m = fitted_model.model_
                order = (
                    int(m.get("p", 0)),
                    int(m.get("d", 0)),
                    int(m.get("q", 0)),
                )
                seasonal_order = (
                    int(m.get("P", 0)),
                    int(m.get("D", 0)),
                    int(m.get("Q", 0)),
                    seasonal_period if seasonal else 0,
                )
            elif hasattr(fitted_model, "model_") and hasattr(fitted_model.model_, "arma_order"):
                # Fallback for older statsforecast versions
                arma_order = fitted_model.model_.arma_order
                order = (arma_order[0], arma_order[2] if len(arma_order) > 2 else 0, arma_order[1])
                seasonal_order = (0, 0, 0, seasonal_period if seasonal else 0)
            else:
                order = (0, 0, 0)
                seasonal_order = (0, 0, 0, seasonal_period if seasonal else 0)
        except (AttributeError, TypeError, IndexError):
            order = (0, 0, 0)
            seasonal_order = (0, 0, 0, seasonal_period if seasonal else 0)

        # Mask the differencing burn-in: statsforecast's in-sample fitted values
        # for the first d + D*s rows come from the initial state (fitted ~0,
        # residual ~ series level). Treat them as unfitted (NaN) so metrics,
        # residual diagnostics and residual-based widths skip them.
        burn_in = diffuse_burn_in(order, seasonal_order, len(y_values))
        fitted_values = mask_burn_in(fitted_values, burn_in)
        residuals = np.asarray(actuals, dtype=float) - fitted_values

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
        }

        # Return fit data
        fit_data = {
            "model": fitted_model,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": order,
            "seasonal_order": seasonal_order,
            "n_obs": len(y),
            "y_train": actuals,
            "fitted": fitted_values,
            "residuals": residuals,
            "burn_in": burn_in,
            "dates": dates,
            "engine": "statsforecast",
            "train_dates": dates,
        }

        return fit_data, blueprint

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int"] = "numeric",  # type: ignore[override]
        alpha=None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted AutoARIMA model.

        Args:
            fit: ModelFit with fitted model
            new_data: New data for predictions
            type: Prediction type ("numeric" or "conf_int")

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        outcome_name = fit.fit_data["outcome_name"]
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]

        # Determine forecast horizon
        h = len(new_data)

        # Get exogenous variables from new_data if needed
        if exog_vars:
            missing = [v for v in exog_vars if v not in new_data.columns]
            if missing:
                raise ValueError(
                    f"[StatsforecastAutoARIMA] Exogenous variables {missing} not found in new_data. "
                    f"Required: {exog_vars}"
                )
            if date_col == "__index__":
                exog = (
                    new_data[exog_vars].values
                    if len(exog_vars) > 1
                    else new_data[exog_vars[0]].values.reshape(-1, 1)
                )
            else:
                exog = (
                    new_data[exog_vars].values
                    if len(exog_vars) > 1
                    else new_data[exog_vars[0]].values.reshape(-1, 1)
                )
        else:
            exog = None

        # Make predictions.
        # Review 2026-04-17 C4: when caller wants confidence intervals we must
        # request them explicitly via ``level=[...]`` — otherwise statsforecast
        # returns only the point forecast and we silently emit NaN bounds.
        if type == "conf_int":
            if exog is not None:
                forecast_result = model.predict(h=h, level=[90], X=exog)
            else:
                forecast_result = model.predict(h=h, level=[90])
        elif type == "quantile":  # type: ignore[comparison-overlap]
            # Review 2026-04-17 L-T1: surface clear NotImplementedError instead
            # of the previous generic ValueError, guiding users to a peer engine
            # (statsmodels/pmdarima) with quantile support.
            raise NotImplementedError(
                "statsforecast AutoARIMA engine does not support type='quantile'. "
                "Use the 'statsmodels' or 'pmdarima' engine for quantile predictions."
            )
        else:
            if exog is not None:
                forecast_result = model.predict(h=h, X=exog)
            else:
                forecast_result = model.predict(h=h)

        # Extract forecast values
        # statsforecast >=1.6 returns a DataFrame; older versions return a dict.
        if isinstance(forecast_result, dict):
            predictions = forecast_result["mean"]
        elif hasattr(forecast_result, "columns"):
            # DataFrame return — extract mean/point forecast column
            col = "mean" if "mean" in forecast_result.columns else forecast_result.columns[0]
            predictions = forecast_result[col].values
        else:
            predictions = np.asarray(forecast_result)

        # Extract date index for predictions
        if date_col == "__index__":
            date_index = new_data.index
        else:
            date_index = new_data[date_col]

        if type == "numeric":
            return pd.DataFrame({".pred": predictions}, index=date_index)
        elif type == "conf_int":
            # Review 2026-04-17 C4: statsforecast returns the 90% level bounds
            # under ``lo-90`` / ``hi-90`` keys; older paths also supported bare
            # ``lo`` / ``hi`` so we check both for compatibility.
            if isinstance(forecast_result, dict):
                lo = forecast_result.get("lo-90", forecast_result.get("lo"))
                hi = forecast_result.get("hi-90", forecast_result.get("hi"))
                if lo is not None and hi is not None:
                    return pd.DataFrame(
                        {
                            ".pred": predictions,
                            ".pred_lower": np.asarray(lo),
                            ".pred_upper": np.asarray(hi),
                        },
                        index=date_index,
                    )

            # No intervals available - return point forecast with NaN intervals
            warnings.warn(
                "[statsforecast_auto_arima] Prediction intervals not available. "
                "Returning NaN for .pred_lower and .pred_upper.",
                stacklevel=2,
            )
            return pd.DataFrame(
                {
                    ".pred": predictions,
                    ".pred_lower": np.full(len(predictions), np.nan),
                    ".pred_upper": np.full(len(predictions), np.nan),
                },
                index=date_index,
            )
        else:
            raise ValueError(f"type='{type}' not supported for ARIMA. Use 'numeric' or 'conf_int'")

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Not used - ARIMA uses raw data path via fit_raw()"""
        raise NotImplementedError("ARIMA uses fit_raw() method, not fit()")

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """Not used - ARIMA uses raw data path via predict_raw()"""
        raise NotImplementedError("ARIMA uses predict_raw() method, not predict()")

    def _calculate_residual_diagnostics(self, residuals: np.ndarray) -> Dict[str, float]:
        """Calculate residual diagnostics for model validation"""
        import statsmodels.stats.diagnostic as sm_diag
        from scipy import stats as scipy_stats

        results = {}
        n = len(residuals)

        # Ljung-Box test for autocorrelation
        try:
            n_lags = max(1, min(10, n // 5))
            lb_result = sm_diag.acorr_ljungbox(residuals, lags=n_lags)
            results["ljung_box_stat"] = lb_result["lb_stat"].iloc[-1]
            results["ljung_box_p"] = lb_result["lb_pvalue"].iloc[-1]
        except Exception as e:
            warnings.warn(f"[statsforecast_auto_arima] Ljung-Box test failed: {e}", stacklevel=2)
            results["ljung_box_stat"] = np.nan
            results["ljung_box_p"] = np.nan

        # Shapiro-Wilk test for normality
        if n >= 3:
            shapiro_stat, shapiro_p = scipy_stats.shapiro(residuals)
            results["shapiro_wilk_stat"] = shapiro_stat
            results["shapiro_wilk_p"] = shapiro_p
        else:
            results["shapiro_wilk_stat"] = np.nan
            results["shapiro_wilk_p"] = np.nan

        # Breusch-Pagan not applicable for ARIMA (no exog matrix in OLS format)
        results["breusch_pagan_stat"] = np.nan
        results["breusch_pagan_p"] = np.nan

        return results

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Coefficients: ARIMA parameters (ar, ma, seasonal terms)
            - Stats: Comprehensive metrics by split + residual diagnostics
        """
        from py_parsnip.utils.metrics_utils import calculate_engine_metrics

        model = fit.fit_data["model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        # Training data
        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        dates = fit.fit_data.get("dates")

        if y_train is not None and fitted is not None:
            # Create forecast: actuals where they exist, fitted where they don't
            forecast_train = pd.Series(y_train).combine_first(pd.Series(fitted)).values

            train_df = pd.DataFrame(
                {
                    "actuals": y_train,
                    "fitted": fitted,
                    "forecast": forecast_train,
                    "residuals": residuals if residuals is not None else y_train - fitted,
                    "split": "train",
                }
            )

            # Add date column if available
            if dates is not None and len(dates) == len(train_df):
                train_df.insert(0, "date", dates)

            # Add model metadata
            train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # Test data (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            # Create forecast
            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": forecast_test,
                    "residuals": test_residuals,
                    "split": "test",
                }
            )

            # Add date column if available
            # Review 2026-04-17 H-T3: Check '__index__' FIRST so DatetimeIndex
            # path is not masked by a stray 'date' column name collision, mirroring
            # statsmodels_arima.extract_outputs().
            date_col = fit.fit_data.get("date_col")
            if date_col == "__index__":
                test_df.insert(0, "date", test_data.index.values)
            elif date_col and date_col in test_data.columns:
                test_df.insert(0, "date", test_data[date_col].values)

            # Add model metadata
            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        # Extract ARIMA parameters as "coefficients"
        coefficients_list = []

        order = fit.fit_data.get("order", (0, 0, 0))
        seasonal_order = fit.fit_data.get("seasonal_order", (0, 0, 0, 0))

        # Add order information as hyperparameters
        coefficients_list.extend(
            [
                {
                    "variable": "ar_order",
                    "coefficient": float(order[0]),
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                },
                {
                    "variable": "diff_order",
                    "coefficient": float(order[1]),
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                },
                {
                    "variable": "ma_order",
                    "coefficient": float(order[2]),
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                },
                {
                    "variable": "seasonal_ar_order",
                    "coefficient": float(seasonal_order[0]),
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                },
                {
                    "variable": "seasonal_diff_order",
                    "coefficient": float(seasonal_order[1]),
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                },
                {
                    "variable": "seasonal_ma_order",
                    "coefficient": float(seasonal_order[2]),
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                },
                {
                    "variable": "seasonal_period",
                    "coefficient": float(seasonal_order[3]) if len(seasonal_order) > 3 else np.nan,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                },
            ]
        )

        coefficients = pd.DataFrame(coefficients_list)

        # Add model metadata
        coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        coefficients["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = calculate_engine_metrics(*finite_pairs(y_train, fitted))
            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Test metrics (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values

            test_metrics = calculate_engine_metrics(
                np.asarray(test_actuals), np.asarray(test_predictions)
            )
            for metric_name, value in test_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "test",
                    }
                )

        # Model information
        n_obs = fit.fit_data.get("n_obs", 0)
        stats_rows.extend(
            [
                {"metric": "n_obs_train", "value": n_obs, "split": "train"},
                {"metric": "ar_order", "value": float(order[0]), "split": ""},
                {"metric": "diff_order", "value": float(order[1]), "split": ""},
                {"metric": "ma_order", "value": float(order[2]), "split": ""},
                {
                    "metric": "seasonal_period",
                    "value": float(seasonal_order[3]) if len(seasonal_order) > 3 else 0,
                    "split": "",
                },
            ]
        )

        # Residual diagnostics
        if residuals is not None and len(residuals) > 0:
            diagnostics = self._calculate_residual_diagnostics(finite_values(residuals))
            for key, value in diagnostics.items():
                stats_rows.append({"metric": key, "value": value, "split": "train"})

        # Add training date range (uses stored train_dates from fit_data)
        stored_dates = fit.fit_data.get("train_dates", dates)
        if stored_dates is not None and len(stored_dates) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(stored_dates[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(stored_dates[-1]), "split": "train"},
                ]
            )

        stats = pd.DataFrame(stats_rows)

        # Add model metadata
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
