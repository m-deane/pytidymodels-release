"""
Statsmodels engine for Exponential Smoothing models

Implements ETS (Error, Trend, Seasonality) models using statsmodels:
- Simple Exponential Smoothing
- Holt's Linear Method
- Holt-Winters Seasonal Method

Uses statsmodels.tsa.holtwinters.ExponentialSmoothing for all variants.
"""

import warnings
from typing import Dict, Any, List, Literal, Optional, Union
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine, _normalize_alpha, _alpha_to_col_name
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.models.exp_smoothing import coerce_ets_component
from py_hardhat import MoldedData
from py_parsnip.utils.time_series_utils import _parse_ts_formula, _expand_dot_notation


@register_engine("exp_smoothing", "statsmodels")
class StatsmodelsExpSmoothingEngine(TimeSeriesEngine):
    """
    Statsmodels engine for Exponential Smoothing models.

    Parameter mapping: tidymodels → statsmodels
    - seasonal_period → seasonal_periods
    - error → error (same)
    - trend → trend (same, but None → None)
    - season → seasonal (same, but None → None)
    - damping → damped_trend

    Model selection:
    - Simple ES: trend=None, seasonal=None
    - Holt: trend set, seasonal=None
    - Holt-Winters: trend and seasonal both set
    """

    param_map = {
        "seasonal_period": "seasonal_periods",
        "error": "error",
        "trend": "trend",
        "season": "seasonal",
        "damping": "damped_trend",
    }

    def fit_raw(  # type: ignore[override]
        self, spec: ModelSpec, data: pd.DataFrame, formula: str, date_col: str
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit Exponential Smoothing model using raw data (bypasses hardhat molding).

        Args:
            spec: ModelSpec with Exponential Smoothing configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "sales ~ date" or "sales ~ 1")
            date_col: Name of date column or '__index__' for DatetimeIndex

        Returns:
            Tuple of (fit_data dict, blueprint)

        Note:
            Exponential Smoothing is univariate - no exogenous variables.
            Formula should be "y ~ 1" or "y ~ date" (date used for index only).
        """
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        # Parse formula to extract outcome (exog_vars will be empty for ETS)
        outcome_name, exog_vars = _parse_ts_formula(formula, date_col)

        # Expand "." notation to all columns except outcome and date
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, date_col)

        # Validate outcome exists
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # Get outcome series
        y = data[outcome_name]

        # Handle time index
        if date_col == "__index__":
            # Data is already indexed by datetime
            if not isinstance(data.index, pd.DatetimeIndex):
                raise ValueError(
                    f"date_col is '__index__' but data does not have DatetimeIndex. "
                    f"Got index type: {type(data.index).__name__}"
                )
            y = data[outcome_name]
        elif date_col is not None:
            # Set datetime column as index
            y = data.set_index(date_col)[outcome_name]

        # Get parameters
        args = spec.args
        seasonal_period = args.get("seasonal_period")
        error = args.get("error", "additive")
        trend = args.get("trend")  # Can be None
        season = args.get("season")  # Can be None
        damping = args.get("damping", False)

        # "none" (any case) is the absent component. statsmodels wants None.
        trend_param = coerce_ets_component(trend)
        season_param = coerce_ets_component(season)

        # Create ExponentialSmoothing model
        # Note: ExponentialSmoothing constructor doesn't take error parameter directly
        # It's specified in the fit() method
        model_kwargs = {
            "trend": trend_param,
            "seasonal": season_param,
        }

        # Add seasonal_periods only if seasonal component exists
        if season_param is not None:
            if seasonal_period is None:
                raise ValueError("seasonal_period must be specified when season is not None")
            model_kwargs["seasonal_periods"] = seasonal_period

        # Add damped_trend only if trend exists
        if trend_param is not None:
            model_kwargs["damped_trend"] = damping

        # Create model
        model = ExponentialSmoothing(y, **model_kwargs)

        # Fit with minimal output

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Fit with error type (not specified in constructor)
            # For newer statsmodels, error is called 'error', older versions don't support it
            try:
                fitted_model = model.fit(optimized=True, use_brute=False)
            except (ValueError, np.linalg.LinAlgError) as e:
                # Fallback for older statsmodels or convergence issues
                warnings.warn(
                    f"[exp_smoothing] Optimized fit failed ({e}), using default fit",
                    RuntimeWarning,
                    stacklevel=2,
                )
                fitted_model = model.fit()

        # Get fitted values and residuals
        fitted_values = fitted_model.fittedvalues.values
        actuals = y.values if isinstance(y, pd.Series) else y
        residuals = (
            fitted_model.resid.values if hasattr(fitted_model, "resid") else actuals - fitted_values
        )

        # Extract dates
        if date_col == "__index__":
            dates = data.index.values
        elif date_col is not None:
            dates = data[date_col].values
        else:
            # Fallback to integer index
            dates = np.arange(len(y))

        # Create blueprint
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "date_col": date_col,
            "seasonal_period": seasonal_period,
            "error": error,
            "trend": trend,
            "season": season,
            "damping": damping,
        }

        # Determine method name
        if trend is None and season is None:
            method = "simple"
        elif trend is not None and season is None:
            method = "holt"
        else:
            method = "holt-winters"

        # Return fit data
        fit_data = {
            "model": fitted_model,
            "outcome_name": outcome_name,
            "seasonal_period": seasonal_period,
            "method": method,
            "n_obs": len(y),
            "y_train": actuals,
            "fitted": fitted_values,
            "residuals": residuals,
            "dates": dates,
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for Exponential Smoothing - use fit_raw() instead"""
        raise NotImplementedError("Exponential Smoothing uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for Exponential Smoothing - use predict_raw() instead"""
        raise NotImplementedError("Exponential Smoothing uses predict_raw() instead of predict()")

    def _ets_simulate(self, model, n_periods, n_simulations=1000):
        """Run simulations for ETS model, returning (n_periods, n_simulations) array."""
        simulations = model.simulate(
            nsimulations=n_periods,
            repetitions=n_simulations,
            anchor="end",
        )
        sim_values = simulations.values if hasattr(simulations, "values") else simulations
        if sim_values.ndim == 1:
            raise ValueError("Need multiple simulations for intervals")
        return sim_values

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted Exponential Smoothing model.

        Args:
            fit: ModelFit with fitted model
            new_data: DataFrame with forecast horizon (length determines forecast periods)
            type: Prediction type
                - "numeric": Point forecasts
                - "conf_int": Forecasts with prediction intervals
                - "quantile": Quantile forecasts (requires alpha)
            alpha: Quantile level(s) for type="quantile". Float or list of floats.

        Returns:
            DataFrame with predictions

        Note:
            Exponential Smoothing is univariate, so new_data just needs length.
            If new_data has a date column, it will be used for indexing.
        """
        if type not in ("numeric", "conf_int", "quantile"):
            raise ValueError(
                f"exp_smoothing supports type='numeric', 'conf_int', or 'quantile', got '{type}'"
            )

        model = fit.fit_data["model"]

        # Determine forecast horizon
        n_periods = len(new_data)

        # Get date column from blueprint (if present).
        # Review 2026-04-17 M-T2: branch on ``__index__`` first so models fit
        # with a DatetimeIndex (rather than an explicit date column) still
        # carry meaningful dates on the returned prediction frame.
        date_col = fit.blueprint.get("date_col") if isinstance(fit.blueprint, dict) else None
        if date_col == "__index__":
            date_index = new_data.index
        elif date_col and date_col in new_data.columns:
            date_index = new_data[date_col]
        else:
            date_index = None

        # In-sample detection: if the requested dates fall within the training
        # window, return DATE-MATCHED fitted values instead of forecasting forward.
        # Fall back to a datetime column inferred from new_data when the blueprint
        # did not record one, so CV/backtest interior windows are detected.
        train_dates = fit.fit_data.get("dates")
        requested_dates = date_index
        if requested_dates is None:
            inferred = self._infer_date_column(new_data)
            if inferred == "__index__":
                requested_dates = new_data.index
            elif inferred is not None:
                requested_dates = new_data[inferred]
        all_in_sample = False
        if train_dates is not None and requested_dates is not None and len(new_data) > 0:
            try:
                _, oos_mask = self._split_in_out(
                    requested_dates, train_dates, fit.fit_data.get("fitted")
                )
                all_in_sample = not bool(np.any(oos_mask))
            except (TypeError, ValueError):
                all_in_sample = False

        if all_in_sample:
            in_sample_vals, _ = self._split_in_out(
                requested_dates, train_dates, fit.fit_data.get("fitted")
            )
            if type == "numeric":
                result = pd.DataFrame({".pred": in_sample_vals})
            else:
                # conf_int / quantile: build symmetric intervals/quantiles from the
                # in-sample residual std (no horizon growth for fitted values).
                residuals = fit.fit_data.get("residuals")
                if residuals is not None and len(residuals) > 1:
                    resid_std = np.std(residuals, ddof=1)
                else:
                    resid_std = np.nanstd(in_sample_vals) * 0.1
                if type == "conf_int":
                    result = pd.DataFrame(
                        {
                            ".pred": in_sample_vals,
                            ".pred_lower": in_sample_vals - 1.96 * resid_std,
                            ".pred_upper": in_sample_vals + 1.96 * resid_std,
                        }
                    )
                else:  # quantile
                    from scipy.stats import norm

                    alphas = _normalize_alpha(alpha)
                    if alphas is None:
                        raise ValueError("alpha parameter is required for type='quantile'")
                    result = pd.DataFrame({".pred": in_sample_vals})
                    for a in alphas:
                        result[_alpha_to_col_name(a)] = in_sample_vals + norm.ppf(a) * resid_std
                    if len(alphas) == 1:
                        a = alphas[0]
                        if a < 0.5:
                            result[".pred_lower"] = in_sample_vals + norm.ppf(a) * resid_std
                            result[".pred_upper"] = in_sample_vals + norm.ppf(1 - a) * resid_std
                        elif a > 0.5:
                            result[".pred_lower"] = in_sample_vals + norm.ppf(1 - a) * resid_std
                            result[".pred_upper"] = in_sample_vals + norm.ppf(a) * resid_std
            if date_index is not None:
                result.index = date_index
            return result

        # Make predictions
        if type == "quantile":
            alphas = _normalize_alpha(alpha)
            if alphas is None:
                raise ValueError("alpha parameter is required for type='quantile'")

            forecast = model.forecast(steps=n_periods)
            result = pd.DataFrame({".pred": forecast.values})

            # Use simulation-based quantiles (most reliable for ETS)
            try:
                sim_values = self._ets_simulate(model, n_periods)
                for a in alphas:
                    col_name = _alpha_to_col_name(a)
                    result[col_name] = np.percentile(sim_values, a * 100, axis=1)
            except Exception:
                # Fallback: normal approximation from residuals
                from scipy.stats import norm

                residuals = fit.fit_data.get("residuals")
                if residuals is not None and len(residuals) > 1:
                    resid_std = np.std(residuals, ddof=1)
                else:
                    resid_std = np.abs(forecast.values).mean() * 0.1
                for a in alphas:
                    col_name = _alpha_to_col_name(a)
                    z = norm.ppf(a)
                    se = resid_std * np.sqrt(np.arange(1, n_periods + 1))
                    result[col_name] = forecast.values + z * se

            # Single alpha: also add .pred_lower/.pred_upper
            if len(alphas) == 1:
                a = alphas[0]
                if a < 0.5:
                    result[".pred_lower"] = result[_alpha_to_col_name(a)]
                    # Compute symmetric upper bound
                    upper_col = _alpha_to_col_name(1 - a)
                    if upper_col in result.columns:
                        result[".pred_upper"] = result[upper_col]
                    else:
                        try:
                            sim_values = self._ets_simulate(model, n_periods)
                            result[".pred_upper"] = np.percentile(sim_values, (1 - a) * 100, axis=1)
                        except Exception:
                            from scipy.stats import norm

                            residuals = fit.fit_data.get("residuals")
                            resid_std = (
                                np.std(residuals, ddof=1)
                                if residuals is not None and len(residuals) > 1
                                else np.abs(forecast.values).mean() * 0.1
                            )
                            z = norm.ppf(1 - a)
                            se = resid_std * np.sqrt(np.arange(1, n_periods + 1))
                            result[".pred_upper"] = forecast.values + z * se
                elif a > 0.5:
                    result[".pred_upper"] = result[_alpha_to_col_name(a)]
                    lower_col = _alpha_to_col_name(1 - a)
                    if lower_col in result.columns:
                        result[".pred_lower"] = result[lower_col]
                    else:
                        try:
                            sim_values = self._ets_simulate(model, n_periods)
                            result[".pred_lower"] = np.percentile(sim_values, (1 - a) * 100, axis=1)
                        except Exception:
                            from scipy.stats import norm

                            residuals = fit.fit_data.get("residuals")
                            resid_std = (
                                np.std(residuals, ddof=1)
                                if residuals is not None and len(residuals) > 1
                                else np.abs(forecast.values).mean() * 0.1
                            )
                            z = norm.ppf(1 - a)
                            se = resid_std * np.sqrt(np.arange(1, n_periods + 1))
                            result[".pred_lower"] = forecast.values + z * se

            if date_index is not None:
                result.index = date_index
            return result

        elif type == "numeric":
            # Point forecasts
            forecast = model.forecast(steps=n_periods)
            result = pd.DataFrame({".pred": forecast.values})
            if date_index is not None:
                result.index = date_index
            return result
        else:  # conf_int
            # Get forecast point estimates
            forecast = model.forecast(steps=n_periods)

            # Use simulation-based prediction intervals (proper statistical method)
            try:
                sim_values = self._ets_simulate(model, n_periods)
                lower = np.percentile(sim_values, 2.5, axis=1)
                upper = np.percentile(sim_values, 97.5, axis=1)
            except Exception:
                # Fallback: use summary_frame if available (ETSResults)
                try:
                    summary = model.get_forecast(steps=n_periods).summary_frame(alpha=0.05)
                    lower = (
                        summary["pi_lower"].values
                        if "pi_lower" in summary.columns
                        else summary.iloc[:, -2].values
                    )
                    upper = (
                        summary["pi_upper"].values
                        if "pi_upper" in summary.columns
                        else summary.iloc[:, -1].values
                    )
                except Exception:
                    # Final fallback: residual-based intervals (improved formula)
                    residuals = fit.fit_data.get("residuals")
                    if residuals is not None and len(residuals) > 1:
                        resid_std = np.std(residuals, ddof=1)
                    else:
                        resid_std = np.abs(forecast.values).mean() * 0.1
                    margin = 1.96 * resid_std * np.sqrt(np.arange(1, n_periods + 1))
                    lower = forecast.values - margin
                    upper = forecast.values + margin

            result = pd.DataFrame(
                {
                    ".pred": forecast.values,
                    ".pred_lower": lower,
                    ".pred_upper": upper,
                }
            )
            if date_index is not None:
                result.index = date_index
            return result

    # _calculate_metrics and _calculate_residual_diagnostics inherited from TimeSeriesEngine

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals, dates
            - Coefficients: Smoothing parameters (alpha, beta, gamma)
            - Stats: Comprehensive metrics by split + residual diagnostics + model info
        """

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
            # Use fitted values directly as 'forecast'
            forecast_train = np.array(fitted)

            train_df = pd.DataFrame(
                {
                    "date": dates if dates is not None else np.arange(len(y_train)),
                    "actuals": y_train,
                    "fitted": fitted,  # In-sample predictions
                    "forecast": forecast_train,  # Actuals where available, fitted otherwise
                    "residuals": residuals if residuals is not None else y_train - fitted,
                    "split": "train",
                }
            )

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

            # Try to get dates from test data
            test_dates = None
            if dates is not None:
                # Try to find date column in test data
                for col in test_data.columns:
                    if pd.api.types.is_datetime64_any_dtype(test_data[col]):
                        test_dates = test_data[col].values
                        break
            if test_dates is None:
                test_dates = np.arange(len(test_actuals))

            forecast_test = np.array(test_predictions)

            test_df = pd.DataFrame(
                {
                    "date": test_dates,
                    "actuals": test_actuals,
                    "fitted": test_predictions,  # Out-of-sample predictions
                    "forecast": forecast_test,  # Actuals where available, fitted otherwise
                    "residuals": test_residuals,
                    "split": "test",
                }
            )

            # Add model metadata
            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        coef_rows = []

        # Extract smoothing parameters from fitted model
        # Alpha (level smoothing parameter)
        if hasattr(model, "params") and "smoothing_level" in model.params:
            alpha = model.params["smoothing_level"]
            coef_rows.append(
                {
                    "variable": "alpha (smoothing_level)",
                    "coefficient": alpha,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

        # Beta (trend smoothing parameter)
        if hasattr(model, "params") and "smoothing_trend" in model.params:
            beta = model.params["smoothing_trend"]
            coef_rows.append(
                {
                    "variable": "beta (smoothing_trend)",
                    "coefficient": beta,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

        # Gamma (seasonal smoothing parameter)
        if hasattr(model, "params") and "smoothing_seasonal" in model.params:
            gamma = model.params["smoothing_seasonal"]
            coef_rows.append(
                {
                    "variable": "gamma (smoothing_seasonal)",
                    "coefficient": gamma,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

        # Phi (damping parameter)
        if hasattr(model, "params") and "damping_trend" in model.params:
            phi = model.params["damping_trend"]
            coef_rows.append(
                {
                    "variable": "phi (damping_trend)",
                    "coefficient": phi,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

        # Initial level
        if hasattr(model, "params") and "initial_level" in model.params:
            l0 = model.params["initial_level"]
            coef_rows.append(
                {
                    "variable": "l0 (initial_level)",
                    "coefficient": l0,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

        # Initial trend
        if hasattr(model, "params") and "initial_trend" in model.params:
            b0 = model.params["initial_trend"]
            coef_rows.append(
                {
                    "variable": "b0 (initial_trend)",
                    "coefficient": b0,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

        coefficients = (
            pd.DataFrame(coef_rows)
            if coef_rows
            else pd.DataFrame(
                {
                    "variable": [],
                    "coefficient": [],
                    "std_error": [],
                    "t_stat": [],
                    "p_value": [],
                    "ci_0.025": [],
                    "ci_0.975": [],
                    "vif": [],
                }
            )
        )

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
            train_metrics = self._calculate_metrics(y_train, fitted)

            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Test metrics (if evaluated) — re-extract from evaluation_data for safety
        if "test_predictions" in fit.evaluation_data:
            _test_data = fit.evaluation_data["test_data"]
            _test_preds = fit.evaluation_data["test_predictions"]
            _outcome_col = fit.evaluation_data["outcome_col"]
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

        # Residual diagnostics (on training data)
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

        # Model information
        blueprint = fit.blueprint
        method = fit.fit_data.get("method", "unknown")
        seasonal_period = fit.fit_data.get("seasonal_period")

        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.get("formula", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "method", "value": method, "split": ""},
                {
                    "metric": "seasonal_period",
                    "value": seasonal_period if seasonal_period is not None else 0,
                    "split": "",
                },
                {
                    "metric": "error",
                    "value": blueprint.get("error", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {
                    "metric": "trend",
                    "value": str(blueprint.get("trend", "")) if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {
                    "metric": "season",
                    "value": (
                        str(blueprint.get("season", "")) if isinstance(blueprint, dict) else ""
                    ),
                    "split": "",
                },
                {
                    "metric": "damping",
                    "value": (
                        blueprint.get("damping", False) if isinstance(blueprint, dict) else False
                    ),
                    "split": "",
                },
                {
                    "metric": "aic",
                    "value": model.aic if hasattr(model, "aic") else np.nan,
                    "split": "",
                },
                {
                    "metric": "bic",
                    "value": model.bic if hasattr(model, "bic") else np.nan,
                    "split": "",
                },
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
            ]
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

        # Store summary text for optional retrieval via fit.summary()
        try:
            summary_text = str(model.summary())
            fit.fit_data["summary_text"] = summary_text
        except Exception as e:
            warnings.warn(
                f"[statsmodels_exp_smoothing] Model summary extraction failed: {e}", stacklevel=2
            )

        return outputs, coefficients, stats
