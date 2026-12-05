"""
Statsmodels engine for ARIMA regression

SARIMAX (Seasonal ARIMA with eXogenous variables) implementation.
Handles both non-seasonal and seasonal ARIMA models.
"""

import warnings
from typing import Dict, Any, List, Literal, Optional, Union
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine, _normalize_alpha, _alpha_to_col_name
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils import (
    _infer_date_column,
    _parse_ts_formula,
    _expand_dot_notation,
    positional_index_if_irregular,
)


def diffuse_burn_in(order, seasonal_order, n_obs: int, fitted_model: Any = None) -> int:
    """Number of leading in-sample rows to mask as unfitted for an ARIMA fit.

    statsmodels' SARIMAX starts the differenced (and, with
    ``enforce_stationarity=False``, the AR) states from an approximate diffuse
    prior, so the first one-step predictions are ~0 and their residuals are of
    the order of the series level. Those rows corrupt train metrics, residual-
    based interval widths and any stage-2 model trained on the residuals.

    The count is ``d + D*s`` (the differencing burn-in) or statsmodels' own
    ``loglikelihood_burn`` (the rows it leaves out of the likelihood), whichever
    is larger. It is capped at ``n_obs - 1`` so at least one row stays fitted.
    """
    try:
        d = int(order[1]) if order is not None and len(order) > 1 else 0
    except (TypeError, ValueError):
        d = 0
    try:
        D = int(seasonal_order[1]) if seasonal_order is not None and len(seasonal_order) > 3 else 0
        s = int(seasonal_order[3]) if seasonal_order is not None and len(seasonal_order) > 3 else 0
    except (TypeError, ValueError):
        D, s = 0, 0
    burn = max(d, 0) + (max(D, 0) * s if s > 1 else 0)
    llf_burn = getattr(fitted_model, "loglikelihood_burn", None)
    if llf_burn is not None:
        try:
            burn = max(burn, int(llf_burn))
        except (TypeError, ValueError):
            pass
    return int(max(0, min(burn, max(int(n_obs) - 1, 0))))


def mask_burn_in(values, burn: int) -> np.ndarray:
    """Return a float copy of ``values`` with the first ``burn`` entries set to NaN."""
    out = np.array(values, dtype=float, copy=True)
    if burn > 0:
        out[:burn] = np.nan
    return out


def finite_pairs(actuals, fitted):
    """Keep only rows where both the actual and the fitted value are finite."""
    a = np.asarray(actuals, dtype=float)
    f = np.asarray(fitted, dtype=float)
    ok = np.isfinite(a) & np.isfinite(f)
    return a[ok], f[ok]


def finite_values(values) -> np.ndarray:
    """Drop non-finite entries (masked burn-in rows) from a residual vector."""
    v = np.asarray(values, dtype=float)
    return v[np.isfinite(v)]


@register_engine("arima_reg", "statsmodels")
class StatsmodelsARIMAEngine(TimeSeriesEngine):
    """
    Statsmodels engine for ARIMA models.

    Parameter mapping: tidymodels → statsmodels
    - non_seasonal_ar → p (in order tuple)
    - non_seasonal_differences → d (in order tuple)
    - non_seasonal_ma → q (in order tuple)
    - seasonal_ar → P (in seasonal_order tuple)
    - seasonal_differences → D (in seasonal_order tuple)
    - seasonal_ma → Q (in seasonal_order tuple)
    - seasonal_period → m (in seasonal_order tuple)
    """

    param_map = {
        "non_seasonal_ar": "p",
        "non_seasonal_differences": "d",
        "non_seasonal_ma": "q",
        "seasonal_ar": "P",
        "seasonal_differences": "D",
        "seasonal_ma": "Q",
        "seasonal_period": "m",
    }

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit ARIMA model using raw data (bypasses hardhat molding).

        Args:
            spec: ModelSpec with ARIMA configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "sales ~ date" or "sales ~ 1")
            date_col: Inferred date column name from ModelSpec (can be '__index__' for DatetimeIndex)
            original_training_data: Original training data before recipe preprocessing
                                   (used to recover date column if removed by recipe)

        Returns:
            Tuple of (fit_data dict, blueprint)

        Note:
            ARIMA requires proper time series data structure.
            For univariate ARIMA, use formula like "y ~ 1"
            For ARIMAX with exogenous variables, use "y ~ x1 + x2"
        """
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        # Use provided date_col if given (already inferred by ModelSpec),
        # otherwise infer it here
        if date_col is None:
            try:
                inferred_date_col = _infer_date_column(data, spec_date_col=None, fit_date_col=None)
            except ValueError:
                # Date not found in data - try to recover from original_training_data
                if original_training_data is not None:
                    inferred_date_col = _infer_date_column(
                        original_training_data, spec_date_col=None, fit_date_col=None
                    )
                    # Add date column to data from original_training_data
                    if inferred_date_col != "__index__" and inferred_date_col not in data.columns:
                        if len(data) == len(original_training_data):
                            data = data.copy()
                            data[inferred_date_col] = original_training_data[
                                inferred_date_col
                            ].values
                        else:
                            data = data.copy()
                            data[inferred_date_col] = (
                                original_training_data[inferred_date_col].iloc[-len(data) :].values
                            )
                else:
                    raise  # Re-raise original error if no original_training_data
        else:
            # date_col was already inferred by ModelSpec, use it directly
            inferred_date_col = date_col

        # Parse formula to extract outcome and exogenous variables
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)

        # Expand "." notation to all columns except outcome and date
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        # Validate outcome exists
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # Handle DatetimeIndex vs regular date column
        if inferred_date_col == "__index__":
            # Use existing DatetimeIndex
            y = data[outcome_name]
            if exog_vars:
                exog = data[exog_vars]
            else:
                exog = None
        else:
            # Set date column as index
            y = data.set_index(inferred_date_col)[outcome_name]
            if exog_vars:
                exog = data.set_index(inferred_date_col)[exog_vars]
            else:
                exog = None

        # Dates with no inferable frequency: fit on positions so forecasts work.
        y, exog = positional_index_if_irregular(y, exog)

        # Build order and seasonal_order tuples (cast to int for defense-in-depth)
        args = spec.args
        order = (
            int(args.get("non_seasonal_ar", 0)),
            int(args.get("non_seasonal_differences", 0)),
            int(args.get("non_seasonal_ma", 0)),
        )

        seasonal_period = args.get("seasonal_period", 0)
        if seasonal_period is None:
            seasonal_period = 0
        seasonal_period = int(seasonal_period)

        seasonal_order = (
            int(args.get("seasonal_ar", 0)),
            int(args.get("seasonal_differences", 0)),
            int(args.get("seasonal_ma", 0)),
            seasonal_period,
        )

        # Determine trend (intercept) setting
        with_intercept = args.get("with_intercept", True)
        trend = "c" if with_intercept else "n"

        # Create and fit SARIMAX model
        model = SARIMAX(
            y,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        # Fit with minimal output
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted_model = model.fit(disp=False)

        # Get fitted values and residuals. The first rows come from the diffuse
        # initial state (fitted ~0, residual ~ series level); mask them as
        # unfitted (NaN) so metrics, interval widths and diagnostics skip them.
        burn_in = diffuse_burn_in(order, seasonal_order, len(y), fitted_model)
        fitted_values = mask_burn_in(fitted_model.fittedvalues.values, burn_in)
        actuals = y.values if isinstance(y, pd.Series) else y
        residuals = mask_burn_in(fitted_model.resid.values, burn_in)

        # Extract dates for outputs DataFrame
        if inferred_date_col == "__index__":
            dates = data.index.values
        else:
            dates = data[inferred_date_col].values

        # Create blueprint
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,  # Store exogenous variables (excluding date)
            "date_col": inferred_date_col,  # Store '__index__' or column name
            "order": order,
            "seasonal_order": seasonal_order,
        }

        # Return fit data
        fit_data = {
            "model": fitted_model,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,  # Store for prediction validation
            "date_col": inferred_date_col,  # Store for prediction
            "order": order,
            "seasonal_order": seasonal_order,
            "n_obs": len(y),
            "y_train": actuals,
            "fitted": fitted_values,
            "residuals": residuals,
            "burn_in": burn_in,
            "dates": dates,
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for ARIMA - use fit_raw() instead"""
        raise NotImplementedError("ARIMA uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for ARIMA - use predict_raw() instead"""
        raise NotImplementedError("ARIMA uses predict_raw() instead of predict()")

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted ARIMA model.

        Args:
            fit: ModelFit with fitted ARIMA model
            new_data: DataFrame with same structure as training
                      (Must have exogenous variables if used in training)
            type: Prediction type
                - "numeric": Point forecasts
                - "conf_int": Forecasts with prediction intervals
                - "quantile": Quantile forecasts (requires alpha)
            alpha: Quantile level(s) for type="quantile". Float or list of floats.

        Returns:
            DataFrame with predictions indexed by date

        Note:
            For pure ARIMA (no exog), new_data just needs length and date.
            For ARIMAX, new_data must contain exogenous variables.
        """
        if type not in ("numeric", "conf_int", "quantile"):
            raise ValueError(
                f"arima_reg supports type='numeric', 'conf_int', or 'quantile', got '{type}'"
            )

        model = fit.fit_data["model"]
        exog_vars = fit.fit_data.get("exog_vars", [])
        fit_date_col = fit.fit_data.get("date_col")

        # Infer date column from new_data (prioritize fit_date_col for consistency)
        inferred_date_col = _infer_date_column(
            new_data, spec_date_col=None, fit_date_col=fit_date_col
        )

        # Determine forecast horizon
        n_periods = len(new_data)

        # Get exogenous variables if used during training
        if exog_vars:
            # Validate exog columns exist in new_data
            missing = [v for v in exog_vars if v not in new_data.columns]
            if missing:
                raise ValueError(
                    f"Exogenous variables {missing} not found in new_data. "
                    f"Required: {exog_vars}"
                )
            exog = new_data[exog_vars]
        else:
            exog = None

        # Extract date index for prediction DataFrame
        if inferred_date_col == "__index__":
            date_index = new_data.index
        else:
            date_index = new_data[inferred_date_col]

        # Detect in-sample vs out-of-sample prediction
        # Compare new_data dates against training end date
        train_dates = fit.fit_data.get("dates")
        is_in_sample = False
        if train_dates is not None and len(train_dates) > 0:
            try:
                train_end = pd.Timestamp(train_dates[-1])
                if inferred_date_col == "__index__":
                    pred_start = pd.Timestamp(new_data.index[0])
                elif inferred_date_col in new_data.columns:
                    pred_start = pd.Timestamp(new_data[inferred_date_col].iloc[0])
                else:
                    pred_start = None
                if pred_start is not None and pred_start <= train_end:
                    is_in_sample = True
            except (TypeError, ValueError):
                pass

        # Make predictions
        if type == "quantile":
            from scipy.stats import norm

            alphas = _normalize_alpha(alpha)
            if alphas is None:
                raise ValueError("alpha parameter is required for type='quantile'")

            if is_in_sample:
                # In-sample: use model.predict with start/end, then DATE-MATCH the
                # requested rows against training dates (not a leading prefix).
                # Do NOT pass exog= here — the fitted model already holds training exog
                full_fitted = model.predict(start=0, end=model.nobs - 1)
                full_fitted = (
                    full_fitted.values
                    if hasattr(full_fitted, "values")
                    else np.asarray(full_fitted)
                )
                full_fitted = mask_burn_in(full_fitted, int(fit.fit_data.get("burn_in", 0) or 0))
                in_sample_vals, oos_mask = self._split_in_out(date_index, train_dates, full_fitted)
                pred_mean = np.asarray(in_sample_vals, dtype=float)
                # For in-sample, use training residual std as SE approximation
                train_resid = fit.fit_data.get("residuals")
                if train_resid is not None:
                    pred_se = np.full(n_periods, np.nanstd(np.asarray(train_resid, dtype=float)))
                else:
                    pred_se = np.full(n_periods, np.nan)
                # Straddling window: forecast the OOS tail and stitch its mean and
                # forecast SE into the masked positions so the quantile math below
                # produces finite values instead of NaN.
                if oos_mask.any():
                    oos_exog = exog[oos_mask.tolist()] if exog is not None else None
                    oos_obj = model.get_forecast(steps=int(oos_mask.sum()), exog=oos_exog)
                    oos_mean = oos_obj.predicted_mean
                    oos_mean = (
                        oos_mean.values if hasattr(oos_mean, "values") else np.asarray(oos_mean)
                    )
                    if hasattr(oos_obj, "var_pred_mean") and oos_obj.var_pred_mean is not None:
                        vpm = oos_obj.var_pred_mean
                        oos_se = np.sqrt(vpm.values if hasattr(vpm, "values") else vpm)
                    else:
                        oos_ci = oos_obj.conf_int(alpha=0.05)
                        oos_se = (oos_ci.iloc[:, 1].values - oos_ci.iloc[:, 0].values) / (2 * 1.96)
                    pred_se = np.asarray(pred_se, dtype=float).ravel()
                    pred_mean[oos_mask] = oos_mean
                    pred_se[oos_mask] = oos_se
            else:
                # Out-of-sample: use get_forecast
                forecast_obj = model.get_forecast(steps=n_periods, exog=exog)
                pred_mean = forecast_obj.predicted_mean.values
                if (
                    hasattr(forecast_obj, "var_pred_mean")
                    and forecast_obj.var_pred_mean is not None
                ):
                    vpm = forecast_obj.var_pred_mean
                    pred_se = np.sqrt(vpm.values if hasattr(vpm, "values") else vpm)
                else:
                    ci = forecast_obj.conf_int(alpha=0.05)
                    pred_se = (ci.iloc[:, 1].values - ci.iloc[:, 0].values) / (2 * 1.96)

            result = pd.DataFrame({".pred": pred_mean})

            for a in alphas:
                col_name = _alpha_to_col_name(a)
                z_score = norm.ppf(a)
                result[col_name] = pred_mean + z_score * pred_se

            # Single alpha: also add .pred_lower/.pred_upper
            if len(alphas) == 1:
                a = alphas[0]
                z_score = norm.ppf(a)
                q_vals = pred_mean + z_score * pred_se
                if a < 0.5:
                    result[".pred_lower"] = q_vals
                    result[".pred_upper"] = pred_mean + norm.ppf(1 - a) * pred_se
                elif a > 0.5:
                    result[".pred_lower"] = pred_mean + norm.ppf(1 - a) * pred_se
                    result[".pred_upper"] = q_vals

            if date_index is not None:
                result.index = date_index
            return result

        elif type == "numeric":
            if is_in_sample:
                # In-sample: use model.predict for fitted values, then DATE-MATCH the
                # requested rows against training dates (not a leading prefix).
                # Do NOT pass exog= here — the fitted model already holds training exog
                pred = model.predict(start=0, end=model.nobs - 1)
                pred = pred.values if hasattr(pred, "values") else np.asarray(pred)
                pred = mask_burn_in(pred, int(fit.fit_data.get("burn_in", 0) or 0))
                forecast_values, oos_mask = self._split_in_out(date_index, train_dates, pred)
                # Straddling window: some requested dates fall after train_end. The
                # in-sample slots are date-matched fitted values; the OOS tail would
                # be left as NaN, so forecast it forward and stitch it in.
                if oos_mask.any():
                    oos_exog = exog[oos_mask.tolist()] if exog is not None else None
                    oos_forecast = model.get_forecast(
                        steps=int(oos_mask.sum()), exog=oos_exog
                    ).predicted_mean
                    oos_forecast = (
                        oos_forecast.values
                        if hasattr(oos_forecast, "values")
                        else np.asarray(oos_forecast)
                    )
                    forecast_values = np.asarray(forecast_values, dtype=float)
                    forecast_values[oos_mask] = oos_forecast
            else:
                # Out-of-sample: forecast forward
                forecast_values = model.forecast(steps=n_periods, exog=exog).values
            result = pd.DataFrame({".pred": forecast_values})
            if date_index is not None:
                result.index = date_index
            return result
        else:  # conf_int
            if is_in_sample:
                # In-sample: use model.predict for fitted values, then DATE-MATCH the
                # requested rows against training dates (not a leading prefix).
                # Do NOT pass exog= here — the fitted model already holds training exog
                pred = model.predict(start=0, end=model.nobs - 1)
                pred = pred.values if hasattr(pred, "values") else np.asarray(pred)
                pred = mask_burn_in(pred, int(fit.fit_data.get("burn_in", 0) or 0))
                pred_values, oos_mask = self._split_in_out(date_index, train_dates, pred)
                # Approximate intervals from training residuals
                train_resid = fit.fit_data.get("residuals")
                if train_resid is not None:
                    se = np.nanstd(np.asarray(train_resid, dtype=float))
                    lower = pred_values - 1.96 * se
                    upper = pred_values + 1.96 * se
                else:
                    se = None
                    lower = np.full(len(pred_values), np.nan)
                    upper = np.full(len(pred_values), np.nan)
                # Straddling window: forecast the OOS tail and stitch in mean +
                # model-derived prediction intervals at the masked positions.
                if oos_mask.any():
                    oos_exog = exog[oos_mask.tolist()] if exog is not None else None
                    oos_obj = model.get_forecast(steps=int(oos_mask.sum()), exog=oos_exog)
                    oos_mean = oos_obj.predicted_mean
                    oos_mean = (
                        oos_mean.values if hasattr(oos_mean, "values") else np.asarray(oos_mean)
                    )
                    oos_ci = oos_obj.conf_int(alpha=0.05)
                    oos_lower = oos_ci.iloc[:, 0].values
                    oos_upper = oos_ci.iloc[:, 1].values
                    pred_values = np.asarray(pred_values, dtype=float)
                    lower = np.asarray(lower, dtype=float)
                    upper = np.asarray(upper, dtype=float)
                    pred_values[oos_mask] = oos_mean
                    lower[oos_mask] = oos_lower
                    upper[oos_mask] = oos_upper
                result = pd.DataFrame(
                    {
                        ".pred": pred_values,
                        ".pred_lower": lower,
                        ".pred_upper": upper,
                    }
                )
            else:
                # Out-of-sample: get forecast with prediction intervals
                forecast_obj = model.get_forecast(steps=n_periods, exog=exog)
                pred_mean = forecast_obj.predicted_mean
                pred_int = forecast_obj.conf_int(alpha=0.05)  # 95% intervals

                result = pd.DataFrame(
                    {
                        ".pred": pred_mean.values,
                        ".pred_lower": pred_int.iloc[:, 0].values,
                        ".pred_upper": pred_int.iloc[:, 1].values,
                    }
                )
            if date_index is not None:
                result.index = date_index
            return result

    # _calculate_metrics and _calculate_residual_diagnostics are inherited
    # from TimeSeriesEngine base class (delegates to metrics_utils)

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals, dates
            - Coefficients: ARIMA parameters with statistical inference
            - Stats: Comprehensive metrics by split + residual diagnostics + model info
        """

        model = fit.fit_data["model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        # Initialize test data variables (set in test_predictions block below)
        test_data = None
        test_preds = None
        outcome_col = None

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

            # Extract test dates using date_col from fit_data
            date_col = fit.fit_data.get("date_col")
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                # Fallback to sequence if no date column found
                test_dates = np.arange(len(test_actuals))

            # Create forecast: actuals where they exist, fitted where they don't
            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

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

        # Ensure date column has proper datetime dtype
        if "date" in outputs.columns and len(outputs) > 0:
            outputs["date"] = pd.to_datetime(outputs["date"])

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        if hasattr(model, "params") and model.params is not None:
            param_names = (
                model.param_names if hasattr(model, "param_names") else list(model.params.index)
            )

            # Get standard errors, t-stats, p-values
            std_errors = model.bse.values if hasattr(model, "bse") else [np.nan] * len(param_names)
            t_stats = (
                model.tvalues.values if hasattr(model, "tvalues") else [np.nan] * len(param_names)
            )
            p_values = (
                model.pvalues.values if hasattr(model, "pvalues") else [np.nan] * len(param_names)
            )

            # Calculate confidence intervals
            if hasattr(model, "conf_int"):
                conf_int = model.conf_int()
                ci_lower = conf_int.iloc[:, 0].values
                ci_upper = conf_int.iloc[:, 1].values
            else:
                ci_lower = [np.nan] * len(param_names)
                ci_upper = [np.nan] * len(param_names)

            coefficients = pd.DataFrame(
                {
                    "variable": param_names,
                    "coefficient": model.params.values,
                    "std_error": std_errors,
                    "t_stat": t_stats,
                    "p_value": p_values,
                    "ci_0.025": ci_lower,
                    "ci_0.975": ci_upper,
                    "vif": [np.nan] * len(param_names),  # VIF not applicable for ARIMA
                }
            )
        else:
            coefficients = pd.DataFrame(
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
            train_metrics = self._calculate_metrics(*finite_pairs(y_train, fitted))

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
            test_actuals = test_data[outcome_col].values  # type: ignore[index]
            test_forecast = test_preds[".pred"].values  # type: ignore[index]

            test_metrics = self._calculate_metrics(test_actuals, test_forecast)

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
            resid_diag = self._calculate_residual_diagnostics(finite_values(residuals))
            for metric_name, value in resid_diag.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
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
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "order", "value": str(order), "split": ""},
                {"metric": "seasonal_order", "value": str(seasonal_order), "split": ""},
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
                {
                    "metric": "log_likelihood",
                    "value": model.llf if hasattr(model, "llf") else np.nan,
                    "split": "",
                },
                {
                    "metric": "sigma2",
                    "value": (
                        float(model.params["sigma2"])
                        if hasattr(model, "params") and "sigma2" in model.params
                        else (float(model.scale) if hasattr(model, "scale") else np.nan)
                    ),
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
            warnings.warn(f"[statsmodels_arima] Model summary extraction failed: {e}", stacklevel=2)

        return outputs, coefficients, stats
