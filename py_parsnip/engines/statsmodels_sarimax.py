"""
Statsmodels SARIMAX engine for sarimax_reg().

Implements SARIMAX (Seasonal ARIMA with eXogenous variables) using
statsmodels.tsa.statespace.sarimax.SARIMAX.
"""

import warnings
import pandas as pd
import numpy as np
from typing import Optional, Any, Dict, Mapping, Tuple
from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelSpec
from py_parsnip.utils import _infer_date_column


@register_engine("sarimax_reg", "statsmodels")
class StatsmodelsSarimaxEngine(TimeSeriesEngine):
    """
    SARIMAX engine using statsmodels implementation.

    This engine uses the raw data path (fit_raw/predict_raw) to properly
    handle datetime indices and exogenous variables.
    """

    param_map = {
        "non_seasonal_ar": "p",
        "non_seasonal_differences": "d",
        "non_seasonal_ma": "q",
        "seasonal_ar": "P",
        "seasonal_differences": "D",
        "seasonal_ma": "Q",
        "seasonal_period": "m",
        "with_intercept": "trend",
    }

    def translate_params(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        """
        Translate py-tidymodels parameters to statsmodels SARIMAX parameters.

        Parameters
        ----------
        params : dict
            Parameters dict (from spec.args or a ModelSpec — accepts both).

        Returns
        -------
        dict
            Translated parameters for statsmodels SARIMAX.
        """
        # Accept either a dict or a ModelSpec for backward compatibility
        if hasattr(params, "args"):
            args = params.args
        else:
            args = params

        result = {}

        # Build order tuple (p, d, q) — cast to int for defense-in-depth
        p = int(args.get("non_seasonal_ar", 0) or 0)
        d = int(args.get("non_seasonal_differences", 0) or 0)
        q = int(args.get("non_seasonal_ma", 0) or 0)
        result["order"] = (p, d, q)

        # Build seasonal_order tuple (P, D, Q, m) — cast to int for defense-in-depth
        P = int(args.get("seasonal_ar", 0) or 0)
        D = int(args.get("seasonal_differences", 0) or 0)
        Q = int(args.get("seasonal_ma", 0) or 0)
        m = int(args.get("seasonal_period", 0) or 0)
        result["seasonal_order"] = (P, D, Q, m)  # type: ignore[assignment]

        # Handle trend parameter
        with_intercept = args.get("with_intercept", True)
        if with_intercept:
            result["trend"] = "c"  # type: ignore[assignment]  # Constant/intercept
        else:
            result["trend"] = "n"  # type: ignore[assignment]  # No trend

        return result

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Fit SARIMAX model using raw data path.

        Parameters
        ----------
        spec : ModelSpec
            Model specification.
        data : pd.DataFrame
            Training data with datetime index or date column.
        formula : str
            Formula string (e.g., "y ~ date + x1 + x2").
        date_col : str, optional
            Inferred date column name from ModelSpec (can be '__index__' for DatetimeIndex).
        original_training_data : pd.DataFrame, optional
            Original training data before recipe preprocessing
            (used to recover date column if removed by recipe).

        Returns
        -------
        tuple
            (fit_data_dict, blueprint_dict) containing model and metadata.
        """
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        # Use provided date_col if given (already inferred by ModelSpec),
        # otherwise infer it here
        if date_col is None:
            try:
                inferred_date_col = _infer_date_column(data)
            except ValueError:
                # Date not found in data - try to recover from original_training_data
                if original_training_data is not None:
                    try:
                        inferred_date_col = _infer_date_column(original_training_data)
                        # Add date column to data from original_training_data
                        if (
                            inferred_date_col != "__index__"
                            and inferred_date_col not in data.columns
                        ):
                            if len(data) == len(original_training_data):
                                data = data.copy()
                                data[inferred_date_col] = original_training_data[
                                    inferred_date_col
                                ].values
                            else:
                                data = data.copy()
                                data[inferred_date_col] = (
                                    original_training_data[inferred_date_col]
                                    .iloc[-len(data) :]
                                    .values
                                )
                    except ValueError:
                        inferred_date_col = None
                else:
                    inferred_date_col = None
        else:
            # date_col was already inferred by ModelSpec, use it directly
            inferred_date_col = date_col

        # Parse formula
        parts = formula.split("~")
        if len(parts) != 2:
            raise ValueError(f"Invalid formula: {formula}")

        outcome_str = parts[0].strip()
        predictors_str = parts[1].strip()

        # Get outcome variable
        if outcome_str not in data.columns:
            raise ValueError(f"Outcome variable '{outcome_str}' not found in data")

        # Identify exogenous variables (exclude date column and intercept)
        predictor_cols = [p.strip() for p in predictors_str.split("+")]

        exog_cols = []

        for col in predictor_cols:
            if col == "." or col == "1":
                # Expand dot notation or intercept-only
                if col == ".":
                    exog_cols.extend(
                        [
                            c
                            for c in data.columns
                            if c != outcome_str
                            and c != "__index__"
                            and c != inferred_date_col
                            and not pd.api.types.is_datetime64_any_dtype(data[c])
                        ]
                    )
                # else: "1" means intercept only, no exogenous variables
            elif col in data.columns:
                # Skip datetime columns (they're date columns)
                if not pd.api.types.is_datetime64_any_dtype(data[col]) and col != inferred_date_col:
                    exog_cols.append(col)
            else:
                raise ValueError(f"Predictor '{col}' not found in data")

        # Remove duplicates from exog_cols
        exog_cols = list(dict.fromkeys(exog_cols))

        # Prepare time series data
        if (
            inferred_date_col
            and inferred_date_col != "__index__"
            and inferred_date_col in data.columns
        ):
            # Use date column as index
            ts_data = data.set_index(inferred_date_col).sort_index()
        elif inferred_date_col == "__index__" and isinstance(data.index, pd.DatetimeIndex):
            # Data already has DatetimeIndex
            ts_data = data.sort_index()
        else:
            # Assume data already has datetime index
            ts_data = data.sort_index()

        # Get outcome series
        y = ts_data[outcome_str]

        # Get exogenous variables if present
        exog = None
        if exog_cols:
            exog = ts_data[exog_cols]

        # Translate parameters
        sarimax_params = self.translate_params(spec)  # type: ignore[arg-type]

        # Fit SARIMAX model
        model = SARIMAX(endog=y, exog=exog, **sarimax_params)

        # Fit with error handling, suppressing convergence warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit_result = model.fit(disp=False)
            except Exception as e:
                # Try with different optimizer if default fails
                try:
                    fit_result = model.fit(method="bfgs", disp=False)
                except Exception as e2:
                    raise RuntimeError(
                        f"SARIMAX fitting failed: {str(e)}. Also tried BFGS: {str(e2)}"
                    )

        # Extract dates for outputs DataFrame
        if inferred_date_col == "__index__":
            dates = data.index.values
        elif inferred_date_col and inferred_date_col in data.columns:
            dates = data[inferred_date_col].values
        else:
            # No date column found - store None to avoid epoch-zero dates
            dates = None

        # Store fit data
        fit_data = {
            "model": fit_result,
            "outcome_name": outcome_str,
            "exog_cols": exog_cols,
            "date_col": inferred_date_col,
            "y_index": y.index,
            "dates": dates,
            "order": sarimax_params["order"],
            "seasonal_order": sarimax_params["seasonal_order"],
        }

        # Store blueprint (minimal for raw path)
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_str,
            "predictor_names": exog_cols,
            "date_col": inferred_date_col,
        }

        return fit_data, blueprint

    def predict_raw(
        self,
        fit: Any,
        new_data: pd.DataFrame,
        type: str = "numeric",
        alpha=None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted SARIMAX model.

        Parameters
        ----------
        fit : ModelFit
            Fitted model object.
        new_data : pd.DataFrame
            New data for prediction.
        type : str, default="numeric"
            Type of prediction: "numeric" or "conf_int".

        Returns
        -------
        pd.DataFrame
            Predictions with date index.
        """
        model = fit.fit_data["model"]
        exog_cols = fit.fit_data["exog_cols"]
        date_col = fit.fit_data["date_col"]
        y_index = fit.fit_data["y_index"]

        # Prepare new data
        if date_col and date_col != "__index__" and date_col in new_data.columns:
            pred_data = new_data.set_index(date_col).sort_index()
        elif date_col == "__index__" and isinstance(new_data.index, pd.DatetimeIndex):
            pred_data = new_data.sort_index()
        else:
            pred_data = new_data.sort_index()

        # Get exogenous variables for prediction
        exog_new = None
        if exog_cols:
            exog_new = pred_data[exog_cols]

        n_pred = len(pred_data)

        # Detect in-sample vs out-of-sample by comparing dates
        is_in_sample = False
        try:
            if isinstance(pred_data.index, pd.DatetimeIndex) and isinstance(
                y_index, pd.DatetimeIndex
            ):
                if pred_data.index[0] <= y_index[-1]:
                    is_in_sample = True
        except (TypeError, IndexError):
            pass

        # Make predictions
        if is_in_sample:
            # In-sample: use model.predict with start/end indices
            # Do NOT pass exog= here — the fitted model already holds training exog
            pred_values = model.predict(start=0, end=model.nobs - 1)
            pred_values = pred_values.iloc[:n_pred].values

            if type == "conf_int":
                # Approximate intervals from model residuals
                resid_se = np.std(model.resid.values)
                result = pd.DataFrame(
                    {
                        ".pred": pred_values,
                        ".pred_lower": pred_values - 1.96 * resid_se,
                        ".pred_upper": pred_values + 1.96 * resid_se,
                    },
                    index=pred_data.index,
                )
            else:
                result = pd.DataFrame(
                    {
                        ".pred": pred_values,
                    },
                    index=pred_data.index,
                )
        else:
            # Out-of-sample: forecast forward
            if type == "conf_int":
                forecast = model.get_forecast(steps=n_pred, exog=exog_new)
                pred_values = forecast.predicted_mean.values
                pred_ci = forecast.conf_int()

                result = pd.DataFrame(
                    {
                        ".pred": pred_values,
                        ".pred_lower": pred_ci.iloc[:, 0].values,
                        ".pred_upper": pred_ci.iloc[:, 1].values,
                    },
                    index=pred_data.index,
                )
            else:  # type == "numeric"
                # Review 2026-04-17 M-T1: use the lighter-weight ``forecast()``
                # call for point predictions. ``get_forecast()`` additionally
                # allocates the prediction-interval machinery which we then
                # throw away — wasteful and asymmetric with the in-sample
                # numeric branch which uses ``model.predict()``.
                forecast = model.forecast(steps=n_pred, exog=exog_new)
                pred_values = (
                    forecast.values if hasattr(forecast, "values") else np.asarray(forecast)
                )

                result = pd.DataFrame(
                    {
                        ".pred": pred_values,
                    },
                    index=pred_data.index,
                )

        return result

    def extract_outputs(self, fit: Any) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract standardized outputs from fitted SARIMAX model.

        Returns three DataFrames matching ARIMA engine schema:
        1. Observation-level outputs (date, actuals, fitted, forecast, residuals, split)
        2. Coefficients with statistical inference (variable, coefficient, std_error, t_stat, p_value, ci_0.025, ci_0.975)
        3. Model-level statistics in long format (metric, value, split, model)

        Parameters
        ----------
        fit : ModelFit
            Fitted model object.

        Returns
        -------
        tuple
            (outputs_df, coefficients_df, stats_df)
        """
        from py_parsnip.utils.metrics_utils import (
            calculate_engine_metrics,
            calculate_residual_diagnostics,
        )

        model = fit.fit_data["model"]
        outcome_name = fit.fit_data["outcome_name"]
        y_index = fit.fit_data["y_index"]
        dates = fit.fit_data.get("dates")
        order = fit.fit_data["order"]
        seasonal_order = fit.fit_data["seasonal_order"]

        # Get fitted values and residuals
        fitted_values = model.fittedvalues
        residuals = model.resid

        # Get actual values (from model's endog)
        # Handle potential 2D array from SARIMAX
        endog = model.model.endog
        if endog.ndim == 2:
            endog = endog.flatten()
        actuals = pd.Series(endog, index=y_index)

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        # Create forecast column (actuals where available, fitted elsewhere)
        forecast = pd.Series(actuals).combine_first(pd.Series(fitted_values)).values

        # Use stored dates if available, otherwise fall back to y_index
        # Guard against integer indices being misinterpreted as epoch timestamps
        if dates is not None:
            date_values = dates
        elif isinstance(y_index, pd.DatetimeIndex):
            date_values = y_index.values
        else:
            # y_index is likely RangeIndex or integer - use None to avoid epoch dates
            date_values = [None] * len(actuals)

        train_df = pd.DataFrame(
            {
                "date": date_values,
                "actuals": actuals.values,
                "fitted": fitted_values.values,
                "forecast": forecast,
                "residuals": residuals.values,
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

            # Extract test dates
            date_col = fit.fit_data.get("date_col")
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                # Use None instead of integer indices to avoid epoch-zero dates
                test_dates = [None] * len(test_actuals)

            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "date": test_dates,
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": forecast_test,
                    "residuals": test_residuals,
                    "split": "test",
                }
            )

            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs_df = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Ensure date column has proper datetime dtype (only if already datetime-like)
        if "date" in outputs_df.columns and len(outputs_df) > 0:
            if pd.api.types.is_datetime64_any_dtype(outputs_df["date"]):
                pass  # Already datetime
            elif outputs_df["date"].dtype == object:
                # String dates - try converting
                try:
                    outputs_df["date"] = pd.to_datetime(outputs_df["date"])
                except Exception:
                    pass
            # Do NOT convert integer/RangeIndex to datetime (would produce epoch dates)

        # ====================
        # 2. COEFFICIENTS DataFrame (matches ARIMA schema)
        # ====================
        param_names = model.model.param_names
        coef_values = model.params
        std_errors = model.bse
        t_stats = coef_values / std_errors
        p_values = model.pvalues
        conf_int = model.conf_int()

        coefficients_df = pd.DataFrame(
            {
                "variable": param_names,
                "coefficient": coef_values.values,
                "std_error": std_errors.values,
                "t_stat": t_stats.values,
                "p_value": p_values.values,
                "ci_0.025": conf_int.iloc[:, 0].values,
                "ci_0.975": conf_int.iloc[:, 1].values,
                "vif": [np.nan] * len(param_names),
            }
        )

        # Add model metadata
        coefficients_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        coefficients_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        coefficients_df["group"] = "global"

        # ====================
        # 3. STATS DataFrame (long format matching ARIMA schema)
        # ====================
        stats_rows = []

        # Training metrics
        actuals_clean = actuals.dropna()
        predictions_clean = fitted_values[actuals_clean.index]

        if len(actuals_clean) > 0 and len(predictions_clean) > 0:
            train_metrics = calculate_engine_metrics(actuals_clean.values, predictions_clean.values)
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
            test_actuals_arr = test_data[outcome_col].values
            test_forecast_arr = test_preds[".pred"].values

            test_metrics = calculate_engine_metrics(test_actuals_arr, test_forecast_arr)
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
            resid_diag = calculate_residual_diagnostics(residuals.values)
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
                    "value": model.scale if hasattr(model, "scale") else np.nan,
                    "split": "",
                },
                {"metric": "n_obs_train", "value": len(actuals), "split": "train"},
            ]
        )

        # Add dates if available
        if y_index is not None and len(y_index) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(y_index[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(y_index[-1]), "split": "train"},
                ]
            )

        stats_df = pd.DataFrame(stats_rows)

        # Add model metadata
        stats_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats_df["group"] = "global"

        # Store summary text for optional retrieval via fit.summary()
        try:
            summary_text = str(model.summary())
            fit.fit_data["summary_text"] = summary_text
        except Exception as e:
            warnings.warn(
                f"[statsmodels_sarimax] Model summary extraction failed: {e}", stacklevel=2
            )

        return outputs_df, coefficients_df, stats_df

    def fit(self, spec: ModelSpec, molded: Any) -> Dict[str, Any]:
        """Not implemented - SARIMAX uses raw data path."""
        raise NotImplementedError(
            "SARIMAX engine uses fit_raw() instead of fit(). "
            "This is due to datetime handling requirements."
        )

    def predict(self, fit: Any, molded: Any, type: str = "numeric") -> pd.DataFrame:
        """Not implemented - SARIMAX uses raw data path."""
        raise NotImplementedError(
            "SARIMAX engine uses predict_raw() instead of predict(). "
            "This is due to datetime handling requirements."
        )
