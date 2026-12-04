"""
Statsmodels engine for STL decomposition regression.

STLForecast decomposes the time series into trend, seasonal, and remainder
components using LOESS smoothing, then fits an ARIMA model to the
seasonally-adjusted series. Forecasts are produced by projecting the trend
model forward and re-adding the projected seasonal component.

Uses the raw path (fit_raw / predict_raw) because date handling requires
direct access to the DataFrame index.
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


@register_engine("stl_reg", "statsmodels")
class StatsmodelsSTLEngine(TimeSeriesEngine):
    """
    Statsmodels engine for STL decomposition models.

    Wraps statsmodels.tsa.forecasting.stl.STLForecast with an ARIMA(1,1,0)
    trend model. Parameters from ModelSpec control the LOESS smoother degrees
    for the trend, seasonal, and low-pass components.

    Parameter mapping: stl_reg -> STLForecast
    - seasonal_period -> period
    - trend_deg       -> trend_deg (STL kwarg)
    - seasonal_deg    -> seasonal_deg (STL kwarg)
    - low_pass_deg    -> low_pass_deg (STL kwarg)
    - robust          -> robust (STL kwarg)
    """

    param_map = {
        "seasonal_period": "period",
        "trend_deg": "trend_deg",
        "seasonal_deg": "seasonal_deg",
        "low_pass_deg": "low_pass_deg",
        "robust": "robust",
    }

    # ------------------------------------------------------------------ #
    # Raw-path fit                                                         #
    # ------------------------------------------------------------------ #

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit STLForecast model on raw training data.

        Args:
            spec: ModelSpec with STL configuration.
            data: Training DataFrame.
            formula: Formula string, e.g. ``"y ~ date"`` or ``"y ~ 1"``.
            date_col: Pre-inferred date column name (``'__index__'`` for a
                DatetimeIndex). If None, it is inferred here.
            original_training_data: Original data before recipe preprocessing
                (used to recover a date column removed by a recipe step).

        Returns:
            Tuple of ``(fit_data, blueprint)``.
        """
        from statsmodels.tsa.forecasting.stl import STLForecast
        from statsmodels.tsa.arima.model import ARIMA

        # ---- infer date column -------------------------------------------
        if date_col is None:
            try:
                inferred_date_col = _infer_date_column(data, spec_date_col=None, fit_date_col=None)
            except ValueError:
                if original_training_data is not None:
                    inferred_date_col = _infer_date_column(
                        original_training_data, spec_date_col=None, fit_date_col=None
                    )
                    if inferred_date_col != "__index__" and inferred_date_col not in data.columns:
                        data = data.copy()
                        src = original_training_data[inferred_date_col]
                        if len(data) == len(original_training_data):
                            data[inferred_date_col] = src.values
                        else:
                            data[inferred_date_col] = src.iloc[-len(data) :].values
                else:
                    raise
        else:
            inferred_date_col = date_col

        # ---- parse formula -----------------------------------------------
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data columns.")

        if exog_vars:
            warnings.warn(
                "stl_reg does not support exogenous variables in the STL step. "
                f"Ignoring: {exog_vars}",
                UserWarning,
                stacklevel=2,
            )

        # ---- build time-indexed Series -----------------------------------
        if inferred_date_col == "__index__":
            y = data[outcome_name].astype(float)
            dates = data.index.values
        else:
            y = data.set_index(inferred_date_col)[outcome_name].astype(float)
            dates = data[inferred_date_col].values

        # ---- model parameters --------------------------------------------
        args = spec.args
        seasonal_period = int(args.get("seasonal_period", 12))
        trend_deg = int(args.get("trend_deg", 1))
        seasonal_deg = int(args.get("seasonal_deg", 1))
        low_pass_deg = int(args.get("low_pass_deg", 1))
        robust = bool(args.get("robust", False))

        # STL requires at least 2 * period + 1 observations
        min_obs = 2 * seasonal_period + 1
        if len(y) < min_obs:
            raise ValueError(
                f"STL requires at least 2 * seasonal_period + 1 = {min_obs} "
                f"observations, but got {len(y)}."
            )

        # ---- fit STLForecast ---------------------------------------------
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stl_model = STLForecast(
                y,
                ARIMA,
                model_kwargs={"order": (1, 1, 0)},
                period=seasonal_period,
                trend_deg=trend_deg,
                seasonal_deg=seasonal_deg,
                low_pass_deg=low_pass_deg,
                robust=robust,
            )
            fitted_model = stl_model.fit()

        # ---- in-sample fitted values / residuals -------------------------
        # STLForecastResults has no .fittedvalues attribute.  We reconstruct
        # in-sample fits by adding the ARIMA fitted values (on the
        # seasonally-adjusted series) back to the estimated seasonal component.
        try:
            decomp = fitted_model.result  # DecomposeResult
            seasonal_component = decomp.seasonal.values  # (n,) float
            inner_fitted = fitted_model.model_result.fittedvalues.values  # ARIMA
            fitted_values = inner_fitted + seasonal_component
            # The first observation from a differenced ARIMA is 0 (not a real
            # fit); replace it with NaN so it doesn't distort metrics.
            fitted_values[0] = np.nan
        except Exception as e:
            warnings.warn(
                f"[stl_reg] Could not reconstruct in-sample fitted values: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            fitted_values = np.full(len(y), np.nan)

        y_array = y.values
        residuals = y_array - fitted_values

        # ---- blueprint & fit_data ----------------------------------------
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": [],
            "date_col": inferred_date_col,
            "seasonal_period": seasonal_period,
            "trend_deg": trend_deg,
            "seasonal_deg": seasonal_deg,
            "low_pass_deg": low_pass_deg,
            "robust": robust,
        }

        fit_data = {
            "model": fitted_model,
            "outcome_name": outcome_name,
            "exog_vars": [],
            "date_col": inferred_date_col,
            "seasonal_period": seasonal_period,
            "n_obs": len(y),
            "y_train": y_array,
            "fitted": fitted_values,
            "residuals": residuals,
            "dates": dates,
        }

        return fit_data, blueprint

    # ------------------------------------------------------------------ #
    # Raw-path predict                                                     #
    # ------------------------------------------------------------------ #

    def predict_raw(  # type: ignore[override]
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make out-of-sample forecasts using the fitted STL model.

        Args:
            fit: ModelFit containing the fitted STLForecastResults object.
            new_data: DataFrame whose row count determines the forecast horizon.
                A date column (or DatetimeIndex) is used for result indexing.
            type: ``"numeric"`` for point forecasts; ``"conf_int"`` for
                forecasts with 95% prediction intervals.

        Returns:
            DataFrame with column ``.pred`` (and optionally ``.pred_lower`` /
            ``.pred_upper``).
        """
        if type not in ("numeric", "conf_int"):
            raise ValueError(f"stl_reg supports type='numeric' or 'conf_int', got '{type}'")

        fitted_model = fit.fit_data["model"]
        fit_date_col = fit.fit_data.get("date_col")
        h = len(new_data)

        # Extract date index for aligning predictions
        inferred_date_col = _infer_date_column(
            new_data, spec_date_col=None, fit_date_col=fit_date_col
        )

        if inferred_date_col == "__index__":
            date_index = new_data.index
        elif inferred_date_col and inferred_date_col in new_data.columns:
            date_index = new_data[inferred_date_col]
        else:
            date_index = None

        if type == "numeric":
            forecast_values = fitted_model.forecast(h)
            # forecast() returns a numpy array or Series
            if isinstance(forecast_values, pd.Series):
                pred_array = forecast_values.values
            else:
                pred_array = np.asarray(forecast_values)

            result = pd.DataFrame({".pred": pred_array})
            if date_index is not None:
                result.index = date_index
            return result

        else:  # conf_int
            try:
                summary_frame = fitted_model.get_forecast(h).summary_frame(alpha=0.05)
                pred_mean = summary_frame["mean"].values
                pred_lower = summary_frame["mean_ci_lower"].values
                pred_upper = summary_frame["mean_ci_upper"].values
            except Exception:
                # Fallback: forecast only, no intervals
                forecast_values = fitted_model.forecast(h)
                if isinstance(forecast_values, pd.Series):
                    pred_mean = forecast_values.values
                else:
                    pred_mean = np.asarray(forecast_values)
                pred_lower = np.full(h, np.nan)
                pred_upper = np.full(h, np.nan)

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

    # ------------------------------------------------------------------ #
    # Standard path stubs (unused — raw path is active)                   #
    # ------------------------------------------------------------------ #

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for STL — use fit_raw() instead."""
        raise NotImplementedError("stl_reg uses fit_raw() instead of fit().")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for STL — use predict_raw() instead."""
        raise NotImplementedError("stl_reg uses predict_raw() instead of predict().")

    # ------------------------------------------------------------------ #
    # extract_outputs                                                      #
    # ------------------------------------------------------------------ #

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract the three-DataFrame output structure.

        Returns:
            Tuple of:
            - **outputs**: Observation-level DataFrame with columns
              ``date``, ``actuals``, ``fitted``, ``forecast``, ``residuals``,
              ``split``, ``model``, ``model_group_name``, ``group``.
            - **coefficients**: Minimal DataFrame (STL has no traditional
              coefficients); contains the ARIMA parameters of the trend model.
            - **stats**: Long-format metrics DataFrame with columns
              ``metric``, ``value``, ``split``, plus metadata columns.
        """
        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        dates = fit.fit_data.get("dates")
        seasonal_period = fit.fit_data.get("seasonal_period", 12)

        model_label = fit.model_name if fit.model_name else fit.spec.model_type
        model_group = fit.model_group_name if fit.model_group_name else ""

        # ==================== #
        # 1. OUTPUTS DataFrame #
        # ==================== #
        outputs_list = []

        if y_train is not None and fitted is not None:
            # Use fitted values directly as 'forecast' — combine_first returns
            # actuals when they have no NaN, which is always the case for training data.
            forecast_train = np.array(fitted)
            train_df = pd.DataFrame(
                {
                    "date": dates if dates is not None else np.arange(len(y_train)),
                    "actuals": y_train,
                    "fitted": fitted,
                    "forecast": forecast_train,
                    "residuals": (residuals if residuals is not None else y_train - fitted),
                    "split": "train",
                }
            )
            train_df["model"] = model_label
            train_df["model_group_name"] = model_group
            train_df["group"] = "global"
            outputs_list.append(train_df)

        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            date_col = fit.fit_data.get("date_col")
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                test_dates = np.arange(len(test_actuals))

            forecast_test = np.array(test_predictions)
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
            test_df["model"] = model_label
            test_df["model_group_name"] = model_group
            test_df["group"] = "global"
            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        if "date" in outputs.columns and len(outputs) > 0:
            outputs["date"] = pd.to_datetime(outputs["date"])

        # ========================== #
        # 2. COEFFICIENTS DataFrame  #
        # ========================== #
        # STL wraps an ARIMA model; expose its parameters when available.
        stl_result = fit.fit_data.get("model")
        coef_rows = []
        try:
            inner = stl_result.model_result  # type: ignore[union-attr]  # underlying ARIMA result
            if hasattr(inner, "params") and inner.params is not None:
                param_names = (
                    inner.param_names if hasattr(inner, "param_names") else list(inner.params.index)
                )
                std_errors = (
                    inner.bse.values if hasattr(inner, "bse") else [np.nan] * len(param_names)
                )
                p_values = (
                    inner.pvalues.values
                    if hasattr(inner, "pvalues")
                    else [np.nan] * len(param_names)
                )
                ci = inner.conf_int() if hasattr(inner, "conf_int") else None

                for i, pname in enumerate(param_names):
                    # Review 2026-04-17 M-T5: include ``t_stat`` and ``vif``
                    # columns to match the three-DataFrame coefficients
                    # contract so downstream consumers don't KeyError.
                    coef_rows.append(
                        {
                            "variable": pname,
                            "coefficient": inner.params.iloc[i],
                            "std_error": std_errors[i],
                            "t_stat": np.nan,
                            "p_value": p_values[i],
                            "ci_0.025": ci.iloc[i, 0] if ci is not None else np.nan,
                            "ci_0.975": ci.iloc[i, 1] if ci is not None else np.nan,
                            "vif": np.nan,
                        }
                    )
        except (AttributeError, IndexError, KeyError) as e:
            warnings.warn(
                f"[stl_reg] Could not extract ARIMA coefficients: {e}",
                RuntimeWarning,
                stacklevel=2,
            )

        if not coef_rows:
            # Always provide at least a descriptive row
            coef_rows.append(
                {
                    "variable": "seasonal_period",
                    "coefficient": seasonal_period,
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

        if y_train is not None and fitted is not None:
            valid = ~(np.isnan(y_train) | np.isnan(fitted))
            if valid.any():
                train_metrics = self._calculate_metrics(y_train[valid], fitted[valid])
                for metric_name, value in train_metrics.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        if "test_predictions" in fit.evaluation_data:
            test_metrics = self._calculate_metrics(test_actuals, test_predictions)
            for metric_name, value in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        if residuals is not None:
            valid_resid = residuals[~np.isnan(residuals)]
            if len(valid_resid) > 0:
                resid_diag = self._calculate_residual_diagnostics(valid_resid)
                for metric_name, value in resid_diag.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        blueprint = fit.blueprint
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": (blueprint.get("formula", "") if isinstance(blueprint, dict) else ""),
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "seasonal_period", "value": seasonal_period, "split": ""},
                {
                    "metric": "n_obs_train",
                    "value": fit.fit_data.get("n_obs", 0),
                    "split": "train",
                },
            ]
        )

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
        stats["model"] = model_label
        stats["model_group_name"] = model_group
        stats["group"] = "global"

        return outputs, coefficients, stats
