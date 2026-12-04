"""
Skforecast engine for recursive forecasting

Implements recursive multi-step forecasting using skforecast's ForecasterAutoreg.
"""

import inspect
from typing import Optional, Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils import _expand_dot_notation, _infer_date_column, _parse_ts_formula


def _forecaster_init_kwargs(init, regressor, lags, differentiation):
    """Bind the sklearn model to whichever kwarg this skforecast version uses.

    skforecast 0.18.x (the last release that still installs on Python 3.9)
    takes ``regressor=``. Later releases renamed it to ``estimator=``. The
    pin is ``skforecast>=0.18.0`` with no upper bound, so both APIs are live
    on CI.
    """
    params = inspect.signature(init).parameters
    kwargs = {"lags": lags, "differentiation": differentiation}
    if "estimator" in params:
        kwargs["estimator"] = regressor
    elif "regressor" in params:
        kwargs["regressor"] = regressor
    else:
        raise TypeError("ForecasterRecursive.__init__ accepts neither estimator= nor regressor=")
    return kwargs


def _fitted_feature_names(forecaster, lags):
    """Names of the columns the base estimator was fitted on, in order.

    ``feature_names_in_`` (single-series forecasters) or
    ``X_train_features_names_out_`` (multi-series: lags, the series-level
    column ``_level_skforecast`` and any exogenous regressors). Falls back to
    the lag names when the forecaster records neither.
    """
    for attr in ("feature_names_in_", "X_train_features_names_out_"):
        names = getattr(forecaster, attr, None)
        if names is not None and len(names) > 0:
            return list(names)
    return [f"lag_{i}" for i in (lags if isinstance(lags, list) else range(1, lags + 1))]


def _interval_arg(predict_interval, lower_pct=5, upper_pct=95):
    """Return a 90% interval in the units this ``predict_interval`` expects.

    Older skforecast takes percentiles ``[5, 95]``. Current copies validate
    ``Lower interval bound (...) must be >= 0 and < 1`` and want quantiles
    ``[0.05, 0.95]``.
    """
    source = ""
    try:
        source = inspect.getsource(predict_interval)
    except (OSError, TypeError):
        source = inspect.getdoc(predict_interval) or ""
    default = None
    try:
        param = inspect.signature(predict_interval).parameters.get("interval")
        if param is not None and param.default is not inspect.Parameter.empty:
            default = param.default
    except (TypeError, ValueError):
        default = None
    unit_interval = ">= 0 and < 1" in source or "between 0 and 1 inclusive" in source
    if (
        not unit_interval
        and isinstance(default, (list, tuple))
        and default
        and isinstance(default[0], (int, float))
    ):
        unit_interval = 0 <= float(default[0]) < 1
    if unit_interval:
        return [lower_pct / 100.0, upper_pct / 100.0]
    return [lower_pct, upper_pct]


def _base_estimator(forecaster):
    """The fitted sklearn model, under whichever attribute this version uses."""
    estimator = getattr(forecaster, "estimator", None)
    if estimator is not None:
        return estimator
    return getattr(forecaster, "regressor", None)


def _interval_prediction_columns(predictions):
    """Point / lower / upper series from a skforecast interval frame."""
    pred_name = "pred" if "pred" in predictions.columns else predictions.columns[0]
    lower_name = next(
        (name for name in ("lower_bound", "lower") if name in predictions.columns),
        None,
    )
    upper_name = next(
        (name for name in ("upper_bound", "upper") if name in predictions.columns),
        None,
    )
    if lower_name is None or upper_name is None:
        raise ValueError(
            "predict_interval result is missing bound columns: " f"{list(predictions.columns)}"
        )
    return predictions[pred_name], predictions[lower_name], predictions[upper_name]


@register_engine("recursive_reg", "skforecast")
class SkforecastRecursiveEngine(TimeSeriesEngine):
    # Note: Inherits TimeSeriesEngine for shared TS utilities. Wraps
    # skforecast's ForecasterRecursive which manages its own lag
    # generation, residuals, and prediction intervals internally.
    """
    Skforecast recursive forecasting engine.

    Uses ForecasterAutoreg from skforecast to enable any sklearn-compatible
    model for multi-step time series forecasting via the recursive strategy.
    """

    param_map = {}  # No parameter translation needed

    def translate_params(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        """No translation needed for recursive_reg parameters"""
        return args  # type: ignore[return-value]

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Fit recursive forecasting model using raw data.

        Uses raw data path because time series requires special handling
        and we need direct access to the time-indexed data.

        Args:
            spec: Model specification with base_model, lags, differentiation
            data: DataFrame with datetime index and target column
            formula: Formula like "y ~ date" or "y ~ ."
            date_col: Name of date column, or '__index__' for DatetimeIndex

        Returns:
            Tuple of (fit_data_dict, blueprint_dict)
        """
        from skforecast.recursive import ForecasterRecursive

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

        if outcome_name not in data.columns:
            raise ValueError(
                f"Outcome '{outcome_name}' not found in data. "
                f"Available columns: {list(data.columns)}"
            )

        # Extract parameters (cast lags to int for defense-in-depth).
        # `lags` is normally filled by the central frequency-adaptive resolver
        # (py_parsnip.utils.default_params) when the user leaves it unset (None).
        # The ``.get`` with a last-resort fallback of 1 only fires if resolution was
        # bypassed (e.g. defensive error path) so the engine never KeyErrors.
        args = dict(spec.args)
        base_model_spec = args["base_model"]
        lags = args.get("lags")
        if lags is None:
            lags = 1
        if isinstance(lags, (list, tuple)):
            lags = [int(x) for x in lags]
        elif isinstance(lags, (int, float)):
            lags = int(lags)
        differentiation = args.get("differentiation")
        if differentiation is not None:
            differentiation = int(differentiation)

        # Get the base sklearn model by fitting it
        # We'll use a simple formula to get the sklearn estimator
        if hasattr(base_model_spec, "fit"):
            # Ensure mode is set for models that need it (like rand_forest)
            if base_model_spec.mode == "unknown":
                base_model_spec = base_model_spec.set_mode("regression")

            # Fit base model to get sklearn estimator
            # Use a dummy fit to extract the underlying sklearn model
            dummy_data = pd.DataFrame({"y": [1, 2, 3], "x": [1, 2, 3]})
            try:
                base_fit = base_model_spec.fit(dummy_data, "y ~ x")
                if "model" not in base_fit.fit_data:
                    raise ValueError(
                        f"Base model '{base_model_spec.model_type}' fit_data has no 'model' key. "
                        f"Available keys: {list(base_fit.fit_data.keys())}"
                    )
                regressor = base_fit.fit_data["model"]
            except (ValueError, KeyError) as e:
                raise ValueError(
                    f"Failed to extract sklearn model from base_model "
                    f"'{base_model_spec.model_type}': {e}"
                ) from e
        else:
            raise TypeError(
                f"base_model must be a ModelSpec with fit() method, " f"got {type(base_model_spec)}"
            )

        # Create forecaster. 0.18.x still wants regressor=; later releases
        # renamed the kwarg to estimator=. Probe the installed signature.
        forecaster = ForecasterRecursive(
            **_forecaster_init_kwargs(
                ForecasterRecursive.__init__, regressor, lags, differentiation
            )
        )

        # Handle __index__ case for DatetimeIndex
        if inferred_date_col == "__index__":
            # Data already has DatetimeIndex
            y = data[outcome_name]

            # Ensure y has a frequency if it's a DatetimeIndex
            if isinstance(y.index, pd.DatetimeIndex) and y.index.freq is None:
                freq = pd.infer_freq(y.index)
                if freq:
                    y.index = pd.DatetimeIndex(y.index, freq=freq)
                else:
                    # If freq cannot be inferred, use the most common diff
                    diffs = y.index[1:] - y.index[:-1]
                    most_common_diff = diffs.value_counts().idxmax()
                    y = y.asfreq(most_common_diff)

            # Get exogenous variables if present
            if exog_vars:
                exog = data[exog_vars]
                # Set frequency for exog
                if isinstance(exog.index, pd.DatetimeIndex) and exog.index.freq is None:
                    exog.index = y.index  # Use same index as y
            else:
                exog = None
        else:
            # Set date column as index
            data_indexed = data.set_index(inferred_date_col)
            y = data_indexed[outcome_name]

            # Ensure y has a frequency
            if isinstance(y.index, pd.DatetimeIndex) and y.index.freq is None:
                freq = pd.infer_freq(y.index)
                if freq:
                    y.index = pd.DatetimeIndex(y.index, freq=freq)
                else:
                    diffs = y.index[1:] - y.index[:-1]
                    most_common_diff = diffs.value_counts().idxmax()
                    y = y.asfreq(most_common_diff)

            # Get exogenous variables if present
            if exog_vars:
                exog = data_indexed[exog_vars]
                # Set frequency for exog
                if isinstance(exog.index, pd.DatetimeIndex) and exog.index.freq is None:
                    exog.index = y.index  # Use same index as y
            else:
                exog = None

        # Fit with store_in_sample_residuals=True for prediction intervals
        forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)

        # Get in-sample residuals (skforecast stores these internally).
        # Review 2026-04-17 H-T4: skforecast >=0.12 renamed the attribute to
        # ``in_sample_residuals_`` and changed its type from ``{step: array}``
        # to a bare numpy array. Probe both names and both shapes so that
        # recent skforecast versions produce real fitted values instead of
        # silently all-NaN training metrics.
        resid_store = (
            getattr(forecaster, "in_sample_residuals_", None)
            if getattr(forecaster, "in_sample_residuals_", None) is not None
            else getattr(forecaster, "in_sample_residuals", None)
        )
        residuals = None
        if resid_store is not None:
            if isinstance(resid_store, dict):
                residuals = resid_store.get(1, None)
            else:
                # newer API: plain numpy array or Series
                residuals = np.asarray(resid_store)

        if residuals is not None and len(residuals) > 0:
            # Fitted = Actual - Residual (for the observations we have residuals for)
            # Note: first few observations won't have residuals (due to lags)
            y_train_pred = np.full(len(y), np.nan)
            n_residuals = len(residuals)
            y_train_pred[-n_residuals:] = y.values[-n_residuals:] - np.asarray(residuals)
        else:
            # Fallback: use NaN for training predictions
            y_train_pred = np.full(len(y), np.nan)

        # Prepare fit_data
        fit_data = {
            "forecaster": forecaster,
            "base_model_spec": base_model_spec,
            "outcome_name": outcome_name,
            "y_train": y.values,
            "y_train_pred": (
                y_train_pred.values if isinstance(y_train_pred, pd.Series) else y_train_pred
            ),
            "lags": lags,
            "differentiation": differentiation,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "train_index": y.index,
        }

        # Create simple blueprint
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: Any) -> Dict[str, Any]:
        """Not implemented - use fit_raw() for time series"""
        raise NotImplementedError("recursive_reg uses raw data path. Use fit_raw() instead.")

    def _resolve_result_index(
        self, new_data: pd.DataFrame, date_col: str, steps: int, train_index: Any
    ) -> Any:
        """
        Build the forecast-result index, honoring forecast dates carried in a
        'date' *column* of new_data (date_col != '__index__') and falling back
        to new_data's own index only when dates truly live there
        (date_col == '__index__') or new_data doesn't carry the date column at
        all. Mirrors the date_col handling every sibling raw-path TS engine
        (arima_reg, exp_smoothing, seasonal_reg, theta_reg, ...) applies in
        predict_raw() -- without it, callers who build `new_data` with dates
        in a column and a default RangeIndex (e.g. WorkflowFit.forecast()'s
        own `future_df = pd.DataFrame({'date': future_dates})`) silently get
        back predictions indexed 0..steps-1 instead of by forecast date.
        """
        if new_data is not None and len(new_data) > 0:
            if date_col != "__index__" and date_col in new_data.columns:
                return pd.DatetimeIndex(new_data[date_col])[:steps]
            return new_data.index[:steps]

        # No new_data: generate future index from training data
        if isinstance(train_index, pd.DatetimeIndex):
            freq = pd.infer_freq(train_index)
            return pd.date_range(start=train_index[-1], periods=steps + 1, freq=freq)[1:]
        return range(len(train_index), len(train_index) + steps)

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: str = "numeric",
        alpha=None,
    ) -> pd.DataFrame:
        """
        Make predictions on new data.

        Args:
            fit: Fitted model
            new_data: DataFrame with exogenous variables (if any)
            type: Prediction type ("numeric" for point forecasts)

        Returns:
            DataFrame with predictions indexed by forecast dates
        """
        forecaster = fit.fit_data["forecaster"]
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]

        # Determine forecast horizon
        steps = len(new_data) if new_data is not None and len(new_data) > 0 else 1

        # Get exogenous variables if provided
        exog = None
        if exog_vars and new_data is not None and len(new_data) > 0:
            missing_cols = set(exog_vars) - set(new_data.columns)
            if missing_cols:
                raise ValueError(f"Missing exogenous columns in new_data: {missing_cols}")
            # Handle __index__ case
            if date_col == "__index__":
                exog = new_data[exog_vars]
            else:
                exog = (
                    new_data.set_index(date_col)[exog_vars]
                    if date_col in new_data.columns
                    else new_data[exog_vars]
                )

        # Make predictions
        if type == "numeric":
            predictions = forecaster.predict(steps=steps, exog=exog)

            # Create result DataFrame with date index if available
            result_index = self._resolve_result_index(
                new_data, date_col, steps, fit.fit_data["train_index"]
            )

            return pd.DataFrame(
                {
                    ".pred": (
                        predictions.values if isinstance(predictions, pd.Series) else predictions
                    )
                },
                index=result_index,
            )

        elif type == "pred_int":
            # Get prediction intervals. Older skforecast wants percentiles
            # [5, 95]; current copies want unit quantiles [0.05, 0.95].
            predictions = forecaster.predict_interval(
                steps=steps,
                exog=exog,
                interval=_interval_arg(forecaster.predict_interval),
            )
            pred, lower, upper = _interval_prediction_columns(predictions)

            result_index = self._resolve_result_index(
                new_data, date_col, steps, fit.fit_data["train_index"]
            )

            return pd.DataFrame(
                {
                    ".pred": pred.values,
                    ".pred_lower": lower.values,
                    ".pred_upper": upper.values,
                },
                index=result_index,
            )

        else:
            raise ValueError(f"Prediction type '{type}' not supported")

    def predict(self, fit: ModelFit, molded: Any, type: str) -> pd.DataFrame:
        """Not implemented - use predict_raw() for time series"""
        raise NotImplementedError("recursive_reg uses raw data path. Use predict_raw() instead.")

    def extract_outputs(self, fit: ModelFit) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract three-DataFrame output structure.

        Returns:
            Tuple of (outputs, coefficients, stats) DataFrames
        """
        forecaster = fit.fit_data["forecaster"]
        outcome_name = fit.fit_data["outcome_name"]
        y_train = fit.fit_data["y_train"]
        y_train_pred = fit.fit_data["y_train_pred"]
        train_index = fit.fit_data["train_index"]
        lags = fit.fit_data["lags"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        # Training data (in-sample predictions)
        residuals_train = y_train - y_train_pred
        train_df = pd.DataFrame(
            {
                "date": (
                    train_index
                    if isinstance(train_index, pd.DatetimeIndex)
                    else range(len(y_train))
                ),
                "actuals": y_train,
                "fitted": y_train_pred,
                "forecast": pd.Series(y_train).combine_first(pd.Series(y_train_pred)).values,
                "residuals": residuals_train,
                "split": "train",
                "model": fit.model_name or fit.spec.model_type,
                "model_group_name": fit.model_group_name or "",
                "group": "global",
            }
        )
        outputs_list.append(train_df)

        # Test data (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            test_preds = fit.evaluation_data["test_predictions"]
            test_data = fit.evaluation_data.get("test_data")

            if test_data is not None:
                test_actuals = test_data[outcome_name].values
                test_forecast = test_preds[".pred"].values
                residuals_test = test_actuals - test_forecast

                test_df = pd.DataFrame(
                    {
                        "date": test_preds.index,
                        "actuals": test_actuals,
                        "fitted": test_forecast,
                        "forecast": pd.Series(test_actuals)
                        .combine_first(pd.Series(test_forecast))
                        .values,
                        "residuals": residuals_test,
                        "split": "test",
                        "model": fit.model_name or fit.spec.model_type,
                        "model_group_name": fit.model_group_name or "",
                        "group": "global",
                    }
                )
                outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True)

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        # For recursive models, report feature importances from base model
        base_regressor = _base_estimator(forecaster)
        coef_rows = []

        if hasattr(base_regressor, "feature_importances_"):
            # Tree-based models
            importances = base_regressor.feature_importances_
            # Use forecaster's feature names if available (includes exog columns)
            feature_names = _fitted_feature_names(forecaster, lags)

            # Guard against length mismatch
            n_features = min(len(feature_names), len(importances))
            for name, importance in zip(feature_names[:n_features], importances[:n_features]):
                coef_rows.append(
                    {
                        "variable": name,
                        "coefficient": importance,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                        "model": fit.model_name or fit.spec.model_type,
                        "model_group_name": fit.model_group_name or "",
                        "group": "global",
                    }
                )
        elif hasattr(base_regressor, "coef_"):
            # Linear models
            coefficients = base_regressor.coef_
            # Use forecaster's feature names if available (includes exog columns)
            feature_names = _fitted_feature_names(forecaster, lags)

            # Guard against length mismatch
            n_features = min(len(feature_names), len(coefficients))
            for name, coef in zip(feature_names[:n_features], coefficients[:n_features]):
                coef_rows.append(
                    {
                        "variable": name,
                        "coefficient": coef,
                        "std_error": np.nan,  # Not available for sklearn linear models
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                        "model": fit.model_name or fit.spec.model_type,
                        "model_group_name": fit.model_group_name or "",
                        "group": "global",
                    }
                )

            # Add intercept if present
            if hasattr(base_regressor, "intercept_"):
                coef_rows.append(
                    {
                        "variable": "Intercept",
                        "coefficient": base_regressor.intercept_,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                        "model": fit.model_name or fit.spec.model_type,
                        "model_group_name": fit.model_group_name or "",
                        "group": "global",
                    }
                )

        coefficients = pd.DataFrame(coef_rows) if coef_rows else pd.DataFrame()

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []

        # Training metrics using centralized utility (NaN-safe)
        from py_parsnip.utils.metrics_utils import calculate_engine_metrics

        residuals_arr = np.asarray(residuals_train, dtype=float)
        y_train_arr = np.asarray(y_train, dtype=float)

        # Filter out NaN entries (from lagged features warm-up period)
        train_valid_mask = ~np.isnan(residuals_arr) & ~np.isnan(y_train_arr)
        if train_valid_mask.any():
            train_metrics = calculate_engine_metrics(
                y_train_arr[train_valid_mask],
                y_train_arr[train_valid_mask] - residuals_arr[train_valid_mask],
            )
        else:
            train_metrics = {"rmse": np.nan, "mae": np.nan, "mape": np.nan, "r_squared": np.nan}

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
            test_data = fit.evaluation_data.get("test_data")
            if test_data is not None:
                test_actuals = test_data[outcome_name].values
                test_preds = fit.evaluation_data["test_predictions"]
                test_forecast = test_preds[".pred"].values

                test_metrics = calculate_engine_metrics(
                    np.asarray(test_actuals, dtype=float),
                    np.asarray(test_forecast, dtype=float),
                )

                for metric_name, value in test_metrics.items():
                    stats_rows.append(
                        {
                            "metric": metric_name,
                            "value": value,
                            "split": "test",
                        }
                    )

        # Model metadata
        # Handle both dict and Blueprint object for blueprint
        formula = (
            fit.blueprint.get("formula")
            if isinstance(fit.blueprint, dict)
            else fit.blueprint.formula
        )

        stats_rows.extend(
            [
                {"metric": "formula", "value": formula, "split": ""},
                {"metric": "n_obs_train", "value": len(y_train), "split": "train"},
                {"metric": "lags", "value": str(lags), "split": ""},
                {
                    "metric": "differentiation",
                    "value": str(fit.fit_data.get("differentiation", "None")),
                    "split": "",
                },
                {
                    "metric": "base_model",
                    "value": fit.fit_data["base_model_spec"].model_type,
                    "split": "",
                },
            ]
        )

        # Add training date range
        dates = fit.fit_data.get("dates")
        if dates is not None and len(dates) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(dates[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(dates[-1]), "split": "train"},
                ]
            )

        stats = pd.DataFrame(stats_rows)
        stats["model"] = fit.model_name or fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name or ""
        stats["group"] = "global"

        return outputs, coefficients, stats
