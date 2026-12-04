"""
NeuralProphet engine for time series forecasting with AR-Net.

Implements the Engine interface for NeuralProphet, supporting:
- Autoregressive neural networks (AR-Net)
- Deep learning architectures
- GPU acceleration
- Quantile prediction intervals
- Component decomposition
"""

import pandas as pd
import numpy as np
import warnings
from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.utils.neuralprophet_utils import (
    parse_neural_prophet_formula,
    prepare_neuralprophet_data,
    extract_neural_prophet_components,
    calculate_component_r2,
    validate_data_for_ar,
)

try:
    # Suppress neuralprophet's noisy "Importing plotly failed" logger messages
    # that fire at import time when plotly is not available
    import logging as _logging

    _logging.getLogger("NP.plotly").setLevel(_logging.CRITICAL)
    from neuralprophet import NeuralProphet

    NEURALPROPHET_AVAILABLE = True
except ImportError:
    NEURALPROPHET_AVAILABLE = False
    NeuralProphet = None


@register_engine("neural_prophet_reg", "neuralprophet")
class NeuralProphetEngine(TimeSeriesEngine):
    """
    NeuralProphet engine for time series forecasting.

    Provides PyTorch-based neural network forecasting with autoregressive
    components, supporting GPU acceleration and deep AR-Net architectures.
    """

    def __init__(self):
        if not NEURALPROPHET_AVAILABLE:
            raise ImportError(
                "NeuralProphet requires neuralprophet and torch. Install with:\n"
                "  pip install neuralprophet\n"
                "For CPU-only PyTorch (smaller): "
                "pip install torch --index-url https://download.pytorch.org/whl/cpu"
            )

        # Parameter mapping: tidymodels → NeuralProphet
        # Note: Some parameters require special handling (see translate_params)
        self.param_map = {
            # Growth & Trend
            "growth": "growth",
            "changepoints_range": "changepoints_range",
            "n_changepoints": "n_changepoints",
            "trend_reg": "trend_reg",
            # Seasonality
            "yearly_seasonality": "yearly_seasonality",
            "weekly_seasonality": "weekly_seasonality",
            "daily_seasonality": "daily_seasonality",
            "seasonality_mode": "seasonality_mode",
            "seasonality_reg": "seasonality_reg",
            # AR-Net
            "n_lags": "n_lags",
            "ar_reg": "ar_reg",
            # Note: num_hidden_layers and d_hidden → ar_layers (handled specially)
            # Training
            "epochs": "epochs",
            "learning_rate": "learning_rate",
            "batch_size": "batch_size",
            "loss_func": "loss_func",
            # Uncertainty
            "quantiles": "quantiles",
            # System (handled specially)
            # 'device' → 'accelerator'
            # 'random_seed' not supported in NeuralProphet 0.9.0
        }

    def translate_params(self, spec):
        """
        Translate tidymodels parameters to NeuralProphet API.

        Parameters
        ----------
        spec : ModelSpec
            Model specification with parameters

        Returns
        -------
        dict
            Translated parameters for NeuralProphet
        """
        translated = {}

        # Handle standard parameter mappings
        n_lags = spec.args.get("n_lags", 0)
        for tidy_param, np_param in self.param_map.items():
            if tidy_param in spec.args:
                value = spec.args[tidy_param]

                # Skip None values (use NeuralProphet defaults)
                if value is None:
                    continue

                # Skip ar_reg when n_lags is 0 (NeuralProphet rejects it)
                if tidy_param == "ar_reg" and n_lags == 0:
                    continue

                translated[np_param] = value

        # Handle AR-Net hidden layers: num_hidden_layers + d_hidden → ar_layers
        num_layers = spec.args.get("num_hidden_layers")
        d_hidden = spec.args.get("d_hidden")

        if num_layers is not None and num_layers > 0:
            # Default hidden dimension if not specified
            hidden_dim = d_hidden if d_hidden is not None else 4
            # Create list: [hidden_dim] * num_layers
            translated["ar_layers"] = [hidden_dim] * num_layers

        # Handle device → accelerator
        device = spec.args.get("device")
        if device is not None:
            if device == "cpu":
                translated["accelerator"] = "cpu"
            elif device in ["cuda", "gpu"]:
                translated["accelerator"] = "gpu"
            else:
                translated["accelerator"] = device

        # Note: random_seed not supported in NeuralProphet 0.9.0
        # Silently ignore if specified

        return translated

    def fit_raw(self, spec, data, formula, date_col=None, **kwargs):
        """
        Fit NeuralProphet model on raw data.

        Parameters
        ----------
        spec : ModelSpec
            Model specification with parameters
        data : pd.DataFrame
            Training data with datetime and outcome columns
        formula : str
            Formula string (e.g., "y ~ date + regressor1")

        Returns
        -------
        tuple
            (fit_data_dict, blueprint_dict) where:
            - fit_data_dict: Contains fitted model and training info
            - blueprint_dict: Contains formula and column mappings
        """
        # Parse formula
        formula_info = parse_neural_prophet_formula(formula, data)
        outcome_col = formula_info["outcome"]
        date_col = formula_info["date_col"]
        regressors = formula_info["regressors"]

        # Validate data for AR if n_lags > 0
        n_lags = spec.args.get("n_lags", 0)
        if n_lags > 0:
            validate_data_for_ar(data, n_lags)

        # Prepare data in NeuralProphet format
        np_data, col_mapping = prepare_neuralprophet_data(data, outcome_col, date_col, regressors)

        # Translate parameters
        np_params = self.translate_params(spec)

        # Create NeuralProphet model
        try:
            # Build initialization parameters
            init_params = np_params.copy()

            # Remove training-specific params from init
            training_params = {}
            for param in ["epochs", "learning_rate", "batch_size"]:
                if param in init_params:
                    training_params[param] = init_params.pop(param)

            # Initialize model
            model = NeuralProphet(**init_params)

            # Add future regressors if present
            if regressors:
                for regressor in regressors:
                    model.add_future_regressor(regressor)

            # Fit model.
            # epochs is owned by the central frequency/length resolver (resolve_default_params,
            # invoked once per fit inside ModelSpec.fit), which fills spec.args['epochs'] with a
            # conservative, frequency-aware value BEFORE this engine runs. We must NOT re-impose
            # the old overfit-prone default of 100 here. The fallback below is a LAST-RESORT
            # only-if-truly-absent guard (e.g. fit_raw invoked directly, bypassing the resolver);
            # it mirrors the most-regularised "short"/low-frequency policy cell (30) rather than
            # the wider 100, biasing to regularise per the project rule.
            epochs = training_params.get("epochs", 30)

            # Prepare training arguments
            fit_kwargs = {"freq": "auto"}  # Auto-detect frequency

            if "learning_rate" in training_params and training_params["learning_rate"] is not None:
                fit_kwargs["learning_rate"] = training_params["learning_rate"]

            if "batch_size" in training_params and training_params["batch_size"] is not None:
                fit_kwargs["batch_size"] = training_params["batch_size"]

            # Fit the model.
            # Review 2026-04-17 L-T2: narrow the failure handler around the
            # single call that can raise model-level errors so the original
            # traceback (and ``from e`` chain) is preserved for debugging.
            try:
                metrics = model.fit(np_data, epochs=epochs, **fit_kwargs)
            except (ValueError, TypeError, RuntimeError) as e:
                raise RuntimeError(f"NeuralProphet model fitting failed: {e}") from e

            # Make predictions on training data for residuals
            train_predictions = model.predict(np_data)

            # Extract components
            try:
                components_df = extract_neural_prophet_components(model, np_data)
            except Exception as e:
                warnings.warn(f"Could not extract components: {e}")
                components_df = pd.DataFrame()

            # Prepare fit_data dictionary
            fit_data = {
                "model": model,
                "training_data": np_data.copy(),
                "col_mapping": col_mapping,
                "regressors": regressors,
                "train_predictions": train_predictions,
                "components": components_df,
                "metrics": metrics,
                "device": init_params.get("accelerator", "cpu"),  # Get accelerator from params
                "formula_info": formula_info,
            }

            # Prepare blueprint dictionary
            blueprint = {
                "formula": formula,
                "outcome_col": outcome_col,
                "date_col": date_col,
                "regressors": regressors,
                "col_mapping": col_mapping,
            }

            return (fit_data, blueprint)

        except (ValueError, TypeError, RuntimeError) as e:
            raise RuntimeError(f"NeuralProphet model fitting failed: {str(e)}") from e

    def predict_raw(self, fit, new_data, type="numeric", alpha=None):
        """
        Make predictions on new data.

        Parameters
        ----------
        fit : ModelFit
            Fitted model object
        new_data : pd.DataFrame
            New data with datetime (and regressors if used in training)
        type : str
            Prediction type: 'numeric' or 'conf_int'

        Returns
        -------
        pd.DataFrame
            Predictions indexed by date with columns:
            - .pred: Point predictions (type='numeric')
            - .pred, .pred_lower, .pred_upper: Predictions with intervals (type='conf_int')
        """
        model = fit.fit_data["model"]
        col_mapping = fit.fit_data["col_mapping"]
        regressors = fit.fit_data["regressors"]
        formula_info = fit.fit_data["formula_info"]

        # Prepare new data in NeuralProphet format
        outcome_col = formula_info["outcome"]
        date_col = formula_info["date_col"]

        # Create DataFrame for prediction
        predict_df = new_data.copy()

        # Ensure date column exists
        if date_col not in predict_df.columns:
            raise ValueError(
                f"Date column '{date_col}' not found in new_data. "
                f"Available columns: {list(predict_df.columns)}"
            )

        # Rename to NeuralProphet format
        predict_df = predict_df.rename(columns={date_col: "ds"})

        # Ensure datetime type
        if not pd.api.types.is_datetime64_any_dtype(predict_df["ds"]):
            predict_df["ds"] = pd.to_datetime(predict_df["ds"])

        # Select columns (ds + regressors)
        cols_to_keep = ["ds"]
        if regressors:
            for reg in regressors:
                if reg not in predict_df.columns:
                    raise ValueError(
                        f"Regressor '{reg}' not found in new_data. "
                        f"Required regressors: {regressors}"
                    )
                cols_to_keep.append(reg)

        predict_df = predict_df[cols_to_keep]

        # Handle AR models differently - use make_future_dataframe for pure future predictions
        n_lags = fit.spec.args.get("n_lags", 0)

        if n_lags > 0:
            # For AR models predicting into the future, use make_future_dataframe
            # This properly handles the AR lags by extending from training data
            n_future = len(predict_df)

            try:
                # Create future dataframe (includes freq from training data)
                future_df = model.make_future_dataframe(
                    df=fit.fit_data["training_data"],  # Historical data for AR lags
                    periods=n_future,
                    n_historic_predictions=True,  # Include historical predictions for AR
                )

                # Use only the future portion (last n_future rows)
                predict_df_for_model = future_df.tail(n_future).copy()

                # Add any regressors if present
                if regressors:
                    for reg in regressors:
                        # Match regressors from input to future dataframe
                        predict_df_for_model[reg] = predict_df[reg].values

            except (ValueError, RuntimeError, KeyError) as e:
                # Fallback: If make_future_dataframe fails, try direct prediction
                warnings.warn(
                    f"[neural_prophet_reg] make_future_dataframe failed ({e}), using direct prediction",
                    RuntimeWarning,
                    stacklevel=2,
                )
                predict_df_for_model = predict_df.copy()
                predict_df_for_model["y"] = np.nan
        else:
            # Non-AR models: Just add NaN 'y' column as before
            predict_df_for_model = predict_df.copy()
            predict_df_for_model["y"] = np.nan

        # Make predictions
        try:
            forecast = model.predict(predict_df_for_model)
        except Exception as e:
            raise RuntimeError(f"NeuralProphet prediction failed: {str(e)}")

        # Extract predictions
        date_index = predict_df["ds"]

        if type == "numeric":
            # Return point predictions
            result = pd.DataFrame({".pred": forecast["yhat1"].values}, index=date_index)

        elif type == "conf_int":
            # Return predictions with confidence intervals
            # Check if quantile columns exist
            quantile_cols = [col for col in forecast.columns if "yhat1" in col]

            # Default to yhat1 if no quantiles
            if "yhat1 5.0%" in forecast.columns and "yhat1 95.0%" in forecast.columns:
                result = pd.DataFrame(
                    {
                        ".pred": forecast["yhat1"].values,
                        ".pred_lower": forecast["yhat1 5.0%"].values,
                        ".pred_upper": forecast["yhat1 95.0%"].values,
                    },
                    index=date_index,
                )
            else:
                # No quantiles available, return point predictions only
                warnings.warn(
                    "Quantile predictions not available. "
                    "Set quantiles=[0.05, 0.95] in model specification."
                )
                result = pd.DataFrame(
                    {
                        ".pred": forecast["yhat1"].values,
                        ".pred_lower": forecast["yhat1"].values,
                        ".pred_upper": forecast["yhat1"].values,
                    },
                    index=date_index,
                )

        else:
            raise ValueError(f"Unknown prediction type: {type}")

        return result

    def extract_outputs(self, fit):
        """
        Extract three-DataFrame output from fitted model.

        Parameters
        ----------
        fit : ModelFit
            Fitted model object

        Returns
        -------
        tuple
            (outputs, coefficients, stats) where:
            - outputs: Observation-level results
            - coefficients: Model parameters
            - stats: Model-level statistics
        """
        model = fit.fit_data["model"]
        training_data = fit.fit_data["training_data"]
        train_predictions = fit.fit_data["train_predictions"]
        components_df = fit.fit_data["components"]

        # 1. Build outputs DataFrame
        # Note: Align actuals and fitted by using train_predictions index
        # (NeuralProphet may drop rows for AR lags)
        actuals_full = training_data["y"].values
        fitted_full = train_predictions["yhat1"].values

        # Check if lengths match, if not, use common indices
        if len(actuals_full) != len(fitted_full):
            # Use train_predictions indices to align
            common_idx = train_predictions.index
            actuals_aligned = training_data.loc[common_idx, "y"].values
            fitted_aligned = fitted_full
        else:
            actuals_aligned = actuals_full
            fitted_aligned = fitted_full

        # Extract date column from training data (TS-C3 fix)
        if len(actuals_full) != len(fitted_full):
            dates_aligned = training_data.loc[common_idx, "ds"].values
        else:
            dates_aligned = training_data["ds"].values

        outputs_data = {
            "date": dates_aligned,
            "actuals": actuals_aligned,
            "fitted": fitted_aligned,
        }

        # Calculate residuals
        outputs_data["residuals"] = outputs_data["actuals"] - outputs_data["fitted"]

        # Use fitted values directly as 'forecast'
        outputs_data["forecast"] = np.array(fitted_aligned)

        # Split column (all training data)
        outputs_data["split"] = "train"

        # Add component columns if available
        if not components_df.empty:
            # Align components with predictions as well
            if len(components_df) == len(fitted_aligned):
                for col in components_df.columns:
                    outputs_data[col] = components_df[col].values
            else:
                warnings.warn("Component lengths don't match predictions, skipping")

        outputs = pd.DataFrame(outputs_data)

        # Add standard columns for tracking
        outputs["model"] = fit.spec.model_type
        outputs["model_group_name"] = "default"
        outputs["group"] = "default"

        # 2. Build coefficients DataFrame
        # Neural network weights are not interpretable like linear models
        # Extract key parameters instead
        coef_data = []

        # Add trend changepoint information if available
        # Review 2026-04-17 C5: standardise coefficient dict keys to the
        # documented contract ``variable/coefficient/std_error/t_stat/p_value/
        # ci_0.025/ci_0.975/vif`` so downstream consumers (tune, workflowsets,
        # py_mcp, SHAP tools) can iterate uniformly across engines.
        try:
            # Get model parameters
            n_changepoints = fit.spec.args.get("n_changepoints", 10)
            coef_data.append(
                {
                    "variable": "n_changepoints",
                    "coefficient": n_changepoints,
                    "std_error": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "ci_0.025": np.nan,
                    "ci_0.975": np.nan,
                    "vif": np.nan,
                }
            )

            # Add AR lags if present
            n_lags = fit.spec.args.get("n_lags", 0)
            if n_lags > 0:
                coef_data.append(
                    {
                        "variable": "n_lags",
                        "coefficient": n_lags,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                        "component": "ar_net",  # NEW: Mark as AR-Net parameter
                    }
                )

            # Add AR regularization if present
            ar_reg = fit.spec.args.get("ar_reg", None)
            if ar_reg is not None and n_lags > 0:
                coef_data.append(
                    {
                        "variable": "ar_reg",
                        "coefficient": ar_reg,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                        "component": "ar_net",  # NEW: Mark as AR-Net parameter
                    }
                )

        except Exception as e:
            warnings.warn(f"Could not extract model parameters: {e}")

        coefficients = pd.DataFrame(coef_data) if coef_data else pd.DataFrame()

        # Add standard columns
        if not coefficients.empty:
            coefficients["model"] = fit.spec.model_type
            coefficients["model_group_name"] = "default"
            coefficients["group"] = "default"

        # 3. Build stats DataFrame — use centralized metrics in long format (TS-C2 fix)
        actuals = outputs_data["actuals"]
        fitted = outputs_data["fitted"]

        # Filter out NaN values (e.g., from AR lags at the beginning)
        valid_mask = ~(np.isnan(actuals) | np.isnan(fitted))
        actuals_valid = actuals[valid_mask]
        fitted_valid = fitted[valid_mask]

        stats_rows = []

        # Calculate metrics using centralized utility on valid data only
        if len(actuals_valid) > 0:
            train_metrics = self._calculate_metrics(actuals_valid, fitted_valid)
            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

            # Add n_valid as a metric
            stats_rows.append(
                {
                    "metric": "n_valid",
                    "value": len(actuals_valid),
                    "split": "train",
                }
            )

        # Residual diagnostics
        residuals_valid = actuals_valid - fitted_valid
        if len(residuals_valid) > 0:
            resid_diag = self._calculate_residual_diagnostics(residuals_valid)
            for metric_name, value in resid_diag.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Add component R² if components available
        if not components_df.empty and len(actuals_valid) > 0:
            component_r2 = calculate_component_r2(actuals_valid, components_df.loc[valid_mask])
            for comp_name, comp_r2 in component_r2.items():
                stats_rows.append(
                    {
                        "metric": (
                            comp_name
                            if comp_name in ["ar_partial_r2", "ar_active"]
                            else f"{comp_name}_r2"
                        ),
                        "value": comp_r2,
                        "split": "train",
                    }
                )

        # Model info
        stats_rows.extend(
            [
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "n_lags", "value": fit.spec.args.get("n_lags", 0), "split": ""},
            ]
        )

        stats = pd.DataFrame(stats_rows)

        # Add standard columns
        stats["model"] = fit.spec.model_type
        stats["model_group_name"] = "default"
        stats["group"] = "default"

        return (outputs, coefficients, stats)

    def fit(self, spec, molded):
        """Not implemented - NeuralProphet uses raw data path."""
        raise NotImplementedError(
            "NeuralProphet uses raw data path (fit_raw). "
            "Use ModelSpec.fit(data, formula) instead of providing molded data."
        )

    def predict(self, fit, molded, type):
        """Not implemented - NeuralProphet uses raw data path."""
        raise NotImplementedError(
            "NeuralProphet uses raw data path (predict_raw). "
            "Use ModelFit.predict(new_data) instead of providing molded data."
        )
