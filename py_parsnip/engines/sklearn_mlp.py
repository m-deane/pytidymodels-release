"""
Sklearn engine for Multi-Layer Perceptron (Neural Network)

Maps mlp to sklearn's MLPRegressor
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.outcome_labels import as_indexed_series, classification_frame


def _float_codes_for_string_labels(y):
    """Map non-numeric class labels to float codes for MLPClassifier.

    sklearn 1.6 scores early stopping with ``np.isnan`` on inverse-transformed
    predictions. String labels make that check raise. Float codes stay numeric,
    and the caller writes the original labels back onto ``classes_`` after fit.
    Numeric outcomes are returned unchanged.
    """
    values = np.asarray(y)
    if values.dtype.kind in ("b", "i", "u", "f"):
        return y, None
    classes = np.unique(values.astype(object))
    code = {label: float(i) for i, label in enumerate(classes)}
    coded = pd.Series(
        [code[value] for value in values], index=getattr(y, "index", None), dtype=float
    )
    return coded, classes


@register_engine("mlp", "sklearn")
class SklearnMLPEngine(Engine):
    """
    Sklearn engine for Multi-Layer Perceptron.

    Parameter mapping:
    - hidden_units → hidden_layer_sizes
    - penalty → alpha
    - epochs → max_iter
    - learn_rate → learning_rate_init
    - activation → activation
    """

    param_map = {
        "hidden_units": "hidden_layer_sizes",
        "penalty": "alpha",
        "epochs": "max_iter",
        "learn_rate": "learning_rate_init",
        "activation": "activation",
        # Early-stopping triple — wired so the central frequency/length resolver can turn
        # early stopping ON (with a validation hold-out + patience) for medium/long buckets
        # where it is the single highest-value overfit guard, while leaving it OFF for short
        # series. sklearn native names pass straight through.
        "early_stopping": "early_stopping",
        "validation_fraction": "validation_fraction",
        "n_iter_no_change": "n_iter_no_change",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit Multi-Layer Perceptron using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Optional original training data for date extraction

        Returns:
            Dict containing fitted model and metadata
        """
        classification = spec.mode == "classification"
        if spec.mode not in ("regression", "classification"):
            raise ValueError(
                f"mlp mode must be 'regression' or 'classification', got '{spec.mode}'."
            )

        if classification:
            from sklearn.neural_network import MLPClassifier as MLPModel
        else:
            from sklearn.neural_network import MLPRegressor as MLPModel

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # MLPs don't use intercepts - remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        class_labels = None
        if classification:
            y = as_indexed_series(y, getattr(X, "index", None))
            y_fit, class_labels = _float_codes_for_string_labels(y)
        elif isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]
            y_fit = y
        else:
            y_fit = y

        # Translate parameters
        model_args = self.translate_params(spec.args)

        # Cast integer params for defense-in-depth (tuning grid may produce floats)
        if "hidden_layer_sizes" in model_args:
            hs = model_args["hidden_layer_sizes"]
            if isinstance(hs, (list, tuple)):
                model_args["hidden_layer_sizes"] = tuple(int(x) for x in hs)
            else:
                model_args["hidden_layer_sizes"] = (int(hs),)
        if "max_iter" in model_args:
            model_args["max_iter"] = int(model_args["max_iter"])
        if "n_iter_no_change" in model_args and model_args["n_iter_no_change"] is not None:
            model_args["n_iter_no_change"] = int(model_args["n_iter_no_change"])

        # Overfit-relevant defaults (hidden_layer_sizes / alpha / max_iter /
        # learning_rate_init) are NOT hard-coded here anymore. The central frequency/length
        # resolver (resolve_default_params, invoked once per fit inside ModelSpec.fit) fills
        # these on spec.args BEFORE the engine runs, so the resolved value is authoritative —
        # re-imposing sklearn's overfit-prone (100,) / 0.0001 / 200 / 0.001 here would
        # silently override the conservative policy.
        #
        # The guards below are LAST-RESORT only-if-truly-absent fallbacks (e.g. an engine
        # invoked directly, bypassing ModelSpec.fit and thus the resolver). They mirror the
        # most-regularised "short"/low-frequency policy cell rather than sklearn's wider
        # defaults, biasing to regularise per the project rule.
        model_args.setdefault("hidden_layer_sizes", (8,))
        model_args.setdefault("alpha", 0.1)
        model_args.setdefault("max_iter", 300)
        model_args.setdefault("learning_rate_init", 0.001)

        # activation is NOT an overfit lever and is not owned by the resolver; keep relu.
        if "activation" not in model_args:
            model_args["activation"] = "relu"

        # Add random_state for reproducibility (allow user override)
        model_args.setdefault("random_state", 42)

        # Pre-check for NaN in predictors
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), step_impute_knn(), "
                "or step_naomit() in a recipe to handle missing values before fitting."
            )

        # Create and fit model
        model = MLPModel(**model_args)
        model.fit(X, y_fit)
        if class_labels is not None:
            model.classes_ = np.asarray(class_labels)
            binarizer = getattr(model, "_label_binarizer", None)
            if binarizer is not None:
                binarizer.classes_ = np.asarray(class_labels)

        # Calculate fitted values (in-sample predictions)
        fitted = model.predict(X)

        if classification:
            residuals = np.full(len(np.asarray(fitted)), np.nan)
        else:
            residuals = (y.values if isinstance(y, pd.Series) else y) - fitted

        # Return fitted model and metadata
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "MLPClassifier" if classification else "MLPRegressor",
            "feature_names": list(X.columns),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions using fitted sklearn model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type ("numeric" for regression)

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        # MLPs don't use intercepts - remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if fit.spec.mode == "classification":
            return classification_frame(model, X, type, "mlp")
        if type != "numeric":
            raise ValueError(f"mlp only supports type='numeric', got '{type}'")

        # Make predictions
        predictions = model.predict(X)

        # Return as DataFrame with standard column name
        return pd.DataFrame({".pred": predictions})

    def _calculate_residual_diagnostics(self, residuals: np.ndarray) -> Dict[str, float]:
        """Calculate residual diagnostic statistics using shared utility."""
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        return calculate_residual_diagnostics(residuals)

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output for MLP.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level (actuals, fitted, forecast, residuals, split)
            - Coefficients: Layer weights summary (not individual weights due to complexity)
            - Stats: Model-level metrics by split (RMSE, MAE, R-squared, etc.)
        """
        model = fit.fit_data["model"]

        # ====================
        # 1. OUTPUTS DataFrame (observation-level)
        # ====================
        outputs_list = []

        # Training data
        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")

        if y_train is not None and fitted is not None:
            # Convert to numpy arrays
            if isinstance(y_train, pd.Series):
                y_train_values = y_train.values
            else:
                y_train_values = y_train

            if isinstance(fitted, pd.Series):
                fitted_values = fitted.values
            else:
                fitted_values = fitted

            # Create forecast: actuals where they exist, fitted where they don't
            forecast_train = (
                pd.Series(y_train_values).combine_first(pd.Series(fitted_values)).values
            )

            train_df = pd.DataFrame(
                {
                    "actuals": y_train_values,
                    "fitted": fitted_values,
                    "forecast": forecast_train,
                    "split": "train",
                    "model": fit.model_name if fit.model_name else fit.spec.model_type,
                    "model_group_name": fit.model_group_name if fit.model_group_name else "",
                    "group": "global",
                }
            )

            # Add residuals
            if residuals is not None:
                train_df["residuals"] = residuals
            else:
                train_df["residuals"] = y_train_values - fitted_values

            outputs_list.append(train_df)

        # Test data (if evaluated via fit.evaluate())
        test_data = None
        test_preds = None
        outcome_col = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values

            # Create forecast: actuals where they exist, fitted where they don't
            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": forecast_test,
                    "split": "test",
                    "model": fit.model_name if fit.model_name else fit.spec.model_type,
                    "model_group_name": fit.model_group_name if fit.model_group_name else "",
                    "group": "global",
                }
            )

            # Add residuals
            test_df["residuals"] = test_actuals - test_predictions

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Try to add date column if original data has datetime columns
        try:
            from py_parsnip.utils import _infer_date_column

            # Check if we have original data with datetime
            if fit.fit_data.get("original_training_data") is not None:
                date_col = _infer_date_column(
                    fit.fit_data["original_training_data"], spec_date_col=None, fit_date_col=None
                )

                # Extract date values for training data
                if date_col == "__index__":
                    train_dates = fit.fit_data["original_training_data"].index.values
                else:
                    train_dates = fit.fit_data["original_training_data"][date_col].values

                # Handle test data if present
                if fit.evaluation_data and "original_test_data" in fit.evaluation_data:
                    test_data_orig = fit.evaluation_data["original_test_data"]
                    if date_col == "__index__":
                        test_dates = test_data_orig.index.values
                    else:
                        test_dates = test_data_orig[date_col].values

                    # Combine train and test dates
                    all_dates = np.concatenate([train_dates, test_dates])
                else:
                    all_dates = train_dates

                # Insert date column at position 0
                outputs.insert(0, "date", all_dates)

        except (ValueError, ImportError):
            # No datetime columns or error - skip date column (backward compat)
            pass

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        # For MLP, individual weights are too numerous to report meaningfully
        # Instead, report layer-wise weight statistics
        coef_rows = []

        if hasattr(model, "coefs_"):
            for i, coef_matrix in enumerate(model.coefs_):
                layer_name = f"layer_{i}_to_{i+1}"
                coef_rows.append(
                    {
                        "variable": layer_name,
                        "coefficient": np.mean(coef_matrix),  # Mean weight
                        "std_error": np.std(coef_matrix),  # Std of weights
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.percentile(coef_matrix.flatten(), 2.5),
                        "ci_0.975": np.percentile(coef_matrix.flatten(), 97.5),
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
        # 3. STATS DataFrame (model-level metrics by split)
        # ====================
        stats_rows = []

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(y_train_values, fitted_values)

            # Calculate adjusted R-squared
            n = len(y_train_values)
            k = fit.fit_data["n_features"]
            if not np.isnan(train_metrics["r_squared"]) and n > k + 1:
                adj_r_squared = 1 - ((1 - train_metrics["r_squared"]) * (n - 1) / (n - k - 1))
                train_metrics["adj_r_squared"] = adj_r_squared
            else:
                train_metrics["adj_r_squared"] = np.nan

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

            # Adjusted R-squared for test
            n = len(test_actuals)
            k = fit.fit_data["n_features"]
            if not np.isnan(test_metrics["r_squared"]) and n > k + 1:
                adj_r_squared = 1 - ((1 - test_metrics["r_squared"]) * (n - 1) / (n - k - 1))
                test_metrics["adj_r_squared"] = adj_r_squared
            else:
                test_metrics["adj_r_squared"] = np.nan

            for metric_name, value in test_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "test",
                    }
                )

        # Residual diagnostics (training data)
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
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.formula if hasattr(blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {
                    "metric": "hidden_layer_sizes",
                    "value": str(model.hidden_layer_sizes),
                    "split": "",
                },
                {"metric": "activation", "value": model.activation, "split": ""},
                {"metric": "alpha", "value": model.alpha, "split": ""},
                {"metric": "learning_rate_init", "value": model.learning_rate_init, "split": ""},
                {"metric": "n_iter", "value": model.n_iter_, "split": ""},
                {"metric": "n_layers", "value": model.n_layers_, "split": ""},
                {"metric": "loss", "value": model.loss_, "split": "train"},
                {"metric": "n_features", "value": fit.fit_data["n_features"], "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
            ]
        )

        # Add training date range
        train_dates = None
        try:
            from py_parsnip.utils import _infer_date_column

            if fit.fit_data.get("original_training_data") is not None:
                date_col = _infer_date_column(
                    fit.fit_data["original_training_data"], spec_date_col=None, fit_date_col=None
                )

                if date_col == "__index__":
                    train_dates = fit.fit_data["original_training_data"].index.values
                else:
                    train_dates = fit.fit_data["original_training_data"][date_col].values
        except (ValueError, ImportError, KeyError):
            pass

        if train_dates is not None and len(train_dates) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(train_dates[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(train_dates[-1]), "split": "train"},
                ]
            )

        stats = pd.DataFrame(stats_rows)

        # Add model metadata
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
