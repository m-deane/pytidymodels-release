"""
Sklearn engine for Support Vector Machine with Linear kernel

Maps svm_linear to sklearn's LinearSVR
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.outcome_labels import as_indexed_series, classification_frame
from py_parsnip.utils.interval_utils import interval_alpha, wants_interval, with_residual_interval


@register_engine("svm_linear", "sklearn")
class SklearnSVMLinearEngine(Engine):
    """
    Sklearn engine for SVM with linear kernel.

    Parameter mapping:
    - cost → C
    - margin → epsilon
    """

    param_map = {
        "cost": "C",
        "margin": "epsilon",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit Linear SVM using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Optional original training data for date extraction

        Returns:
            Dict containing fitted model and metadata
        """
        classification = spec.mode == "classification"
        if classification:
            from sklearn.svm import SVC as SVMModel
        else:
            from sklearn.svm import LinearSVR as SVMModel

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # LinearSVR doesn't use intercepts - remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        # No real predictors left (e.g. formula "y ~ 1" resolves to only Intercept):
        # fail with a clear message instead of letting sklearn's check_array hit
        # numpy.result_type() on a 0-column array.
        if X.shape[1] == 0:
            raise ValueError(
                "svm_linear requires at least one predictor column, but the formula "
                "resolved to zero predictors (only an Intercept term, e.g. 'y ~ 1'). "
                "SVM engines do not fit an intercept, so at least one real predictor "
                "is required. Add predictor columns to the formula or recipe."
            )

        if classification:
            y = as_indexed_series(y, getattr(X, "index", None))
        elif isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]

        # Translate parameters
        model_args = self.translate_params(spec.args)

        # Set defaults if not provided
        if "C" not in model_args:
            model_args["C"] = 1.0
        if classification:
            model_args.pop("epsilon", None)
            model_args["kernel"] = "linear"
            model_args["probability"] = True
        elif "epsilon" not in model_args:
            model_args["epsilon"] = 0.0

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
        model = SVMModel(**model_args)
        model.fit(X, y)

        # Calculate fitted values (in-sample predictions)
        fitted = model.predict(X)

        if classification:
            residuals = None
        else:
            residuals = (y.values if isinstance(y, pd.Series) else y) - fitted

        # Return fitted model and metadata
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "SVC" if classification else "LinearSVR",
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

        # LinearSVR doesn't use intercepts - remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if fit.spec.mode == "classification":
            return classification_frame(model, X, type, "svm_linear")
        if type != "numeric" and not wants_interval(type):
            raise ValueError(
                "svm_linear only supports type='numeric' or 'pred_int', got '%s'" % (type,)
            )

        # Make predictions
        predictions = model.predict(X)

        if wants_interval(type):
            return with_residual_interval(
                predictions, fit.fit_data.get("residuals"), interval_alpha(fit)
            )
        return pd.DataFrame({".pred": predictions})

    def _calculate_residual_diagnostics(self, residuals: np.ndarray) -> Dict[str, float]:
        """Calculate residual diagnostic statistics using shared utility."""
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        return calculate_residual_diagnostics(residuals)

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output for Linear SVM.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level (actuals, fitted, forecast, residuals, split)
            - Coefficients: Linear coefficients from the SVM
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
        feature_names = fit.fit_data.get("feature_names", [])
        coef_values = model.coef_ if hasattr(model, "coef_") else []

        # Linear SVM has coefficients but no statistical inference (p-values, etc.)
        coefficients = pd.DataFrame(
            {
                "variable": feature_names,
                "coefficient": coef_values,
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "ci_0.025": np.nan,
                "ci_0.975": np.nan,
                "vif": np.nan,
                "model": fit.model_name if fit.model_name else fit.spec.model_type,
                "model_group_name": fit.model_group_name if fit.model_group_name else "",
                "group": "global",
            }
        )

        # ====================
        # 3. STATS DataFrame (model-level metrics by split)
        # ====================
        stats_rows = []

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(y_train_values, fitted_values)

            # H-S3: adj_r_squared is not well-defined for SVR (free parameters depend on
            # support vectors, not n_features); report NaN.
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

            # H-S3: see above; adj_r_squared is not well-defined for SVR.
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
                {"metric": "C", "value": model.C, "split": ""},
                {"metric": "epsilon", "value": model.epsilon, "split": ""},
                {
                    "metric": "intercept",
                    "value": model.intercept_[0] if hasattr(model, "intercept_") else np.nan,
                    "split": "",
                },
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
