"""
Sklearn engine for decision tree

Maps decision_tree to sklearn's DecisionTreeRegressor
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.interval_utils import interval_alpha, wants_interval, with_residual_interval


@register_engine("decision_tree", "sklearn")
class SklearnDecisionTreeEngine(Engine):
    """
    Sklearn engine for decision tree.

    Parameter mapping:
    - tree_depth → max_depth
    - min_n → min_samples_split
    - cost_complexity → ccp_alpha
    """

    param_map = {
        "tree_depth": "max_depth",
        "min_n": "min_samples_split",
        "cost_complexity": "ccp_alpha",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit decision tree model using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors

        Returns:
            Dict containing fitted model and metadata
        """
        from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # Decision trees don't use intercepts - remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if spec.mode == "regression":
            model_class = DecisionTreeRegressor
            if isinstance(y, pd.DataFrame):
                if y.shape[1] == 1:
                    y = y.iloc[:, 0]
        elif spec.mode == "classification":
            model_class = DecisionTreeClassifier
            if isinstance(y, pd.DataFrame):
                if y.shape[1] == 1:
                    y = y.iloc[:, 0]
                else:
                    class_labels = []
                    for col in y.columns:
                        if "[" in col and "]" in col:
                            class_labels.append(col.split("[")[1].split("]")[0])
                        else:
                            class_labels.append(col)
                    y = pd.Series(
                        [class_labels[i] for i in y.values.argmax(axis=1)],
                        index=y.index,
                    )
        else:
            raise ValueError(
                f"decision_tree mode must be 'regression' or 'classification', got '{spec.mode}'. "
                "Use .set_mode() to set the mode."
            )

        # Translate parameters
        model_args = self.translate_params(spec.args)

        # Drop any None-valued params so sklearn / the resolved defaults stay
        # authoritative (a None reaching DecisionTreeRegressor for an int-typed
        # arg like min_samples_split would raise).
        model_args = {k: v for k, v in model_args.items() if v is not None}

        # OVERFIT-DEFAULT POLICY (frequency-adaptive resolver is the single source
        # of truth — see py_parsnip/utils/default_params.py + ModelSpec.fit()).
        # The central resolver fills UNSET tree_depth / min_n / cost_complexity at
        # fit time with conservative, frequency- and length-aware values, so this
        # engine MUST NOT re-impose the old overfit defaults
        # (min_samples_split=2 / ccp_alpha=0.0). Those previously-hard-coded
        # fallbacks are intentionally removed; if a registry-owned param is still
        # absent here (only on a hard resolver failure) sklearn's own default
        # applies, matching the documented graceful-fallback contract.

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
        model = model_class(**model_args)
        model.fit(X, y)

        # Calculate fitted values (in-sample predictions)
        fitted = model.predict(X)

        # Calculate residuals (regression only)
        if spec.mode == "regression":
            residuals = (y.values if isinstance(y, pd.Series) else y) - fitted
        else:
            residuals = None

        # Return fitted model and metadata
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": model_class.__name__,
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

        # Decision trees don't use intercepts - remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if fit.spec.mode == "regression":
            if type != "numeric" and not wants_interval(type):
                raise ValueError(
                    "decision_tree in regression mode supports type='numeric' "
                    "or 'pred_int', got '%s'" % (type,)
                )
            predictions = model.predict(X)
            if wants_interval(type):
                return with_residual_interval(
                    predictions, fit.fit_data.get("residuals"), interval_alpha(fit)
                )
            return pd.DataFrame({".pred": predictions})

        elif fit.spec.mode == "classification":
            if type == "class":
                predictions = model.predict(X)
                return pd.DataFrame({".pred_class": predictions})
            elif type == "prob":
                probs = model.predict_proba(X)
                class_names = model.classes_
                return pd.DataFrame(
                    probs,
                    columns=[f".pred_{cls}" for cls in class_names],
                )
            else:
                raise ValueError(
                    f"decision_tree in classification mode supports type='class' or 'prob', got '{type}'"
                )
        else:
            raise ValueError(f"Unknown mode: {fit.spec.mode}")

    def _calculate_residual_diagnostics(
        self, residuals: np.ndarray, X: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate residual diagnostic statistics using shared utility."""
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        return calculate_residual_diagnostics(residuals)

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output for decision tree.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level (actuals, fitted, forecast, residuals, split)
            - Coefficients: Feature importances (instead of coefficients)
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
        # 2. COEFFICIENTS DataFrame (Feature Importances for Decision Tree)
        # ====================
        feature_names = fit.fit_data.get("feature_names", [])
        feature_importances = model.feature_importances_

        # For Decision Tree, we report feature importances instead of coefficients
        coefficients = pd.DataFrame(
            {
                "variable": feature_names,
                "coefficient": feature_importances,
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
                    "metric": "max_depth",
                    "value": model.max_depth if model.max_depth is not None else np.nan,
                    "split": "",
                },
                {"metric": "n_leaves", "value": model.get_n_leaves(), "split": ""},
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
