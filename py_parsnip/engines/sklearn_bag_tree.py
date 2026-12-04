"""
Sklearn engine for bagged trees

Maps bag_tree to sklearn's BaggingRegressor/BaggingClassifier
with DecisionTreeRegressor/DecisionTreeClassifier as base estimators.
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.interval_utils import interval_alpha, wants_interval, with_residual_interval


@register_engine("bag_tree", "sklearn")
class SklearnBagTreeEngine(Engine):
    """
    Sklearn engine for bagged trees.

    Parameter mapping:
    - trees → n_estimators (number of bootstrap samples)
    - min_n → min_samples_split (in base estimator)
    - cost_complexity → ccp_alpha (in base estimator)
    - tree_depth → max_depth (in base estimator)
    """

    param_map = {
        "trees": "n_estimators",
        "min_n": "min_samples_split",
        "cost_complexity": "ccp_alpha",
        "tree_depth": "max_depth",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit bagged tree model using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors

        Returns:
            Dict containing fitted model and metadata
        """
        from sklearn.ensemble import BaggingRegressor, BaggingClassifier
        from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # Bagged trees don't use intercepts - remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        # Translate parameters
        model_args = self.translate_params(spec.args)

        # OVERFIT-DEFAULT POLICY (frequency-adaptive resolver is the single source
        # of truth — see py_parsnip/utils/default_params.py + ModelSpec.fit()).
        # trees/tree_depth/min_n/cost_complexity are registry-owned: the central
        # resolver fills them at fit time (trees -> 50/100 length-tilted for
        # stable averaging, tree_depth -> moderate cap with null=unlimited on long
        # daily series, min_n -> conservative leaf-split floor, cost_complexity ->
        # tiny alpha only on short series). This engine MUST NOT re-impose the old
        # overfit defaults (n_estimators=25 / min_samples_split=2 / ccp_alpha=0.0).
        # Those hard-coded fallbacks are removed; only a last-resort n_estimators
        # floor is kept so the ensemble is never built with 0 bags on hard failure.
        n_estimators = model_args.pop("n_estimators", None)
        if n_estimators is None:
            # Last-resort only (resolver normally supplies 50/100); not an overfit lever.
            n_estimators = 25

        # Remaining parameters go to base estimator (filter out None values so a
        # None max_depth means "unlimited" via sklearn's own default, not a crash).
        base_estimator_args = {k: v for k, v in model_args.items() if v is not None}

        # Convert integer parameters to int
        n_estimators = max(1, int(n_estimators))
        if "min_samples_split" in base_estimator_args:
            base_estimator_args["min_samples_split"] = max(
                2, int(base_estimator_args["min_samples_split"])
            )
        if "max_depth" in base_estimator_args:
            base_estimator_args["max_depth"] = max(1, int(base_estimator_args["max_depth"]))

        # Determine which sklearn model to use based on mode
        if spec.mode == "regression":
            base_estimator = DecisionTreeRegressor(**base_estimator_args, random_state=42)
            model_class = BaggingRegressor
            # For regression, flatten y if it's a DataFrame
            if isinstance(y, pd.DataFrame):
                if y.shape[1] == 1:
                    y = y.iloc[:, 0]
        elif spec.mode == "classification":
            base_estimator = DecisionTreeClassifier(**base_estimator_args, random_state=42)
            model_class = BaggingClassifier
            # For classification, handle one-hot encoded outcomes
            if isinstance(y, pd.DataFrame):
                if y.shape[1] == 1:
                    # Single column - just flatten
                    y = y.iloc[:, 0]
                else:
                    # Multiple columns - convert from one-hot encoding to class labels
                    class_labels = []
                    for col in y.columns:
                        # Extract class from "varname[class]" format
                        if "[" in col and "]" in col:
                            class_label = col.split("[")[1].split("]")[0]
                        else:
                            class_label = col
                        class_labels.append(class_label)

                    # Convert one-hot to class labels
                    y = pd.Series([class_labels[i] for i in y.values.argmax(axis=1)], index=y.index)
        else:
            raise ValueError(
                f"bag_tree mode must be 'regression' or 'classification', got '{spec.mode}'. "
                "Use .set_mode() to set the mode."
            )

        # Build model arguments
        model_args = {
            "estimator": base_estimator,
            "n_estimators": n_estimators,
        }
        model_args.setdefault("random_state", 42)

        # Large lone fits use every core. Explicit inner_n_jobs still wins.
        # Small fits keep sklearn's one-thread default. An outer parallel_map
        # worker stays on one thread so pools do not nest.
        model_args = self.apply_ensemble_n_jobs(
            model_args, spec, "sklearn", n_rows=int(X.shape[0]), parallel_when_large=True
        )

        # Create bagging model
        model = model_class(**model_args)

        # Pre-check for NaN in predictors
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), step_impute_knn(), "
                "or step_naomit() in a recipe to handle missing values before fitting."
            )

        # Fit model
        model.fit(X, y)

        # Calculate fitted values (in-sample predictions)
        fitted = model.predict(X)

        # Calculate residuals (for regression only)
        if spec.mode == "regression":
            y_array = y.values if isinstance(y, pd.Series) else y
            residuals = y_array - fitted
        else:
            # For classification, residuals not meaningful
            residuals = None

        # Return fitted model and metadata
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "n_estimators": n_estimators,
            "model_class": model_class.__name__,
            "base_estimator": base_estimator.__class__.__name__,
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
        Make predictions using fitted bagged tree model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        # Remove Intercept if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if fit.spec.mode == "regression":
            if type != "numeric" and not wants_interval(type):
                raise ValueError(
                    "For regression, type must be 'numeric' or 'pred_int', got '%s'" % (type,)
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
                # Get probability predictions
                probs = model.predict_proba(X)
                class_names = model.classes_

                # Create DataFrame with probability columns
                prob_df = pd.DataFrame(probs, columns=[f".pred_{cls}" for cls in class_names])
                return prob_df

            else:
                raise ValueError(
                    f"For classification, type must be 'class' or 'prob', got '{type}'"
                )

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Coefficients: Feature importance values from bagged trees
            - Stats: Comprehensive metrics by split + model info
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

        if y_train is not None and fitted is not None:
            if fit.spec.mode == "regression":
                y_train_array = y_train.values if isinstance(y_train, pd.Series) else y_train
                # Create forecast: actuals where they exist, fitted where they don't
                forecast_train = pd.Series(y_train_array).combine_first(pd.Series(fitted)).values

                train_df = pd.DataFrame(
                    {
                        "actuals": y_train_array,
                        "fitted": fitted,
                        "forecast": forecast_train,
                        "residuals": residuals if residuals is not None else y_train_array - fitted,
                        "split": "train",
                    }
                )
            else:
                # Classification: use the canonical ``fitted``/``forecast``/
                # ``residuals`` column names (not ``predicted``) so downstream
                # consumers and the three-DataFrame contract match the other
                # classification-capable engines. ``forecast`` = actuals where
                # present else fitted; residuals are not meaningful for class
                # labels, so they are NaN.
                y_train_array = y_train.values if isinstance(y_train, pd.Series) else y_train
                forecast_train = pd.Series(y_train_array).combine_first(pd.Series(fitted)).values
                train_df = pd.DataFrame(
                    {
                        "actuals": y_train_array,
                        "fitted": fitted,
                        "forecast": forecast_train,
                        "residuals": np.nan,
                        "split": "train",
                    }
                )

            # Add model metadata
            train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # Test data (if evaluated)
        test_data = None
        test_preds = None
        outcome_col = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values

            if fit.spec.mode == "regression":
                test_predictions = test_preds[".pred"].values
                test_residuals = test_actuals - test_predictions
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
            else:
                test_predictions = (
                    test_preds[".pred_class"].values
                    if ".pred_class" in test_preds.columns
                    else test_preds.iloc[:, 0].values
                )
                forecast_test = (
                    pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
                )
                test_df = pd.DataFrame(
                    {
                        "actuals": test_actuals,
                        "fitted": test_predictions,
                        "forecast": forecast_test,
                        "residuals": np.nan,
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
        # 2. COEFFICIENTS DataFrame (Feature Importance)
        # ====================
        # Bagged trees provide feature importance instead of coefficients
        feature_names = fit.fit_data.get("feature_names", [])

        # Get feature importances if available
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            # Calculate average importance from base estimators
            importances = np.zeros(len(feature_names))
            for estimator in model.estimators_:
                if hasattr(estimator, "feature_importances_"):
                    importances += estimator.feature_importances_
            importances /= len(model.estimators_)

        coefficients = pd.DataFrame(
            {
                "variable": feature_names,
                "coefficient": importances,  # Using "coefficient" column for consistency
                "std_error": [np.nan] * len(feature_names),
                "t_stat": [np.nan] * len(feature_names),
                "p_value": [np.nan] * len(feature_names),
                "ci_0.025": [np.nan] * len(feature_names),
                "ci_0.975": [np.nan] * len(feature_names),
                "vif": [np.nan] * len(feature_names),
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

        # Training metrics (regression only)
        if fit.spec.mode == "regression" and y_train is not None and fitted is not None:
            y_train_array = y_train.values if isinstance(y_train, pd.Series) else y_train
            train_metrics = self._calculate_metrics(y_train_array, fitted)

            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Test metrics (regression only, if evaluated)
        if fit.spec.mode == "regression" and "test_predictions" in fit.evaluation_data:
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

        # Residual diagnostics (regression only, on training data)
        if fit.spec.mode == "regression" and residuals is not None and len(residuals) > 0:
            resid_diag = self._calculate_residual_diagnostics(residuals)
            for metric_name, value in resid_diag.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Model-specific information
        n_estimators = fit.fit_data.get("n_estimators", 0)
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {
                    "metric": "model_class",
                    "value": fit.fit_data.get("model_class", ""),
                    "split": "",
                },
                {
                    "metric": "base_estimator",
                    "value": fit.fit_data.get("base_estimator", ""),
                    "split": "",
                },
                {"metric": "n_estimators", "value": n_estimators, "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
                {"metric": "n_features", "value": fit.fit_data.get("n_features", 0), "split": ""},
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

    def _calculate_residual_diagnostics(self, residuals: np.ndarray) -> Dict[str, float]:
        """Calculate residual diagnostic statistics using shared utility."""
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        return calculate_residual_diagnostics(residuals)
