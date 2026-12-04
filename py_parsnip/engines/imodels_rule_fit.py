"""
imodels engine for RuleFit

Maps rule_fit to imodels' RuleFitRegressor/RuleFitClassifier
"""

from typing import Dict, Any, Literal, Optional
import warnings
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.outcome_labels import collapse_outcome

_XRF_ONLY_ARGS = frozenset(
    {"trees", "learn_rate", "min_n", "loss_reduction", "sample_size", "mtry"}
)


@register_engine("rule_fit", "imodels")
class ImodelsRuleFitEngine(Engine):
    """
    imodels engine for RuleFit.

    Parameter mapping:
    - max_rules → max_rules
    - tree_depth → tree_size
    - penalty → alpha
    - tree_generator → tree_generator
    """

    param_map = {
        "max_rules": "max_rules",
        "tree_depth": "tree_size",
        "penalty": "alpha",
        "tree_generator": "tree_generator",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit RuleFit model using imodels.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Original training data (optional)

        Returns:
            Dict containing fitted model and metadata
        """
        from imodels import RuleFitRegressor, RuleFitClassifier

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # Remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        # Flatten y. For classification, a factor/string outcome is one-hot
        # encoded by mold() into one column per level; collapse it back to labels.
        if spec.mode == "classification":
            y = collapse_outcome(y)
        elif isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        xrf_only = sorted(set(spec.args) & _XRF_ONLY_ARGS)
        if xrf_only:
            raise ValueError(
                f"rule_fit argument(s) {xrf_only} are only supported by the XGBoost rule "
                "generator; use rule_fit(..., engine='xrf'). The imodels engine does not "
                "implement them."
            )

        # Translate parameters
        model_args = self.translate_params(spec.args)

        # Convert tree_generator string → actual sklearn estimator (imodels requires object, not string)
        if "tree_generator" in model_args:
            tg = model_args["tree_generator"]
            if isinstance(tg, str) or tg is None:
                from sklearn.ensemble import (
                    GradientBoostingRegressor,
                    GradientBoostingClassifier,
                    RandomForestRegressor,
                    RandomForestClassifier,
                )

                is_regressor = spec.mode == "regression"
                if tg in (None, "", "none", "gradient_boosting", "gbm", "xgboost"):
                    model_args["tree_generator"] = (
                        GradientBoostingRegressor(n_estimators=50, random_state=42)
                        if is_regressor
                        else GradientBoostingClassifier(n_estimators=50, random_state=42)
                    )
                elif tg in ("random_forest", "rf"):
                    model_args["tree_generator"] = (
                        RandomForestRegressor(n_estimators=100, random_state=42)
                        if is_regressor
                        else RandomForestClassifier(n_estimators=100, random_state=42)
                    )
                else:
                    # Unknown string — remove and let imodels use its default
                    del model_args["tree_generator"]

        # Cast integer params for defense-in-depth (tuning grid may produce floats)
        if "max_rules" in model_args:
            model_args["max_rules"] = int(model_args["max_rules"])
        if "tree_size" in model_args:
            model_args["tree_size"] = int(model_args["tree_size"])

        # Set defaults if not provided
        if "max_rules" not in model_args:
            model_args["max_rules"] = 10
        if "tree_size" not in model_args:
            model_args["tree_size"] = 3
        # imodels: an explicit alpha OVERRIDES max_rules. Only pass alpha when the
        # user set `penalty`; otherwise imodels picks the regularization on the
        # lasso path that yields at most `max_rules` terms.
        if "alpha" in model_args:
            if model_args["alpha"] is None:
                del model_args["alpha"]
            elif spec.mode == "classification" and model_args["alpha"] == 0.0:
                # alpha=0.0 causes division by zero in imodels' classifier path
                model_args["alpha"] = 1e-10

        # Add random_state for reproducibility
        model_args["random_state"] = 42

        # Create model based on mode
        if spec.mode == "regression":
            model = RuleFitRegressor(**model_args)
        elif spec.mode == "classification":
            model = RuleFitClassifier(**model_args)
        else:
            raise ValueError(
                f"Unsupported mode '{spec.mode}' for rule_fit. Use 'regression' or 'classification'."
            )

        # Fit model — pass DataFrame (not .values) so imodels uses column names in rules
        y_fit = y.values if isinstance(y, pd.Series) else np.asarray(y)
        model.fit(X, y_fit)

        # Calculate fitted values (in-sample predictions)
        if spec.mode == "regression":
            fitted = model.predict(X)
        else:  # classification
            fitted = model.predict(X)

        # Calculate residuals (for regression)
        if spec.mode == "regression":
            y_values = y.values if isinstance(y, pd.Series) else y
            residuals = y_values - fitted
        else:
            residuals = None  # Not applicable for classification

        # Return fitted model and metadata
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "RuleFitRegressor" if spec.mode == "regression" else "RuleFitClassifier",
            "feature_names": list(X.columns),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "original_training_data": original_training_data,
            "mode": spec.mode,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions using fitted imodels model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type ("numeric" for regression, "class" or "prob" for classification)

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        mode = fit.fit_data["mode"]
        X = molded.predictors

        # Remove Intercept column if present
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        # Make predictions based on type
        if type == "numeric":
            if mode != "regression":
                raise ValueError(
                    f"type='numeric' only valid for regression models, got mode='{mode}'"
                )
            predictions = model.predict(X)
            return pd.DataFrame({".pred": predictions})

        elif type == "class":
            if mode != "classification":
                raise ValueError(
                    f"type='class' only valid for classification models, got mode='{mode}'"
                )
            predictions = model.predict(X)
            return pd.DataFrame({".pred_class": predictions})

        elif type == "prob":
            if mode != "classification":
                raise ValueError(
                    f"type='prob' only valid for classification models, got mode='{mode}'"
                )
            probs = model.predict_proba(X)
            # Create DataFrame with probability columns for each class
            classes = model.classes_
            # Convert classes to int if they're floats (e.g., 0.0 -> 0)
            classes_str = [
                (
                    str(int(cls))
                    if isinstance(cls, (float, np.floating)) and cls == int(cls)
                    else str(cls)
                )
                for cls in classes
            ]
            prob_cols = {f".pred_{cls}": probs[:, i] for i, cls in enumerate(classes_str)}
            return pd.DataFrame(prob_cols)

        elif type == "conf_int":
            raise ValueError("rule_fit does not support confidence intervals")

        else:
            raise ValueError(f"Invalid prediction type: '{type}'")

    def _calculate_metrics(  # type: ignore[override]
        self, actuals: np.ndarray, predictions: np.ndarray, mode: str
    ) -> Dict[str, float]:
        """Calculate performance metrics based on mode using centralized utility."""
        from py_parsnip.utils.metrics_utils import (
            calculate_engine_metrics,
            calculate_classification_metrics,
        )

        if mode == "regression":
            return calculate_engine_metrics(actuals, predictions)
        else:  # classification
            return calculate_classification_metrics(actuals, predictions)

    def _extract_rules(self, model) -> pd.DataFrame:
        """
        Extract linear terms and rules with their fitted coefficients.

        imodels' RuleFit stores the lasso coefficients in ``model.coef`` (linear
        terms first, then one per rule in ``model.rules_``); there is no
        ``coef_`` attribute. ``model._get_rules()`` assembles them (linear
        coefficients rescaled to the original feature scale) together with
        support and importance.

        Returns:
            DataFrame with columns rule, term_type, coefficient, support, importance
        """
        try:
            if not hasattr(model, "coef") or not hasattr(model, "rules_"):
                return pd.DataFrame()
            rules = model._get_rules(exclude_zero_coef=False)
            if rules is None or len(rules) == 0:
                return pd.DataFrame()
            return pd.DataFrame(
                {
                    "rule": rules["rule"].astype(str).values,
                    "term_type": rules["type"].values,
                    "coefficient": rules["coef"].astype(float).values,
                    "support": rules["support"].astype(float).values,
                    "importance": rules["importance"].astype(float).values,
                }
            )
        except (ValueError, AttributeError, IndexError, TypeError, KeyError) as e:
            warnings.warn(
                f"Rule extraction failed: {type(e).__name__}: {e}. "
                "Coefficients will fall back to feature importances.",
                RuntimeWarning,
                stacklevel=2,
            )
            return pd.DataFrame()

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output for RuleFit.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level (actuals, fitted, forecast, residuals, split)
            - Coefficients: Extracted rules with coefficients and importance
            - Stats: Model-level metrics by split (RMSE, MAE, R-squared, rule count, etc.)
        """
        model = fit.fit_data["model"]
        mode = fit.fit_data["mode"]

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

            # Add residuals (regression only)
            if mode == "regression" and residuals is not None:
                train_df["residuals"] = residuals
            elif mode == "regression":
                train_df["residuals"] = y_train_values - fitted_values

            outputs_list.append(train_df)

        # Test data (if evaluated via fit.evaluate())
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values

            # Get predictions based on mode
            if mode == "regression":
                test_predictions = test_preds[".pred"].values
            else:  # classification
                test_predictions = test_preds[".pred_class"].values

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

            # Add residuals (regression only)
            if mode == "regression":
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
        # 2. COEFFICIENTS DataFrame (Rules and their coefficients)
        # ====================
        # Extract rules from the model
        rules_df = self._extract_rules(model)

        if not rules_df.empty:
            coefficients = rules_df.copy()
            # Add standard columns
            coefficients["std_error"] = np.nan
            coefficients["t_stat"] = np.nan
            coefficients["p_value"] = np.nan
            coefficients["ci_0.025"] = np.nan
            coefficients["ci_0.975"] = np.nan
            coefficients["vif"] = np.nan
            coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            coefficients["group"] = "global"

            # Rename 'rule' to 'variable' for consistency
            coefficients = coefficients.rename(columns={"rule": "variable"})

            # Reorder columns to match standard format
            cols = [
                "variable",
                "term_type",
                "coefficient",
                "support",
                "importance",
                "std_error",
                "t_stat",
                "p_value",
                "ci_0.025",
                "ci_0.975",
                "vif",
                "model",
                "model_group_name",
                "group",
            ]
            coefficients = coefficients[cols]
        else:
            # Fallback: use feature importances
            feature_names = fit.fit_data.get("feature_names", [])
            feature_importances = (
                model.feature_importances_
                if hasattr(model, "feature_importances_")
                else np.zeros(len(feature_names))
            )

            coefficients = pd.DataFrame(
                {
                    "variable": feature_names,
                    "term_type": "feature_importance",
                    "coefficient": feature_importances,
                    "support": np.nan,
                    "importance": feature_importances,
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
            train_metrics = self._calculate_metrics(y_train_values, fitted_values, mode)

            # Calculate adjusted R-squared (regression only)
            if mode == "regression":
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
            # Re-extract from evaluation_data to avoid variable scope issues
            test_data_stats = fit.evaluation_data["test_data"]
            test_preds_stats = fit.evaluation_data["test_predictions"]
            outcome_col_stats = fit.evaluation_data["outcome_col"]

            test_actuals = test_data_stats[outcome_col_stats].values

            if mode == "regression":
                test_forecast = test_preds_stats[".pred"].values
            else:
                test_forecast = test_preds_stats[".pred_class"].values

            test_metrics = self._calculate_metrics(test_actuals, test_forecast, mode)

            # Adjusted R-squared for test (regression only)
            if mode == "regression":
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

        # Model information
        blueprint = fit.blueprint
        n_rules = len(model.rules_) if hasattr(model, "rules_") and model.rules_ is not None else 0
        n_nonzero_terms = int(rules_df["coefficient"].ne(0).sum()) if not rules_df.empty else np.nan

        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.formula if hasattr(blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "mode", "value": mode, "split": ""},
                {"metric": "n_rules", "value": n_rules, "split": ""},
                {"metric": "n_nonzero_terms", "value": n_nonzero_terms, "split": ""},
                {
                    "metric": "max_rules",
                    "value": model.max_rules if hasattr(model, "max_rules") else np.nan,
                    "split": "",
                },
                {
                    "metric": "tree_size",
                    "value": model.tree_size if hasattr(model, "tree_size") else np.nan,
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
