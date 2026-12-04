"""
CatBoost engine for boosted trees

Maps boost_tree to CatBoost's CatBoostRegressor:
- trees → n_estimators (iterations)
- tree_depth → max_depth (depth)
- learn_rate → learning_rate
- mtry → max_features (rsm)
- min_n → min_data_in_leaf
- loss_reduction → not directly supported (ignored)
- sample_size → subsample
- stop_iter → early_stopping_rounds
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.gradient_boosting_utils import (
    assign_monotone_constraints,
    drop_intercept_for_monotone,
    sanitize_feature_names,
)
from py_parsnip.quantile_mode import levels_for_mode, quantile_mode_frame
from py_parsnip.utils.outcome_labels import as_indexed_series, classification_frame


@register_engine("boost_tree", "catboost")
class CatBoostBoostTreeEngine(Engine):
    """
    CatBoost engine for boosted trees.

    Parameter mapping:
    - trees → iterations (n_estimators)
    - tree_depth → depth (max_depth)
    - learn_rate → learning_rate
    - mtry → rsm (as fraction of total features)
    - min_n → min_data_in_leaf
    - loss_reduction → not supported (ignored)
    - sample_size → subsample
    - stop_iter → early_stopping_rounds
    """

    param_map = {
        "trees": "iterations",
        "tree_depth": "depth",
        "learn_rate": "learning_rate",
        "mtry": "rsm",
        "min_n": "min_data_in_leaf",
        "sample_size": "subsample",
        "stop_iter": "early_stopping_rounds",
        "reg_lambda": "l2_leaf_reg",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit boosted tree model using CatBoost.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Original training DataFrame (optional, for date column extraction)

        Returns:
            Dict containing fitted model and metadata

        Note:
            When ``stop_iter`` is set, the training data is automatically split
            80/20 (chronologically) to create a validation set for early stopping.
            The model is trained on the first 80% and validated on the last 20%.
            Fitted values and residuals are still computed on the full training set.
        """
        classification = spec.mode == "classification"
        if classification:
            from catboost import CatBoostClassifier as CatModel
        else:
            from catboost import CatBoostRegressor as CatModel

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # Sanitize feature names (BOOST-S3: same as XGBoost)
        X = X.copy()
        X.columns = sanitize_feature_names(X.columns.tolist())
        X = drop_intercept_for_monotone(X, spec)

        if classification:
            y = as_indexed_series(y, X.index)
        elif isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]

        # BOOST-W2: NaN safety net
        y_series = y if isinstance(y, pd.Series) else pd.Series(y)
        if y_series.isna().any():
            raise ValueError(
                f"Target variable contains {y_series.isna().sum()} NaN values. "
                "Use step_naomit() in a recipe, or set drop_na_target=True in "
                "initial_time_split() to remove NaN targets before fitting."
            )

        # Build model arguments
        model_args = {}
        args = spec.args

        # FIX-6 (F-075): CatBoost quantile regression is not implemented here; refuse
        # rather than silently returning the conditional mean mislabeled as a quantile.
        if args.get("quantile") is not None or args.get("quantiles") is not None:
            raise ValueError(
                "boost_tree(engine='catboost') does not support quantile regression. "
                "Use engine='xgboost' or engine='lightgbm' for quantile forecasts."
            )
        if classification and (
            args.get("reg_alpha") is not None or args.get("loss_reduction") is not None
        ):
            warnings.warn(
                "boost_tree(engine='catboost') ignores reg_alpha and loss_reduction.",
                UserWarning,
                stacklevel=2,
            )

        # Map parameters
        if "trees" in args:
            model_args["iterations"] = int(args["trees"])
        if "tree_depth" in args:
            model_args["depth"] = int(args["tree_depth"])
        if "learn_rate" in args:
            model_args["learning_rate"] = args["learn_rate"]
        if "mtry" in args:
            # Convert to fraction if needed
            mtry = args["mtry"]
            n_features = X.shape[1]
            if mtry > 1:
                # Assume it's an integer count, convert to fraction
                if n_features == 0:
                    raise ValueError(
                        f"boost_tree(engine='catboost'): mtry={mtry!r} was given as an "
                        "integer count of predictors to sample, but the resolved "
                        "predictor matrix has zero columns, so a sampling fraction "
                        "cannot be computed. Check the formula/recipe for predictors "
                        "(e.g. a formula like 'y ~ 0', or a feature-selection step "
                        "that eliminated every column)."
                    )
                model_args["rsm"] = min(int(mtry) / n_features, 1.0)
            else:
                # Already a fraction
                model_args["rsm"] = mtry
        if "min_n" in args:
            model_args["min_data_in_leaf"] = int(args["min_n"])
        if "sample_size" in args:
            model_args["subsample"] = args["sample_size"]
        if "reg_lambda" in args:
            model_args["l2_leaf_reg"] = args["reg_lambda"]

        # Handle early stopping
        eval_set = None
        fit_params = {}
        if "stop_iter" in args:
            model_args["early_stopping_rounds"] = int(args["stop_iter"])
            # For early stopping, we need a validation set
            # Use last 20% of training data as validation
            split_idx = int(0.8 * len(X))
            X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]  # type: ignore[union-attr]
            fit_params["eval_set"] = [(X_val, y_val)]
        else:
            X_train, y_train = X, y

        # Set random state for reproducibility (BOOST-C1: configurable via seed arg)
        model_args["random_state"] = int(args.get("seed", 42))
        # Suppress logging
        model_args["verbose"] = False

        # Explicit inner_n_jobs wins. Inside an outer worker, clamp to one
        # thread (CatBoost ``thread_count``). A lone fit keeps CatBoost's default.
        model_args = self.apply_ensemble_n_jobs(
            model_args, spec, "catboost", n_rows=int(getattr(X, "shape", [0])[0])
        )
        model_args = assign_monotone_constraints(model_args, spec, X.columns, "catboost")

        mode_levels = levels_for_mode(spec)
        if mode_levels is not None:
            models = {}
            for level in mode_levels:
                level_args = dict(model_args)
                level_args["loss_function"] = "Quantile:alpha={}".format(level)  # type: ignore[assignment]
                level_model = CatModel(**level_args)
                level_model.fit(X_train, y_train, **fit_params)
                models[level] = level_model
            median_level = min(mode_levels, key=lambda level: abs(level - 0.5))
            model = models[median_level]
            fitted = np.asarray(model.predict(X)).ravel()
            residuals = (y.values if isinstance(y, pd.Series) else np.asarray(y)) - fitted
            return {
                "model": model,
                "quantile_models": models,
                "quantiles": list(mode_levels),
                "quantile_column_style": "level",
                "n_features": X.shape[1],
                "n_obs": X.shape[0],
                "model_class": "CatBoostRegressor",
                "X_train": X,
                "y_train": y,
                "fitted": fitted,
                "residuals": residuals,
                "original_training_data": original_training_data,
            }

        # Create and fit model
        model = CatModel(**model_args)
        model.fit(X_train, y_train, **fit_params)

        # Calculate fitted values and residuals on full training data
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
            "model_class": "CatBoostClassifier" if classification else "CatBoostRegressor",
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
        Make predictions using fitted CatBoost model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type ("numeric" for regression)

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        # Sanitize feature names to match training (BOOST-S3)
        X = X.copy()
        X.columns = sanitize_feature_names(X.columns.tolist())
        X = drop_intercept_for_monotone(X, fit.spec)

        if fit.fit_data.get("quantile_column_style") == "level":
            level_preds = {
                level: fit.fit_data["quantile_models"][level].predict(X)
                for level in fit.fit_data["quantiles"]
            }
            return quantile_mode_frame(level_preds)

        if fit.spec.mode == "classification":
            return classification_frame(model, X, type, "boost_tree")
        if type != "numeric":
            raise ValueError(f"boost_tree only supports type='numeric', got '{type}'")

        # Make predictions
        predictions = model.predict(X)

        # Return as DataFrame with standard column name
        return pd.DataFrame({".pred": predictions})

    def _calculate_metrics(self, actuals: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
        """Calculate performance metrics using centralized utility."""
        from py_parsnip.utils.metrics_utils import calculate_engine_metrics

        return calculate_engine_metrics(actuals, predictions, include_durbin_watson=True)

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, feature_importance, stats)
        """
        from py_parsnip.utils.gradient_boosting_utils import extract_outputs_gradient_boosting

        def get_importance(model):
            feature_names = list(fit.blueprint.column_order)
            if hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
                if len(imp) != len(feature_names):
                    warnings.warn(
                        f"Feature importance length ({len(imp)}) does not match "
                        f"feature names ({len(feature_names)}). Using zero importances.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return [0.0] * len(feature_names)
                return imp
            return [0.0] * len(feature_names)

        def get_n_trees(model):
            return model.tree_count_ if hasattr(model, "tree_count_") else 0

        return extract_outputs_gradient_boosting(fit, get_importance, get_n_trees)
