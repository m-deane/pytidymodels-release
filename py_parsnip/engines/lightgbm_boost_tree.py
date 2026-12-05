"""
LightGBM engine for boosted trees

Maps boost_tree to LightGBM's LGBMRegressor:
- trees → n_estimators
- tree_depth → max_depth
- learn_rate → learning_rate
- mtry → colsample_bytree (as fraction)
- min_n → min_data_in_leaf
- loss_reduction → min_split_gain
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
)
from py_parsnip.quantile_mode import levels_for_mode, quantile_mode_frame
from py_parsnip.utils.outcome_labels import as_indexed_series, classification_frame


def lightgbm_safe_names(columns) -> list:
    """LightGBM-safe, unique versions of ``columns``.

    LightGBM refuses feature names holding JSON special characters, which
    formula design columns often contain (``cat[T.hi]``, ``a:b``). Every
    non-word character becomes ``_`` (the same rule as the XGBoost/CatBoost
    engines); a name that then collides with an earlier one gets a ``__<k>``
    suffix so the mapping stays one-to-one.
    """
    from py_parsnip.utils.gradient_boosting_utils import sanitize_feature_names

    safe = []
    seen = set()
    for name in sanitize_feature_names([str(c) for c in columns]):
        candidate, k = name, 2
        while candidate in seen:
            candidate = f"{name}__{k}"
            k += 1
        seen.add(candidate)
        safe.append(candidate)
    return safe


class _NameSafeLGBMMixin:
    """Fit LightGBM on sanitised column names; accept the original names.

    ``fit`` records ``original_feature_names_`` and the original -> safe map,
    renames the training (and ``eval_set``) frames, and every prediction
    method renames a DataFrame carrying the original names the same way, so
    callers (``predict``, SHAP, sensitivity, ``classification_frame``) keep
    using the formula's column names.
    """

    def _pt_rename(self, X):
        mapping = getattr(self, "_pt_name_map", None)
        if not mapping or not isinstance(X, pd.DataFrame):
            return X
        if not any(c in mapping and mapping[c] != c for c in X.columns):
            return X
        return X.rename(columns=mapping)

    def fit(self, X, y, *args, **kwargs):
        if isinstance(X, pd.DataFrame):
            original = list(X.columns)
            safe = lightgbm_safe_names(original)
            self.original_feature_names_ = [str(c) for c in original]
            self._pt_name_map = dict(zip(original, safe))
            X = X.set_axis(safe, axis=1)
            eval_set = kwargs.get("eval_set")
            if eval_set:
                kwargs["eval_set"] = [(self._pt_rename(xv), yv) for xv, yv in eval_set]
        return super().fit(X, y, *args, **kwargs)

    def predict(self, X, *args, **kwargs):
        return super().predict(self._pt_rename(X), *args, **kwargs)

    def predict_proba(self, X, *args, **kwargs):
        return super().predict_proba(self._pt_rename(X), *args, **kwargs)


_NAME_SAFE_CLASSES: Dict[str, Any] = {}


def _name_safe_lgbm(base_name: str):
    """``LGBMRegressor`` / ``LGBMClassifier`` subclass with the name mixin.

    Built lazily (lightgbm is imported only when a fit needs it) and exposed
    as a module attribute through ``__getattr__`` so pickled fits load.
    """
    cls = _NAME_SAFE_CLASSES.get(base_name)
    if cls is None:
        import lightgbm

        base = getattr(lightgbm, base_name)
        name = f"_NameSafe{base_name}"
        cls = type(name, (_NameSafeLGBMMixin, base), {"__module__": __name__})
        cls.__qualname__ = name
        _NAME_SAFE_CLASSES[base_name] = cls
    return cls


def __getattr__(name: str):
    if name in ("_NameSafeLGBMRegressor", "_NameSafeLGBMClassifier"):
        return _name_safe_lgbm(name[len("_NameSafe") :])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@register_engine("boost_tree", "lightgbm")
class LightGBMBoostTreeEngine(Engine):
    """
    LightGBM engine for boosted trees.

    Parameter mapping:
    - trees → n_estimators
    - tree_depth → max_depth
    - learn_rate → learning_rate
    - mtry → colsample_bytree (as fraction of total features)
    - min_n → min_data_in_leaf
    - loss_reduction → min_split_gain
    - sample_size → subsample
    - stop_iter → early_stopping_rounds
    """

    param_map = {
        "trees": "n_estimators",
        "tree_depth": "max_depth",
        "learn_rate": "learning_rate",
        "mtry": "colsample_bytree",
        "min_n": "min_data_in_leaf",
        "loss_reduction": "min_split_gain",
        "sample_size": "subsample",
        "stop_iter": "early_stopping_rounds",
        "reg_alpha": "reg_alpha",
        "reg_lambda": "reg_lambda",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit boosted tree model using LightGBM.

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
        # Name-safe subclasses: formula design columns such as ``cat[T.hi]`` or
        # ``a:b`` are renamed for LightGBM and mapped back on prediction.
        if classification:
            LGBMModel = _name_safe_lgbm("LGBMClassifier")
        else:
            LGBMModel = _name_safe_lgbm("LGBMRegressor")

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes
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

        # Map parameters
        if "trees" in args:
            model_args["n_estimators"] = int(args["trees"])
        if "tree_depth" in args:
            model_args["max_depth"] = int(args["tree_depth"])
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
                        f"boost_tree(engine='lightgbm'): mtry={mtry!r} was given as an "
                        "integer count of predictors to sample, but the resolved "
                        "predictor matrix has zero columns, so a sampling fraction "
                        "cannot be computed. Check the formula/recipe for predictors "
                        "(e.g. a formula like 'y ~ 0', or a feature-selection step "
                        "that eliminated every column)."
                    )
                model_args["colsample_bytree"] = min(int(mtry) / n_features, 1.0)
            else:
                # Already a fraction
                model_args["colsample_bytree"] = mtry
        if "min_n" in args:
            model_args["min_data_in_leaf"] = int(args["min_n"])
        if "loss_reduction" in args:
            model_args["min_split_gain"] = args["loss_reduction"]
        if "sample_size" in args:
            model_args["subsample"] = args["sample_size"]
            # LightGBM requires subsample_freq when subsample < 1.0
            if args["sample_size"] < 1.0:
                model_args["subsample_freq"] = 1
        if "reg_alpha" in args:
            model_args["reg_alpha"] = args["reg_alpha"]
        if "reg_lambda" in args:
            model_args["reg_lambda"] = args["reg_lambda"]

        # Handle early stopping (BOOST-C2: fixed dead code path; BOOST-S1: removed redundant overwrite)
        eval_set = None
        fit_params = {}
        if "stop_iter" in args:
            # For early stopping, we need a validation set
            # Use last 20% of training data as validation
            split_idx = int(0.8 * len(X))
            # BOOST-C2: an 80/20 split on a tiny dataset (e.g. len(X) == 1) can
            # produce an empty train (or validation) split. LightGBM does not
            # reliably raise on an empty training set -- surface this as a
            # clear error instead of silently fitting on zero rows.
            if split_idx <= 0 or split_idx >= len(X):
                raise ValueError(
                    f"LightGBM early stopping (stop_iter={args['stop_iter']}) requires a "
                    f"non-empty training split AND a non-empty validation split from an "
                    f"80/20 chronological split, but the training data only has "
                    f"{len(X)} row(s) after preprocessing (needs at least 2 rows). "
                    "Provide more data, or unset stop_iter for datasets this small "
                    "(e.g. undersized panel groups under Workflow.fit_nested())."
                )
            X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]  # type: ignore[union-attr]
            eval_set = [(X_val, y_val)]
            fit_params["eval_set"] = eval_set
        else:
            X_train, y_train = X, y

        # Set random state for reproducibility (BOOST-C1: configurable via seed arg)
        model_args["random_state"] = int(args.get("seed", 42))
        # Suppress warnings
        model_args["verbose"] = -1

        # Explicit inner_n_jobs wins. Inside an outer worker, clamp to one
        # thread (LightGBM ``num_threads``). A lone fit keeps LightGBM's default.
        model_args = self.apply_ensemble_n_jobs(
            model_args, spec, "lightgbm", n_rows=int(getattr(X, "shape", [0])[0])
        )
        model_args = assign_monotone_constraints(model_args, spec, X.columns, "lightgbm")

        # Handle quantile regression
        quantile_val = args.get("quantile")
        quantiles_val = args.get("quantiles")
        mode_levels = levels_for_mode(spec)
        if mode_levels is not None:
            quantiles_val = mode_levels
        if classification and (quantile_val is not None or quantiles_val is not None):
            raise ValueError(
                "boost_tree(engine='lightgbm') quantile arguments require mode='regression'."
            )

        def _fit_lgbm(m_args, X_tr, y_tr, f_params):
            """Helper to fit a single LightGBM model with early stopping handling."""
            m = LGBMModel(**m_args)
            if "stop_iter" in args:
                try:
                    from lightgbm import early_stopping

                    f_params_copy = {**f_params}
                    f_params_copy["callbacks"] = [
                        early_stopping(stopping_rounds=int(args["stop_iter"]), verbose=False)
                    ]
                    m.fit(X_tr, y_tr, **f_params_copy)
                except (ImportError, TypeError):
                    # Fallback: pass eval_set explicitly so early stopping actually works (BOOST-C2)
                    m.fit(  # type: ignore[call-arg]
                        X_tr,
                        y_tr,
                        eval_set=eval_set,
                        early_stopping_rounds=int(args["stop_iter"]),
                        verbose=False,
                    )
            else:
                m.fit(X_tr, y_tr, **f_params)
            return m

        if quantiles_val is not None:
            # Multi-quantile: fit separate models per quantile
            models = {}
            for q in quantiles_val:
                q_args = {**model_args}
                q_args["objective"] = "quantile"  # type: ignore[assignment]
                q_args["alpha"] = q
                q_model = _fit_lgbm(q_args, X_train, y_train, fit_params)
                models[q] = q_model

            # Use median model for fitted values
            median_q = min(quantiles_val, key=lambda q: abs(q - 0.5))
            model = models[median_q]
            fitted = model.predict(X)
            residuals = (y.values if isinstance(y, pd.Series) else y) - fitted

            return {
                "model": model,
                "quantile_models": models,
                "quantiles": quantiles_val,
                "quantile_column_style": "level" if mode_levels is not None else "alpha",
                "n_features": X.shape[1],
                "n_obs": X.shape[0],
                "model_class": "LGBMRegressor",
                "X_train": X,
                "y_train": y,
                "fitted": fitted,
                "residuals": residuals,
                "original_training_data": original_training_data,
            }

        if quantile_val is not None:
            # Single quantile regression
            model_args["objective"] = "quantile"  # type: ignore[assignment]
            model_args["alpha"] = quantile_val

        # Create and fit model
        model = _fit_lgbm(model_args, X_train, y_train, fit_params)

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
            "model_class": "LGBMClassifier" if classification else "LGBMRegressor",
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
        Make predictions using fitted LightGBM model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type ("numeric" for regression)

        Returns:
            DataFrame with predictions. For multi-quantile models,
            returns .pred (median), .pred_lower, .pred_upper.
        """
        X = drop_intercept_for_monotone(molded.predictors, fit.spec)

        if fit.spec.mode == "classification":
            return classification_frame(fit.fit_data["model"], X, type, "boost_tree")

        if type not in ("numeric", "quantile"):
            raise ValueError(f"boost_tree only supports type='numeric' or 'quantile', got '{type}'")

        # Handle multi-quantile predictions
        quantile_models = fit.fit_data.get("quantile_models")
        if quantile_models is not None:
            from py_parsnip.engines.base_ts_engine import _alpha_to_col_name

            if fit.fit_data.get("quantile_column_style") == "level":
                level_preds = {q: quantile_models[q].predict(X) for q in fit.fit_data["quantiles"]}
                return quantile_mode_frame(level_preds)

            quantiles = fit.fit_data["quantiles"]
            sorted_q = sorted(quantiles)

            preds = {}
            for q in sorted_q:
                preds[q] = quantile_models[q].predict(X)

            # F-084 fix: prevent quantile crossing. Independent per-quantile
            # boosters can produce non-monotone predictions, so .pred_lower could
            # exceed .pred_upper (an inverted interval). Stack the predictions in
            # ascending quantile-level order and enforce monotonic non-decreasing
            # values by sorting each row along the quantile axis (a cumulative max
            # would bias upper quantiles upward), then write the sorted values back.
            # Single-quantile predictions are left unchanged (no crossing possible).
            if len(sorted_q) >= 2:
                stacked = np.column_stack([preds[q] for q in sorted_q])
                stacked = np.sort(stacked, axis=1)
                for i, q in enumerate(sorted_q):
                    preds[q] = stacked[:, i]

            median_q = min(sorted_q, key=lambda q: abs(q - 0.5))
            result = pd.DataFrame({".pred": preds[median_q]})

            if len(sorted_q) >= 2:
                result[".pred_lower"] = preds[sorted_q[0]]
                result[".pred_upper"] = preds[sorted_q[-1]]

            # Add all quantile predictions with standardized column names
            for q in sorted_q:
                result[_alpha_to_col_name(q)] = preds[q]

            return result

        if type == "quantile":  # type: ignore[comparison-overlap]
            raise ValueError(
                "type='quantile' requires the model to be fitted with quantiles. "
                "Use boost_tree(quantiles=[0.1, 0.5, 0.9]) when specifying the model."
            )

        # Standard single-model prediction
        model = fit.fit_data["model"]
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
            # model.n_estimators mirrors the *requested* boosting rounds (the
            # constructor arg), not the actual trees the fitted booster holds.
            # Early stopping (stop_iter) can halt training well short of that
            # request, so read the true count off the fitted booster instead.
            if hasattr(model, "booster_") and model.booster_ is not None:
                return model.booster_.num_trees()
            return model.n_estimators if hasattr(model, "n_estimators") else 0

        return extract_outputs_gradient_boosting(fit, get_importance, get_n_trees)
