"""
Sklearn Wrapper: Auto-generate py-parsnip engines from sklearn-compatible estimators.

This module provides `create_sklearn_engine()` which takes any sklearn-compatible
estimator class and generates a fully functional py-parsnip Engine with fit(),
predict(), and extract_outputs() methods. This drastically reduces the boilerplate
needed to integrate new sklearn models.

Example:
    >>> from py_parsnip.engines.sklearn_wrapper import create_sklearn_engine
    >>> from sklearn.ensemble import GradientBoostingRegressor
    >>>
    >>> GBREngine = create_sklearn_engine(
    ...     GradientBoostingRegressor,
    ...     name="sklearn_gbr",
    ...     mode="regression",
    ...     default_params={"n_estimators": 100}
    ... )
"""

from typing import Dict, Any, Literal, Optional, Type
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine, ENGINE_REGISTRY
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


def create_sklearn_engine(
    model_class,
    name: str,
    mode: Literal["regression", "classification"] = "regression",
    default_params: Optional[Dict[str, Any]] = None,
    param_map: Optional[Dict[str, str]] = None,
    model_type: Optional[str] = None,
) -> Type[Engine]:
    """
    Create a py-parsnip engine from any sklearn-compatible estimator class.

    Auto-generates an Engine subclass with fit(), predict(), and extract_outputs()
    that follows the standard three-DataFrame output pattern.

    Args:
        model_class: Any class with fit(X, y) and predict(X) methods (sklearn API).
        name: Engine name for registration (e.g., "sklearn_gbr").
        mode: "regression" or "classification". Determines prediction and metric types.
        default_params: Default parameters passed to the estimator constructor.
            User-supplied args from ModelSpec override these.
        param_map: Optional mapping from tidymodels parameter names to estimator
            parameter names. E.g., {"trees": "n_estimators"}.
        model_type: Model type for registration. If None, uses ``name`` as both
            the model type and engine name. If provided, the engine is registered
            as ``(model_type, name)`` in the registry.

    Returns:
        The generated Engine subclass (already registered in ENGINE_REGISTRY).

    Raises:
        ValueError: If name is empty, mode is invalid, or the model_class lacks
            fit/predict methods.
        RuntimeError: If an engine with the same (model_type, name) is already
            registered.

    Example:
        >>> from sklearn.ensemble import GradientBoostingRegressor
        >>> GBREngine = create_sklearn_engine(
        ...     GradientBoostingRegressor,
        ...     name="sklearn_gbr",
        ...     mode="regression",
        ...     default_params={"n_estimators": 100, "random_state": 42}
        ... )
        >>> # Now usable via ModelSpec:
        >>> spec = ModelSpec(model_type="sklearn_gbr", engine="sklearn_gbr", mode="regression")
    """
    # Validate inputs
    if not name or not isinstance(name, str):
        raise ValueError("Engine name must be a non-empty string.")
    if mode not in ("regression", "classification"):
        raise ValueError(f"mode must be 'regression' or 'classification', got '{mode}'.")
    if not hasattr(model_class, "fit") or not callable(getattr(model_class, "fit")):
        raise ValueError(
            f"{model_class.__name__} must have a fit() method to be used as an engine."
        )
    if not hasattr(model_class, "predict") or not callable(getattr(model_class, "predict")):
        raise ValueError(
            f"{model_class.__name__} must have a predict() method to be used as an engine."
        )

    effective_model_type = model_type if model_type is not None else name
    registry_key = (effective_model_type, name)
    if registry_key in ENGINE_REGISTRY:
        raise RuntimeError(
            f"Engine already registered for (model_type='{effective_model_type}', "
            f"engine='{name}'). Choose a different name."
        )

    _default_params = dict(default_params) if default_params else {}
    _param_map = dict(param_map) if param_map else {}
    _mode = mode
    _model_class = model_class
    _name = name

    class _WrappedSklearnEngine(Engine):
        """Auto-generated engine wrapping an sklearn-compatible estimator."""

        param_map = _param_map

        def fit(
            self,
            spec: ModelSpec,
            molded: MoldedData,
            original_training_data: Optional[pd.DataFrame] = None,
        ) -> Dict[str, Any]:
            X = molded.predictors
            y = molded.outcomes

            # Remove intercept column if present (sklearn handles intercept internally)
            if isinstance(X, pd.DataFrame):
                for col in ("Intercept", "const", "intercept"):
                    if col in X.columns:
                        X = X.drop(columns=[col])
                        break

            # Flatten y if single-column DataFrame
            if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
                y = y.iloc[:, 0]

            # Build model arguments: defaults < spec.args (translated)
            model_args = dict(_default_params)
            translated = self.translate_params(dict(spec.args))
            model_args.update(translated)

            # Apply inner_n_jobs if the estimator accepts n_jobs
            model_args = self.apply_inner_n_jobs(model_args, spec, _name)

            # Create and fit
            model = _model_class(**model_args)
            model.fit(X, y)

            # Fitted values and residuals
            fitted = model.predict(X)
            y_array = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)
            if _mode == "regression":
                residuals = y_array - fitted
            else:
                residuals = None

            return {
                "model": model,
                "n_features": X.shape[1],
                "n_obs": X.shape[0],
                "model_class": _model_class.__name__,
                "feature_names": list(X.columns) if isinstance(X, pd.DataFrame) else [],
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
            model = fit.fit_data["model"]
            X = molded.predictors

            # Remove intercept column
            if isinstance(X, pd.DataFrame):
                for col in ("Intercept", "const", "intercept"):
                    if col in X.columns:
                        X = X.drop(columns=[col])
                        break

            if _mode == "regression":
                if type != "numeric":
                    raise ValueError(
                        f"{_name} in regression mode only supports type='numeric', got '{type}'"
                    )
                predictions = model.predict(X)
                return pd.DataFrame({".pred": predictions})

            else:  # classification
                if type == "class":
                    predictions = model.predict(X)
                    return pd.DataFrame({".pred_class": predictions})
                elif type == "prob":
                    if not hasattr(model, "predict_proba"):
                        raise ValueError(
                            f"{_model_class.__name__} does not support predict_proba()."
                        )
                    probs = model.predict_proba(X)
                    class_names = model.classes_
                    return pd.DataFrame(
                        probs,
                        columns=[f".pred_{cls}" for cls in class_names],
                    )
                elif type == "numeric":
                    # Some classifiers support numeric predictions (decision functions)
                    predictions = model.predict(X)
                    return pd.DataFrame({".pred": predictions})
                else:
                    raise ValueError(
                        f"{_name} in classification mode supports type='class', 'prob', "
                        f"or 'numeric', got '{type}'"
                    )

        def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            model = fit.fit_data["model"]

            # --- 1. OUTPUTS DataFrame ---
            outputs_list = []

            y_train = fit.fit_data.get("y_train")
            fitted = fit.fit_data.get("fitted")
            residuals = fit.fit_data.get("residuals")

            if y_train is not None and fitted is not None:
                y_vals = y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
                fitted_vals = np.asarray(fitted)
                forecast_train = pd.Series(y_vals).combine_first(pd.Series(fitted_vals)).values

                train_df = pd.DataFrame(
                    {
                        "actuals": y_vals,
                        "fitted": fitted_vals,
                        "forecast": forecast_train,
                        "residuals": residuals if residuals is not None else y_vals - fitted_vals,
                        "split": "train",
                        "model": fit.model_name if fit.model_name else fit.spec.model_type,
                        "model_group_name": fit.model_group_name if fit.model_group_name else "",
                        "group": "global",
                    }
                )
                outputs_list.append(train_df)

            # Test data if evaluated
            if "test_predictions" in fit.evaluation_data:
                test_data = fit.evaluation_data["test_data"]
                test_preds = fit.evaluation_data["test_predictions"]
                outcome_col = fit.evaluation_data["outcome_col"]

                test_actuals = test_data[outcome_col].values
                pred_col = ".pred" if ".pred" in test_preds.columns else ".pred_class"
                test_predictions = test_preds[pred_col].values
                test_residuals = (
                    test_actuals - test_predictions
                    if _mode == "regression"
                    else np.full(len(test_actuals), np.nan)
                )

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
                        "model": fit.model_name if fit.model_name else fit.spec.model_type,
                        "model_group_name": fit.model_group_name if fit.model_group_name else "",
                        "group": "global",
                    }
                )
                outputs_list.append(test_df)

            outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

            # --- 2. COEFFICIENTS DataFrame ---
            feature_names = fit.fit_data.get("feature_names", [])

            if hasattr(model, "coef_"):
                coef_values = model.coef_
                if isinstance(coef_values, np.ndarray) and coef_values.ndim == 2:
                    coef_values = coef_values[0]

                coef_names = list(feature_names)
                coef_list = list(coef_values)

                # Add intercept if present
                if hasattr(model, "intercept_"):
                    intercept_val = model.intercept_
                    if isinstance(intercept_val, np.ndarray):
                        intercept_val = (
                            intercept_val.item() if intercept_val.size == 1 else intercept_val[0]
                        )
                    coef_names = ["Intercept"] + coef_names
                    coef_list = [intercept_val] + coef_list

                coefficients = pd.DataFrame(
                    {
                        "variable": coef_names,
                        "coefficient": coef_list,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )
            elif hasattr(model, "feature_importances_"):
                coefficients = pd.DataFrame(
                    {
                        "variable": feature_names,
                        "coefficient": model.feature_importances_,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )
            else:
                coefficients = pd.DataFrame(
                    {
                        "variable": feature_names,
                        "coefficient": np.nan,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )

            coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            coefficients["group"] = "global"

            # --- 3. STATS DataFrame ---
            stats_rows = []

            if _mode == "regression" and y_train is not None and fitted is not None:
                y_vals = y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
                train_metrics = self._calculate_metrics(y_vals, np.asarray(fitted))

                n = fit.fit_data.get("n_obs", 0)
                k = fit.fit_data.get("n_features", 0)
                r_sq = train_metrics.get("r_squared", np.nan)
                if not np.isnan(r_sq) and n > k + 1:
                    train_metrics["adj_r_squared"] = 1 - (1 - r_sq) * (n - 1) / (n - k - 1)
                else:
                    train_metrics["adj_r_squared"] = np.nan

                for metric_name, value in train_metrics.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

            if _mode == "regression" and "test_predictions" in fit.evaluation_data:
                test_data_df = fit.evaluation_data["test_data"]
                test_preds_df = fit.evaluation_data["test_predictions"]
                oc = fit.evaluation_data["outcome_col"]
                t_actuals = test_data_df[oc].values
                t_preds = test_preds_df[".pred"].values

                test_metrics = self._calculate_metrics(t_actuals, t_preds)
                for metric_name, value in test_metrics.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

            # Model information
            stats_rows.extend(
                [
                    {
                        "metric": "formula",
                        "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                        "split": "",
                    },
                    {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                    {"metric": "model_class", "value": _model_class.__name__, "split": ""},
                    {
                        "metric": "n_features",
                        "value": fit.fit_data.get("n_features", 0),
                        "split": "",
                    },
                    {
                        "metric": "n_obs_train",
                        "value": fit.fit_data.get("n_obs", 0),
                        "split": "train",
                    },
                ]
            )

            stats = pd.DataFrame(stats_rows)
            stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            stats["group"] = "global"

            return outputs, coefficients, stats

    # Give the class a meaningful name and docstring
    _WrappedSklearnEngine.__name__ = f"SklearnWrapper_{_model_class.__name__}"
    _WrappedSklearnEngine.__qualname__ = f"SklearnWrapper_{_model_class.__name__}"
    _WrappedSklearnEngine.__doc__ = (
        f"Auto-generated py-parsnip engine wrapping {_model_class.__name__}.\n\n"
        f"Engine name: {_name}\n"
        f"Mode: {_mode}\n"
        f"Default params: {_default_params}\n"
    )

    # Register in the global engine registry
    ENGINE_REGISTRY[registry_key] = _WrappedSklearnEngine

    return _WrappedSklearnEngine
