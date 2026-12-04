"""
Custom Engine: Decorator to wrap user-defined classes as py-parsnip engines.

Provides the ``@custom_engine`` decorator that takes any class with ``fit()`` and
``predict()`` methods and auto-registers it in the py-parsnip engine registry with
full three-DataFrame ``extract_outputs()`` support.

Example:
    >>> from py_parsnip.engines.custom_engine import custom_engine
    >>>
    >>> @custom_engine(name="my_model", mode="regression")
    ... class MyModel:
    ...     def __init__(self, alpha=1.0):
    ...         self.alpha = alpha
    ...
    ...     def fit(self, X, y, **kwargs):
    ...         from sklearn.linear_model import Ridge
    ...         self._model = Ridge(alpha=self.alpha)
    ...         self._model.fit(X, y)
    ...         return self
    ...
    ...     def predict(self, X):
    ...         return self._model.predict(X)
"""

from typing import Dict, Any, Literal, Optional, Type
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine, ENGINE_REGISTRY
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


def custom_engine(
    name: str,
    mode: Literal["regression", "classification"] = "regression",
    model_type: Optional[str] = None,
    param_map: Optional[Dict[str, str]] = None,
):
    """
    Decorator that wraps a user-defined class as a py-parsnip Engine.

    The decorated class must have:
    - ``fit(X, y, **kwargs)`` -> self or fitted object
    - ``predict(X)`` -> array-like of predictions

    Optionally it may have:
    - ``extract_outputs(fit_data, spec, blueprint, model_name, model_group_name,
      evaluation_data)`` returning ``(outputs, coefficients, stats)`` DataFrames.
      If not provided, a default implementation is used.

    Args:
        name: Engine name for registration.
        mode: "regression" or "classification".
        model_type: Model type for registration. If None, uses ``name``.
        param_map: Optional tidymodels-to-engine parameter mapping.

    Returns:
        Decorator function.

    Raises:
        ValueError: If the decorated class lacks fit() or predict().
        RuntimeError: If an engine with the same key is already registered.

    Example:
        >>> @custom_engine(name="weighted_avg", mode="regression")
        ... class WeightedAvgModel:
        ...     def __init__(self, weights=None):
        ...         self.weights = weights
        ...
        ...     def fit(self, X, y, **kwargs):
        ...         self.mean_ = y.mean()
        ...         return self
        ...
        ...     def predict(self, X):
        ...         return np.full(len(X), self.mean_)
    """
    if not name or not isinstance(name, str):
        raise ValueError("Engine name must be a non-empty string.")
    if mode not in ("regression", "classification"):
        raise ValueError(f"mode must be 'regression' or 'classification', got '{mode}'.")

    effective_model_type = model_type if model_type is not None else name
    registry_key = (effective_model_type, name)
    if registry_key in ENGINE_REGISTRY:
        raise RuntimeError(
            f"Engine already registered for (model_type='{effective_model_type}', "
            f"engine='{name}'). Choose a different name."
        )

    _param_map = dict(param_map) if param_map else {}
    _mode = mode
    _name = name

    def decorator(user_class):
        # Validate interface
        if not hasattr(user_class, "fit") or not callable(getattr(user_class, "fit")):
            raise ValueError(f"{user_class.__name__} must have a fit(X, y, **kwargs) method.")
        if not hasattr(user_class, "predict") or not callable(getattr(user_class, "predict")):
            raise ValueError(f"{user_class.__name__} must have a predict(X) method.")

        _has_custom_extract = hasattr(user_class, "extract_outputs") and callable(
            getattr(user_class, "extract_outputs")
        )

        class _CustomEngine(Engine):
            """Auto-generated engine wrapping a user-defined model class."""

            param_map = _param_map

            def fit(
                self,
                spec: ModelSpec,
                molded: MoldedData,
                original_training_data: Optional[pd.DataFrame] = None,
            ) -> Dict[str, Any]:
                X = molded.predictors
                y = molded.outcomes

                # Remove intercept column
                if isinstance(X, pd.DataFrame):
                    for col in ("Intercept", "const", "intercept"):
                        if col in X.columns:
                            X = X.drop(columns=[col])
                            break

                # Flatten y if single-column DataFrame
                if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
                    y = y.iloc[:, 0]

                # Build kwargs from spec.args (translated)
                model_kwargs = self.translate_params(dict(spec.args))

                # Instantiate user class with constructor kwargs
                import inspect

                init_sig = inspect.signature(user_class.__init__)
                init_params = set(init_sig.parameters.keys()) - {"self"}
                init_kwargs = {k: v for k, v in model_kwargs.items() if k in init_params}
                extra_kwargs = {k: v for k, v in model_kwargs.items() if k not in init_params}

                model_instance = user_class(**init_kwargs)

                # Call fit
                result = model_instance.fit(X, y, **extra_kwargs)
                # If fit returns a new object, use that; otherwise use the instance
                if result is not None and result is not model_instance:
                    model_instance = result

                # Compute fitted values and residuals
                fitted = model_instance.predict(X)
                fitted = np.asarray(fitted)
                y_array = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)

                if _mode == "regression":
                    residuals = y_array - fitted
                else:
                    residuals = None

                return {
                    "model": model_instance,
                    "n_features": X.shape[1],
                    "n_obs": X.shape[0],
                    "model_class": user_class.__name__,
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
                            f"{_name} in regression mode only supports type='numeric', "
                            f"got '{type}'"
                        )
                    predictions = np.asarray(model.predict(X))
                    return pd.DataFrame({".pred": predictions})
                else:
                    if type == "class":
                        predictions = model.predict(X)
                        return pd.DataFrame({".pred_class": predictions})
                    elif type == "prob":
                        if not hasattr(model, "predict_proba"):
                            raise ValueError(
                                f"{user_class.__name__} does not support predict_proba()."
                            )
                        probs = model.predict_proba(X)
                        class_names = model.classes_
                        return pd.DataFrame(
                            probs,
                            columns=[f".pred_{cls}" for cls in class_names],
                        )
                    elif type == "numeric":
                        predictions = model.predict(X)
                        return pd.DataFrame({".pred": predictions})
                    else:
                        raise ValueError(
                            f"{_name} in classification mode supports 'class', 'prob', "
                            f"or 'numeric', got '{type}'"
                        )

            def extract_outputs(
                self, fit: ModelFit
            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
                # If user class provides custom extract_outputs, delegate to it
                if _has_custom_extract:
                    return fit.fit_data["model"].extract_outputs(  # type: ignore[no-any-return]
                        fit_data=fit.fit_data,
                        spec=fit.spec,
                        blueprint=fit.blueprint,
                        model_name=fit.model_name,
                        model_group_name=fit.model_group_name,
                        evaluation_data=fit.evaluation_data,
                    )

                model = fit.fit_data["model"]

                # --- 1. OUTPUTS ---
                outputs_list = []
                y_train = fit.fit_data.get("y_train")
                fitted = fit.fit_data.get("fitted")
                residuals = fit.fit_data.get("residuals")

                if y_train is not None and fitted is not None:
                    y_vals = (
                        y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
                    )
                    fitted_vals = np.asarray(fitted)
                    forecast_train = pd.Series(y_vals).combine_first(pd.Series(fitted_vals)).values

                    train_df = pd.DataFrame(
                        {
                            "actuals": y_vals,
                            "fitted": fitted_vals,
                            "forecast": forecast_train,
                            "residuals": (
                                residuals if residuals is not None else y_vals - fitted_vals
                            ),
                            "split": "train",
                            "model": fit.model_name or fit.spec.model_type,
                            "model_group_name": fit.model_group_name or "",
                            "group": "global",
                        }
                    )
                    outputs_list.append(train_df)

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
                            "model": fit.model_name or fit.spec.model_type,
                            "model_group_name": fit.model_group_name or "",
                            "group": "global",
                        }
                    )
                    outputs_list.append(test_df)

                outputs = (
                    pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()
                )

                # --- 2. COEFFICIENTS ---
                feature_names = fit.fit_data.get("feature_names", [])

                if hasattr(model, "coef_"):
                    coef_values = model.coef_
                    if isinstance(coef_values, np.ndarray) and coef_values.ndim == 2:
                        coef_values = coef_values[0]
                    coef_names = list(feature_names)
                    coef_list = list(coef_values)
                    if hasattr(model, "intercept_"):
                        iv = model.intercept_
                        if isinstance(iv, np.ndarray):
                            iv = iv.item() if iv.size == 1 else iv[0]
                        coef_names = ["Intercept"] + coef_names
                        coef_list = [iv] + coef_list
                    coefficients = pd.DataFrame(
                        {
                            "variable": coef_names,
                            "coefficient": coef_list,
                        }
                    )
                elif hasattr(model, "feature_importances_"):
                    coefficients = pd.DataFrame(
                        {
                            "variable": feature_names,
                            "coefficient": model.feature_importances_,
                        }
                    )
                else:
                    coefficients = pd.DataFrame(
                        {
                            "variable": feature_names,
                            "coefficient": np.nan,
                        }
                    )

                for col in ("std_error", "t_stat", "p_value", "ci_0.025", "ci_0.975", "vif"):
                    if col not in coefficients.columns:
                        coefficients[col] = np.nan

                coefficients["model"] = fit.model_name or fit.spec.model_type
                coefficients["model_group_name"] = fit.model_group_name or ""
                coefficients["group"] = "global"

                # --- 3. STATS ---
                stats_rows = []

                if _mode == "regression" and y_train is not None and fitted is not None:
                    y_vals = (
                        y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
                    )
                    train_metrics = self._calculate_metrics(y_vals, np.asarray(fitted))
                    for mn, mv in train_metrics.items():
                        stats_rows.append({"metric": mn, "value": mv, "split": "train"})

                if _mode == "regression" and "test_predictions" in fit.evaluation_data:
                    td = fit.evaluation_data["test_data"]
                    tp = fit.evaluation_data["test_predictions"]
                    oc = fit.evaluation_data["outcome_col"]
                    ta = td[oc].values
                    tpv = tp[".pred"].values
                    test_metrics = self._calculate_metrics(ta, tpv)
                    for mn, mv in test_metrics.items():
                        stats_rows.append({"metric": mn, "value": mv, "split": "test"})

                stats_rows.extend(
                    [
                        {
                            "metric": "formula",
                            "value": (
                                fit.blueprint.formula if hasattr(fit.blueprint, "formula") else ""
                            ),
                            "split": "",
                        },
                        {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                        {"metric": "model_class", "value": user_class.__name__, "split": ""},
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
                stats["model"] = fit.model_name or fit.spec.model_type
                stats["model_group_name"] = fit.model_group_name or ""
                stats["group"] = "global"

                return outputs, coefficients, stats

        # Set meaningful class metadata
        _CustomEngine.__name__ = f"CustomEngine_{user_class.__name__}"
        _CustomEngine.__qualname__ = f"CustomEngine_{user_class.__name__}"
        _CustomEngine.__doc__ = (
            f"Auto-generated py-parsnip engine wrapping {user_class.__name__}.\n\n"
            f"Engine name: {_name}\n"
            f"Mode: {_mode}\n"
        )

        # Register in global engine registry.
        # Direct write is intentional: @register_engine is a class decorator that
        # wraps an already-defined class, but here the engine class (_CustomEngine)
        # is dynamically generated inside the decorator closure, so we cannot use
        # @register_engine. The duplicate-key check is performed at the top of
        # custom_engine() before the decorator runs, matching register_engine's
        # behavior (which itself does a simple dict assignment with no validation).
        ENGINE_REGISTRY[registry_key] = _CustomEngine

        # Store a reference to the engine class on the original class
        user_class._parsnip_engine = _CustomEngine
        user_class._parsnip_engine_name = _name
        user_class._parsnip_model_type = effective_model_type

        return user_class

    return decorator
