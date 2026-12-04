"""
ShapEngine: Core SHAP computation engine

Auto-selects appropriate SHAP explainer based on model type and provides
standardized DataFrame output format compatible with py-tidymodels ecosystem.
"""

import contextlib
import inspect
import warnings
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional

import numpy as np
import pandas as pd

from py_core.numeric_clean import clean_numeric_frame

if TYPE_CHECKING:
    from py_parsnip import ModelFit


def tree_explainer_kwargs(parameters: Mapping, requested: Mapping) -> dict:
    """Return ``TreeExplainer`` kwargs the installed shap build accepts.

    Exact tree SHAP is ``approximate=False``. shap 0.47 deprecated that
    constructor argument (the default is a non-bool sentinel, and the explainer
    no longer stores the flag; ``shap_values`` defaults to exact). Passing it
    warns, and a later shap that drops the parameter raises ``TypeError``.
    When the parameter still exists and its default is a real bool, pass
    ``False`` so an older default cannot flip the call onto the approximation.
    """
    out = {key: value for key, value in requested.items() if key != "approximate"}
    param = parameters.get("approximate") if hasattr(parameters, "get") else None
    accepts_var_keyword = any(
        getattr(item, "kind", None) == inspect.Parameter.VAR_KEYWORD
        for item in getattr(parameters, "values", lambda: ())()
    )
    if param is None and not accepts_var_keyword:
        return out
    default = getattr(param, "default", inspect.Parameter.empty) if param is not None else None
    if (
        param is not None
        and default is not inspect.Parameter.empty
        and not isinstance(default, bool)
    ):
        return out
    out["approximate"] = False
    return out


def build_tree_explainer(model, **kwargs):
    """Construct ``shap.TreeExplainer`` without a version-specific TypeError."""
    import shap

    signature = inspect.signature(shap.TreeExplainer.__init__)
    filtered = tree_explainer_kwargs(signature.parameters, kwargs)
    return shap.TreeExplainer(model, **filtered)


def shap_values_exact(explainer, data, **kwargs):
    """Call ``shap_values`` requesting exact tree SHAP when that argument exists."""
    try:
        parameters = inspect.signature(explainer.shap_values).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "approximate" in parameters:
        kwargs = {**kwargs, "approximate": False}
    else:
        kwargs.pop("approximate", None)
    return explainer.shap_values(data, **kwargs)


@contextlib.contextmanager
def _xgb_base_score_shim():
    """
    Temporarily make SHAP's XGBoost model loader tolerant of a vector-valued
    ``base_score``.

    XGBoost >= 3.0 serialises the learned intercept (``base_score``) as a
    bracketed single-element array string (e.g. ``"[-4.5899305E-1]"``) inside
    its raw model dump. SHAP's ``XGBTreeModelLoader`` parses this field with a
    bare ``float(learner_model_param["base_score"])`` (true through at least
    shap 0.49.1), which raises ``ValueError: could not convert string to
    float: '[-4.5899305E-1]'``. This blocks the *exact* TreeExplainer path for
    every XGBoost ``boost_tree`` fit.

    This shim patches only the ``float`` name in ``shap.explainers._tree``'s
    module namespace for the duration of the ``with`` block, so the bracketed
    scalar is parsed by extracting the single enclosed value. It does NOT alter
    the SHAP algorithm, the tree structure, or any numeric value other than
    recovering the exact base score XGBoost already wrote — the resulting SHAP
    values are genuine exact tree SHAP, not an approximation or proxy. The
    original ``float`` is restored on exit (including on error).
    """
    try:
        import shap.explainers._tree as _tree_mod
    except Exception:
        # SHAP not importable / unexpected layout: no-op shim.
        yield
        return

    builtin_float = float

    def _tolerant_float(value):
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                inner = stripped[1:-1].split(",")[0].strip()
                return builtin_float(inner)
        return builtin_float(value)

    had_float = "float" in vars(_tree_mod)
    previous = _tree_mod.__dict__.get("float")
    _tree_mod.float = _tolerant_float
    try:
        yield
    finally:
        if had_float:
            _tree_mod.float = previous
        else:
            _tree_mod.__dict__.pop("float", None)


def refuse_raw_path_explanation(fit, action: str = "SHAP explanation") -> None:
    """Raise when ``fit`` predicts through ``fit_raw`` / ``predict_raw``.

    ``ShapEngine.explain`` calls this after the hybrid route, so an
    ``arima_boost`` or ``prophet_boost`` fit is still explained by
    ``explain_hybrid``. ``extract_rules`` does not call this: a non-tree fit
    raises ``ValueError`` and the message names ``model_type``.
    """
    from py_sensitivity.ts_utils import is_raw_path_fit

    if not is_raw_path_fit(fit):
        return
    model_type = getattr(getattr(fit, "spec", None), "model_type", "unknown")
    # Only the partial_effects() caller advertises its own adapter. The SHAP
    # message stays the one the existing tests match.
    extra = ""
    if action != "SHAP explanation":
        extra = (
            "partial_effects(fit, engine='sensitivity') delegates to the "
            "py_sensitivity PDP engine, which can score a raw-path fit with "
            "perturb='raw'.\n\n"
        )
    raise NotImplementedError(
        f"{action} is not supported for raw-path time-series engines "
        f"(model_type='{model_type}'). The forge() preprocessing contract "
        f"required by SHAP does not apply to TS engines that use fit_raw / "
        f"predict_raw internally.\n\n"
        f"Supported TS explainability alternatives:\n"
        f"  Raw-path engines predict from the raw frame, so pass perturb='raw' and\n"
        f"  name the exogenous regressors (the date column is not a sensitivity input):\n"
        f"  1. Permutation Feature Importance (PFI):\n"
        f"       result = fit.sensitivity(test_data, method='pfi', perturb='raw',\n"
        f"                                variables=['x1', 'x2'])\n"
        f"       # or: from py_sensitivity import sensitivity\n"
        f"       # result = sensitivity(fit, test_data, method='pfi', perturb='raw',\n"
        f"       #                      variables=['x1', 'x2'])\n"
        f"  2. Partial Dependence Plots (PDP):\n"
        f"       result = fit.sensitivity(test_data, method='pdp', perturb='raw',\n"
        f"                                variables=['x1', 'x2'])\n"
        f"  3. Accumulated Local Effects (ALE):\n"
        f"       result = fit.sensitivity(test_data, method='ale', perturb='raw',\n"
        f"                                variables=['x1', 'x2'])\n"
        f"  4. For GAM models (gen_additive_mod), use partial_effects():\n"
        f"       from py_interpret import partial_effects\n"
        f"       df = partial_effects(fit)  # tidy DataFrame of spline effects\n\n"
        f"{extra}"
        f"See py_sensitivity documentation for full details."
    )


class ShapEngine:
    """
    Core SHAP computation engine.

    Auto-selects appropriate explainer based on model type:
    - TreeExplainer: Fast, exact for tree-based models
    - LinearExplainer: Fast, exact for linear models without regularization
    - KernelExplainer: Model-agnostic, slower, universal fallback

    All methods are static for stateless computation.
    """

    @staticmethod
    def explain(
        fit: "ModelFit",
        data: pd.DataFrame,
        method: Literal["auto", "tree", "linear", "kernel"] = "auto",
        background_size: int = 100,
        background: Literal["sample", "kmeans"] = "sample",
        background_data: Optional[pd.DataFrame] = None,
        check_additivity: bool = True,
    ) -> pd.DataFrame:
        """
        Compute SHAP values for model predictions.

        Args:
            fit: Fitted ModelFit object
            data: Data to explain (must contain all features used in model).
                Hybrid fits (arima_boost, prophet_boost) attribute the booster
                training matrix. A frame that is not that matrix raises
                ValueError from explain_hybrid.
            method: Explainer method to use:
                - "auto": Auto-select based on model type
                - "tree": TreeExplainer (for tree-based models)
                - "linear": LinearExplainer (for linear models)
                - "kernel": KernelExplainer (model-agnostic)
            background_size: Number of background samples for KernelExplainer
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (overrides background_size)
            check_additivity: Verify SHAP values sum to prediction - base_value

        Returns:
            DataFrame with SHAP values per variable per observation.
            Columns: observation_id, variable, shap_value, abs_shap, feature_value,
                     base_value, prediction, model, model_group_name, [date], [group]

        Raises:
            ImportError: If shap package not installed
            ValueError: If method not supported or training data not available
            NotImplementedError: If model type not supported for requested method

        Examples:
            >>> # Auto-select best explainer
            >>> shap_df = fit.explain(test_data)
            >>>
            >>> # Force specific method
            >>> shap_df = fit.explain(test_data, method="kernel", background_size=50)
            >>>
            >>> # Use custom background data
            >>> shap_df = fit.explain(test_data, background_data=custom_bg)
        """
        # Try importing shap
        try:
            import shap
        except ImportError:
            raise ImportError("SHAP package not installed. Install with: pip install shap>=0.43.0")

        # I6: hybrid time-series fits (arima_boost, prophet_boost, ...) decompose
        # into trend + residual booster. The standard forge()/single-model SHAP
        # path cannot see both components. Route them to explain_hybrid(), which
        # runs genuine tree SHAP on the booster and attributes the trend on its
        # own terms (real ARIMA exog coefficients, or an honest undecomposable
        # flag for Prophet / exog-free ARIMA). Checked before the raw-path guard
        # so hybrid fits are actually explained instead of rejected.
        from py_interpret.hybrid_shap import is_hybrid_fit, explain_hybrid

        if is_hybrid_fit(fit):
            return explain_hybrid(fit, data=data, background_size=background_size)

        # Raw-path engines use fit_raw/predict_raw. ModelFit stores no .engine
        # attribute, so the helper looks the engine up in the registry
        # (is_raw_path_fit), the same check py_sensitivity uses. Hybrid fits
        # are routed above and do not reach this call.
        refuse_raw_path_explanation(fit)

        # B2 fix: Bayesian / PyMC fits (engines 'pymc', 'pymc_hierarchical',
        # 'pymc_poisson', 'pymc_logistic' from py_bayes) store a numpy X_train and
        # a pm.Model that has neither `.columns` nor a `.predict` method. The
        # standard SHAP path therefore crashed deep inside with an opaque
        # AttributeError ('numpy.ndarray' has no attribute 'columns' /
        # 'Model' has no attribute 'predict'). Detect them up front and raise a
        # clear NotImplementedError, mirroring the raw-path guard above. The
        # docstring documents NotImplementedError for unsupported model types.
        engine_name = str(getattr(getattr(fit, "spec", None), "engine", "") or "")
        model_obj = fit.fit_data.get("model") if hasattr(fit, "fit_data") else None
        is_pymc_model = (type(model_obj).__module__ or "").startswith("pymc")
        if engine_name.startswith("pymc") or is_pymc_model:
            raise NotImplementedError(
                "SHAP is not supported for Bayesian/PyMC fits; the PyMC model "
                "exposes no sklearn-style predict() and the standard SHAP "
                "preprocessing path is undefined. Use the posterior summaries "
                "from py_bayes (e.g. coefficient credible intervals) for "
                "feature attribution instead."
            )

        # Select explainer method
        if method == "auto":
            method = ShapEngine._auto_select_method(fit)

        # Get model predict function
        predict_fn = ShapEngine._get_predict_function(fit)

        # Prepare data (apply recipe if workflow)
        X = ShapEngine._prepare_data(fit, data)

        # Create explainer
        if method == "tree" and ShapEngine._is_xgboost_booster_fit(fit):
            # Exact tree SHAP for XGBoost requires (a) tolerating XGBoost's
            # vector-valued base_score during SHAP's model load and (b)
            # aligning feature columns to the model's training schema (the
            # XGBoost engine trains with an "Intercept" column that
            # _prepare_data drops). Handled in a dedicated path that still
            # produces exact (approximate=False) tree SHAP — no proxy.
            explainer, shap_values, base_value, kind = ShapEngine._compute_xgboost_tree_shap(
                fit, X, background, background_size, background_data
            )
        else:
            if method == "tree":
                explainer = ShapEngine._create_tree_explainer(fit, X)
            elif method == "linear":
                explainer = ShapEngine._create_linear_explainer(fit, X)
            elif method == "kernel":
                bg_data = ShapEngine._get_background_data(
                    fit, background, background_size, background_data
                )
                explainer = shap.KernelExplainer(predict_fn, bg_data)
            else:
                raise ValueError(
                    f"Unknown method: {method}. Must be 'auto', 'tree', 'linear', or 'kernel'"
                )

            # Compute SHAP values. TreeExplainer.shap_values(approximate=True)
            # is the Saabas approximation; request the exact path when this
            # shap build still accepts the argument.
            if method == "tree":
                shap_values = shap_values_exact(explainer, X)
            else:
                shap_values = explainer.shap_values(X)

            # Normalise class-wise SHAP. Exactly two classes keep class 1
            # (signed). Three or more classes become mean(|shap|). A 2D array
            # is returned unchanged. See _reduce_multiclass_shap.
            shap_values, base_value, kind = ShapEngine._reduce_multiclass_shap(
                shap_values, explainer
            )

        predictions = ShapEngine._predictions_matching_shap(fit, X, kind, method, predict_fn)

        # Convert to DataFrame
        shap_df = ShapEngine._format_shap_dataframe(
            shap_values=shap_values,
            X=X,
            data=data,
            base_value=base_value,
            predictions=predictions,
            fit=fit,
        )

        # Mean-|SHAP| across 3 or more classes does not add back to one
        # prediction, so the per-row check would warn on every observation.
        if check_additivity and kind != "abs_importance":
            ShapEngine._check_additivity(shap_df)

        return shap_df

    @staticmethod
    def _reduce_multiclass_shap(shap_values, explainer):
        """
        Normalise SHAP output to a 2D (n_obs, n_features) array plus a base
        value, handling regression, binary and multi-class models across SHAP
        API versions.

        F-091: multi-class SHAP output must not be silently reduced to class 0,
        and the newer 3D ndarray shape (n_obs, n_features, n_classes) must be
        handled without an indexing/shape error.

        Handled shapes:
          - 2D ndarray (n_obs, n_features): returned as-is (regression, or a
            linear explainer that already collapsed to one output). Kind
            ``"raw"``.
          - Exactly two classes, as a list of two arrays or a 3D array with
            last axis 2: class 1 is kept, signed. Kind ``"binary_positive"``.
            The two classes of a binary model mirror each other, so mean
            absolute value would erase the sign.
          - Three or more classes: mean(|shap|) across classes. Kind
            ``"abs_importance"``. This is a non-negative importance, and it
            does not add back to one class probability.

        Args:
            shap_values: Raw SHAP output (ndarray or list of ndarrays).
            explainer: The SHAP explainer (used for expected_value/base value).

        Returns:
            Tuple (shap_values_2d, base_value, kind).
        """
        # --- Base value ---
        ev = explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)):
            ev_arr = np.asarray(ev, dtype=float).ravel()
            if ev_arr.size == 1:
                base_value = float(ev_arr[0])
            else:
                # Multi-class: mean base value across classes.
                base_value = float(np.mean(ev_arr))
        else:
            base_value = ev

        # --- SHAP values ---
        if isinstance(shap_values, list):
            if len(shap_values) == 1:
                return np.asarray(shap_values[0]), base_value, "raw"
            if len(shap_values) == 2:
                return (
                    np.asarray(shap_values[1]),
                    ShapEngine._base_for_class(ev, 1, base_value),
                    "binary_positive",
                )
            stacked = np.stack([np.asarray(s) for s in shap_values], axis=-1)
            warnings.warn(
                f"Multi-class SHAP output detected ({len(shap_values)} classes); "
                "aggregating as mean absolute SHAP value across classes. Values "
                "are non-negative global importances, not signed single-class "
                "contributions.",
                UserWarning,
                stacklevel=2,
            )
            return np.mean(np.abs(stacked), axis=-1), base_value, "abs_importance"

        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            n_classes = arr.shape[-1]
            if n_classes == 1:
                return arr[:, :, 0], base_value, "raw"
            if n_classes == 2:
                return (
                    arr[:, :, 1],
                    ShapEngine._base_for_class(ev, 1, base_value),
                    "binary_positive",
                )
            warnings.warn(
                f"Multi-class SHAP output detected ({n_classes} classes); "
                "aggregating as mean absolute SHAP value across classes. Values "
                "are non-negative global importances, not signed single-class "
                "contributions.",
                UserWarning,
                stacklevel=2,
            )
            return np.mean(np.abs(arr), axis=-1), base_value, "abs_importance"

        # 2D (regression / already one output) or any other shape.
        return arr, base_value, "raw"

    @staticmethod
    def _base_for_class(expected_value, index: int, fallback):
        """Base value for one class, or ``fallback`` when the explainer has a scalar."""
        if isinstance(expected_value, (list, tuple, np.ndarray)):
            values = np.asarray(expected_value, dtype=float).ravel()
            if values.size == 1:
                return float(values[0])
            if 0 <= index < values.size:
                return float(values[index])
            return float(np.mean(values))
        return fallback

    @staticmethod
    def _predictions_matching_shap(fit, X, kind: str, method: str, predict_fn):
        """Prediction column that the SHAP values are supposed to add up to.

        Binary tree SHAP explains ``predict_proba`` of class 1. A linear
        logistic explainer explains the decision function (log-odds), because
        that is the linear function of ``coef_``. Other fits keep ``predict``.
        """
        model = fit.fit_data.get("model") if hasattr(fit, "fit_data") else None
        mode = getattr(getattr(fit, "spec", None), "mode", None)
        if kind == "binary_positive" and model is not None and hasattr(model, "predict_proba"):
            return ShapEngine._get_predict_function(fit, output="proba")(X)
        if (
            kind == "raw"
            and method == "linear"
            and mode == "classification"
            and model is not None
            and hasattr(model, "decision_function")
        ):
            return ShapEngine._get_predict_function(fit, output="decision")(X)
        return predict_fn(X)

    @staticmethod
    def _auto_select_method(fit: "ModelFit") -> str:
        """
        Auto-select best SHAP explainer based on model type.

        Selection logic:
        - Tree models → TreeExplainer (fast, exact)
        - Linear models without regularization → LinearExplainer (fast, exact)
        - Everything else → KernelExplainer (slow, universal)

        Args:
            fit: Fitted ModelFit object

        Returns:
            Method name: "tree", "linear", or "kernel"
        """
        model_type = fit.spec.model_type

        # Tree-based models → TreeExplainer
        tree_models = ["rand_forest", "decision_tree", "boost_tree", "bag_tree", "cubist_rules"]
        if model_type in tree_models:
            return "tree"

        # Linear models → LinearExplainer (only if no regularization)
        linear_models = ["linear_reg", "logistic_reg"]
        if model_type in linear_models:
            engine = fit.spec.engine
            # Check if no regularization
            if engine == "sklearn":
                penalty = fit.spec.args.get("penalty", 0)
                if penalty == 0 or penalty is None:
                    return "linear"
            elif engine == "statsmodels":
                # statsmodels OLS has no regularization
                return "linear"

        # Default: KernelExplainer (model-agnostic)
        return "kernel"

    @staticmethod
    def _get_predict_function(fit: "ModelFit", output: str = "predict"):
        """
        Get model prediction function compatible with SHAP.

        Args:
            fit: Fitted ModelFit object

        Returns:
            Callable that takes X (array or DataFrame) and returns predictions
        """
        import statsmodels.api as sm

        # Get underlying model object
        model = fit.fit_data.get("model")
        if model is None:
            raise ValueError("Model object not found in fit_data. Cannot create predict function.")

        # Check if it's a statsmodels model (has params but not coef_)
        is_statsmodels = hasattr(model, "params") and not hasattr(model, "coef_")

        # The XGBoost engine trains with an "Intercept" constant column, so the
        # model's feature schema is wider than the predictors SHAP operates on
        # (_prepare_data drops "Intercept"). Detect that mismatch so predict()
        # can re-add the engine-added constant column(s) in the right order;
        # otherwise model.predict raises a feature-shape mismatch.
        is_xgboost = (type(model).__module__ or "").startswith("xgboost") or hasattr(
            model, "get_booster"
        )
        model_feature_names = None
        constant_feature_names = None
        visible_feature_names = None
        if is_xgboost:
            fnames = getattr(model, "feature_names_in_", None)
            if fnames is None and hasattr(model, "get_booster"):
                fnames = getattr(model.get_booster(), "feature_names", None)
            if fnames is not None:
                model_feature_names = list(fnames)
                # Engine-added constant columns are the intercept names; the
                # remaining model features are the SHAP-visible predictors in
                # training order (used to map a bare numpy array from
                # KernelExplainer back onto the full model schema).
                _intercept_names = {"const", "Intercept", "intercept"}
                constant_feature_names = [c for c in model_feature_names if c in _intercept_names]
                visible_feature_names = [
                    c for c in model_feature_names if c not in _intercept_names
                ]

        def predict(X):
            # SHAP passes already-preprocessed data (with dummy variables)
            # So we use the underlying model directly, NOT fit.predict() which would re-apply forge

            # XGBoost: realign inputs to the model's full training schema by
            # re-adding engine-added constant columns (Intercept == 1.0).
            if model_feature_names is not None and constant_feature_names:
                if isinstance(X, pd.DataFrame):
                    if list(X.columns) != model_feature_names:
                        X = X.copy()
                        for col in model_feature_names:
                            if col not in X.columns:
                                X[col] = 1.0
                        X = X[model_feature_names]
                else:
                    # KernelExplainer passes a bare array of the SHAP-visible
                    # predictors only; rebuild the full-schema frame so the
                    # constant Intercept column is restored in the right place.
                    arr = np.asarray(X)
                    if (
                        arr.ndim == 2
                        and visible_feature_names is not None
                        and arr.shape[1] == len(visible_feature_names)
                    ):
                        frame = pd.DataFrame(arr, columns=visible_feature_names)
                        for col in constant_feature_names:
                            frame[col] = 1.0
                        X = frame[model_feature_names]

            # Convert to numpy array if DataFrame (sklearn expects arrays)
            if isinstance(X, pd.DataFrame):
                X_array = X.values
            else:
                X_array = np.asarray(X)

            # For statsmodels models, we need to add constant column for prediction
            # because statsmodels expects the intercept column in the data
            if is_statsmodels:
                # Check if model has intercept by looking at params
                intercept_names = ["const", "Intercept", "intercept"]
                has_intercept = any(name in model.params.index for name in intercept_names)
                if has_intercept:
                    # Add constant column (column of 1s) at the front
                    X_array = sm.add_constant(X_array, has_constant="add")

            if output == "proba":
                scored = X if isinstance(X, pd.DataFrame) else X_array
                proba = np.asarray(model.predict_proba(scored))
                return proba[:, 1]
            if output == "decision":
                scored = X if isinstance(X, pd.DataFrame) else X_array
                return np.asarray(model.decision_function(scored), dtype=float).ravel()

            # Use underlying model directly
            return model.predict(X_array)

        return predict

    @staticmethod
    def _prepare_data(fit: "ModelFit", data: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare data for SHAP computation.

        If fitted via WorkflowFit with recipe, applies recipe transformations.
        Otherwise, uses mold/forge for standard preprocessing.

        Args:
            fit: Fitted ModelFit object
            data: Raw data to prepare

        Returns:
            Preprocessed DataFrame ready for SHAP computation
        """
        # Check if this is a WorkflowFit (has workflow attribute)
        # We need to handle this carefully since fit might be ModelFit or wrapped in WorkflowFit
        # For now, use standard mold/forge approach
        from py_hardhat import forge

        # Clean data: convert stringified arrays/values to proper floats
        # This handles cases like '[1.5210751E2]' which can occur in serialized data
        clean_data = clean_numeric_frame(data.copy())

        # Use blueprint from fit to preprocess data
        forged = forge(clean_data, fit.blueprint)
        X = forged.predictors

        # Remove Intercept column if present (patsy adds it, but models don't use it for SHAP)
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        # Handle gradient-boosting column renaming. The XGBoost and CatBoost
        # engines sanitise feature names during training via
        # ``sanitize_feature_names`` (``re.sub(r"[^\w]", "_", col)``), which
        # replaces every non-word character (brackets, dots, spaces, ``>``,
        # parentheses, commas, ...). The previous code only replaced ``[``,
        # ``]`` and ``<`` here, so any column with other special characters
        # (e.g. categorical dummies like ``grp[T.mid age]`` -> trained name
        # ``grp_T_mid_age_``) would not match the model's ``feature_names_in_``
        # and TreeExplainer/predict would raise a feature-name mismatch. Reuse
        # the canonical sanitiser so SHAP input names match training exactly.
        # LightGBM does not sanitise names, so it is intentionally excluded.
        if fit.spec.model_type == "boost_tree" and fit.spec.engine in (
            "xgboost",
            "catboost",
        ):
            from py_parsnip.utils.gradient_boosting_utils import sanitize_feature_names

            X = X.copy()
            X.columns = sanitize_feature_names(list(X.columns))

        return X

    @staticmethod
    def _clean_numeric_data(data: pd.DataFrame) -> pd.DataFrame:
        """Private wrapper around :func:`py_core.numeric_clean.clean_numeric_frame`."""
        warnings.warn(
            "ShapEngine._clean_numeric_data is private. "
            "Use py_core.numeric_clean.clean_numeric_frame.",
            DeprecationWarning,
            stacklevel=2,
        )
        return clean_numeric_frame(data)

    @staticmethod
    def _create_tree_explainer(fit: "ModelFit", X: pd.DataFrame):
        """
        Create TreeExplainer for tree-based models.

        Uses exact tree SHAP (``approximate=False``) — real per-feature
        Shapley attributions computed over the tree structure, never a
        correlation proxy or sampling approximation. XGBoost ``boost_tree``
        fits are handled by a dedicated path in :meth:`explain`
        (:meth:`_compute_xgboost_tree_shap`) that additionally tolerates
        XGBoost's vector-valued ``base_score`` and aligns the engine's
        ``Intercept`` training column; this method covers the remaining
        sklearn/LightGBM tree models for which the stock SHAP loader works
        directly.

        Note: raw-path / time-series engines are rejected earlier in
        :meth:`explain` (they have no forge-able blueprint), so this method is
        only reached for standard tabular tree models.

        Args:
            fit: Fitted ModelFit object
            X: Preprocessed feature data (not used for tree explainer)

        Returns:
            shap.TreeExplainer instance (``approximate=False``)

        Raises:
            ImportError: If shap not installed
            ValueError: If model object not found in fit_data
        """
        # Get underlying model object
        model = fit.fit_data.get("model")
        if model is None:
            raise ValueError("Model object not found in fit_data. Cannot create TreeExplainer.")

        # Exact tree SHAP. shap>=0.47 deprecates constructor approximate= and
        # shap>=0.49 removes it; build_tree_explainer passes the flag only when
        # this build still treats it as a real bool default.
        explainer = build_tree_explainer(model)
        return explainer

    @staticmethod
    def _is_xgboost_booster_fit(fit: "ModelFit") -> bool:
        """
        Return True when ``fit`` is a ``boost_tree`` model on the XGBoost
        engine whose stored model is an actual XGBoost estimator/booster.

        Used to route the tree-SHAP path through
        :meth:`_compute_xgboost_tree_shap`, which handles XGBoost's
        vector-valued ``base_score`` and the engine's ``Intercept`` training
        column. LightGBM/CatBoost ``boost_tree`` fits are intentionally NOT
        routed here (the stock SHAP loader handles them).
        """
        spec = getattr(fit, "spec", None)
        if spec is None:
            return False
        if getattr(spec, "model_type", None) != "boost_tree":
            return False
        if getattr(spec, "engine", None) != "xgboost":
            return False
        model = fit.fit_data.get("model") if hasattr(fit, "fit_data") else None
        if model is None:
            return False
        # Confirm it is an XGBoost object (sklearn wrapper or raw Booster)
        # without importing xgboost unconditionally.
        module = type(model).__module__ or ""
        return module.startswith("xgboost") or hasattr(model, "get_booster")

    @staticmethod
    def _compute_xgboost_tree_shap(
        fit: "ModelFit",
        X: pd.DataFrame,
        background: str,
        background_size: int,
        background_data: Optional[pd.DataFrame],
    ):
        """
        Compute exact tree SHAP for an XGBoost ``boost_tree`` fit.

        This is real, exact (``approximate=False``) tree SHAP — per-feature
        Shapley values computed over the trained XGBoost ensemble, with NO
        approximation/proxy flag. Two XGBoost-specific obstacles are handled:

        1. **Vector ``base_score``** — XGBoost >= 3.0 serialises its learned
           intercept as a bracketed array string that SHAP's loader cannot
           parse with a bare ``float()``. :func:`_xgb_base_score_shim` patches
           the loader's ``float`` for the duration of the call so the scalar is
           recovered exactly (no value is changed beyond unbracketing).
        2. **``Intercept`` training column** — the XGBoost engine fits with an
           ``Intercept`` constant column that ``_prepare_data`` drops. The
           model therefore expects one more feature than ``X`` provides. We
           re-add the constant column(s) the model expects, compute SHAP on the
           aligned frame, then drop the intercept attribution from the returned
           values so the output schema matches ``X`` (the real predictors).

        The ``interventional`` feature perturbation with a background sample is
        used: it is still exact tree SHAP (``approximate=False``) and avoids a
        shape bug in XGBoost 3.x's native ``pred_contribs`` path for the
        sklearn wrapper, while keeping additivity (sum of SHAP + base value ==
        prediction) within numerical tolerance.

        Returns:
            Tuple ``(explainer, shap_values_2d, base_value, kind)`` where
            ``shap_values_2d`` is aligned column-for-column to ``X`` and
            ``kind`` is the label from :meth:`_reduce_multiclass_shap`.
        """
        model = fit.fit_data.get("model")
        if model is None:
            raise ValueError("Model object not found in fit_data. Cannot create TreeExplainer.")

        # SHAP's XGBTreeModelLoader reads the raw Booster; pass the booster when
        # available (the sklearn wrapper's native pred_contribs path is shape-
        # buggy on XGBoost 3.x).
        booster = model.get_booster() if hasattr(model, "get_booster") else model

        # Determine the feature schema the model was trained on. The XGBoost
        # engine trains with an "Intercept" column; X (from _prepare_data) has
        # it dropped. Align X by re-adding any missing model columns as a
        # constant (Intercept == 1.0).
        model_features = getattr(model, "feature_names_in_", None)
        if model_features is None:
            model_features = getattr(booster, "feature_names", None)
        if model_features is not None:
            model_features = list(model_features)
            X_aligned = X.copy()
            added_cols = []
            for col in model_features:
                if col not in X_aligned.columns:
                    # Engine-added constant columns (Intercept) are 1.0.
                    X_aligned[col] = 1.0
                    added_cols.append(col)
            X_aligned = X_aligned[model_features]
        else:
            X_aligned = X
            added_cols = []

        # Background data for interventional perturbation, aligned to the same
        # schema. Prefer training data; fall back to a custom background, then
        # to the request data itself.
        bg = ShapEngine._xgb_tree_background(
            fit, X_aligned, model_features, background, background_size, background_data
        )

        with _xgb_base_score_shim():
            explainer = build_tree_explainer(
                booster,
                data=bg,
                feature_perturbation="interventional",
            )
            # check_additivity is performed by ShapEngine._check_additivity on
            # the formatted frame; disable SHAP's internal check which would
            # re-invoke the booster predict with a mismatched intercept column.
            # approximate=False (when this shap still accepts it) keeps the
            # Saabas approximation off.
            raw_values = shap_values_exact(explainer, X_aligned, check_additivity=False)

        shap_values, base_value, kind = ShapEngine._reduce_multiclass_shap(raw_values, explainer)
        shap_values = np.asarray(shap_values)

        # Drop the attributions for engine-added constant columns (Intercept)
        # so the returned matrix matches X's real predictors. Their SHAP value
        # is ~0 for a constant feature; folding it into the base value keeps
        # additivity exact.
        if added_cols and shap_values.ndim == 2:
            keep_idx = [i for i, col in enumerate(model_features) if col not in set(added_cols)]
            drop_idx = [i for i, col in enumerate(model_features) if col in set(added_cols)]
            if drop_idx:
                base_value = float(base_value) + float(shap_values[:, drop_idx].sum(axis=1).mean())
            shap_values = shap_values[:, keep_idx]

        return explainer, shap_values, base_value, kind

    @staticmethod
    def _xgb_tree_background(
        fit: "ModelFit",
        X_aligned: pd.DataFrame,
        model_features,
        background: str,
        background_size: int,
        background_data: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Build an interventional background frame for XGBoost tree SHAP, aligned
        to the model's full feature schema (including any Intercept column).
        """

        def _align(df: pd.DataFrame) -> pd.DataFrame:
            if model_features is None:
                return df
            out = df.copy()
            for col in model_features:
                if col not in out.columns:
                    out[col] = 1.0
            return out[model_features]

        # Custom background takes precedence.
        if background_data is not None:
            prepared = ShapEngine._prepare_data(fit, background_data)
            bg = _align(prepared)
        else:
            X_train = fit.fit_data.get("X_train") if hasattr(fit, "fit_data") else None
            if X_train is not None:
                bg = _align(X_train)
            else:
                bg = X_aligned

        # Subsample for speed/stability if large.
        if len(bg) > background_size:
            bg = bg.sample(n=background_size, random_state=42)
        return bg

    @staticmethod
    def _create_linear_explainer(fit: "ModelFit", X: pd.DataFrame):
        """
        Create LinearExplainer for linear models.

        Supports both sklearn models (coef_/intercept_) and statsmodels (params).

        Args:
            fit: Fitted ModelFit object
            X: Preprocessed feature data (used for masker)

        Returns:
            shap.LinearExplainer instance

        Raises:
            ImportError: If shap not installed
            ValueError: If model doesn't have required coefficient attributes
        """
        import shap

        # Get coefficients and intercept
        model = fit.fit_data.get("model")
        if model is None:
            raise ValueError("Model object not found in fit_data")

        W: Any = None
        b: Any = None
        X_mean = None

        if hasattr(model, "coef_") and hasattr(model, "intercept_"):
            # sklearn model. Binary classifiers store coef_ as shape (1, p).
            # len() of that array is 1, which is not the feature count.
            W = np.asarray(model.coef_, dtype=float)
            b = np.asarray(model.intercept_, dtype=float).ravel()
            if W.ndim == 2 and W.shape[0] == 1:
                W = W.ravel()
                b = float(b[0]) if b.size else 0.0
            elif W.ndim == 2 and W.shape[0] > 1:
                raise NotImplementedError(
                    "SHAP LinearExplainer explains one coefficient row. This "
                    f"classification model has {W.shape[0]} classes. Use method='kernel', "
                    "or a tree model, whose SHAP for three or more classes is the mean "
                    "absolute value across classes."
                )
            else:
                W = W.ravel()
                b = float(b[0]) if getattr(b, "size", 1) == 1 else b

            # Get training data mean for masker
            X_train = fit.fit_data.get("X_train")
            if X_train is not None:
                # Remove Intercept column if present
                if "Intercept" in X_train.columns:
                    X_train = X_train.drop(columns=["Intercept"])
                X_mean = X_train.mean(axis=0).values
            else:
                # Fallback: use provided X
                X_mean = X.mean(axis=0).values

        elif hasattr(model, "params"):
            # statsmodels model (RegressionResultsWrapper)
            params = model.params

            # Check if intercept is present (named 'const', 'Intercept', or 'intercept')
            intercept_names = ["const", "Intercept", "intercept"]
            intercept_idx = None
            for name in intercept_names:
                if name in params.index:
                    intercept_idx = name
                    break

            if intercept_idx is not None:
                # Extract intercept and coefficients separately
                b = params[intercept_idx]
                W = params.drop(intercept_idx).values
                feature_names = [n for n in params.index if n != intercept_idx]
            else:
                # No intercept
                b = 0.0
                W = params.values
                feature_names = list(params.index)

            # Get training data mean for masker
            X_train = fit.fit_data.get("X_train")
            if X_train is not None:
                # Remove Intercept column if present
                cols_to_use = [c for c in X_train.columns if c not in intercept_names]
                X_mean = X_train[cols_to_use].mean(axis=0).values
            else:
                # Fallback: use provided X, excluding intercept column
                cols_to_use = [c for c in X.columns if c not in intercept_names]
                if cols_to_use:
                    X_mean = X[cols_to_use].mean(axis=0).values
                else:
                    X_mean = X.mean(axis=0).values

        else:
            raise ValueError(
                "Model does not have coef_/intercept_ (sklearn) or params (statsmodels) attributes. "
                "Cannot create LinearExplainer. Try method='kernel' instead."
            )

        # Ensure W and X_mean have compatible shapes
        if len(W) != len(X_mean):
            # Shape mismatch - fall back to kernel explainer
            raise ValueError(
                f"Coefficient shape ({len(W)}) doesn't match feature shape ({len(X_mean)}). "
                "This can happen with complex preprocessing. Try method='kernel' instead."
            )

        # L-F2 fix: LinearExplainer expects a masker built from training data
        # (or an ``Independent`` masker that wraps it). The previous code
        # passed a tuple of two identical mean vectors as the masker, which is
        # not a valid masker and would produce incorrect base values. Prefer
        # the training data directly and fall back to the per-request ``X``
        # when training data is unavailable.
        X_train_attr = fit.fit_data.get("X_train") if hasattr(fit, "fit_data") else None
        masker_data = X_train_attr if X_train_attr is not None else X
        # Drop intercept column(s) if present so the feature count matches W.
        # statsmodels names the intercept "const" (from sm.add_constant) while
        # formulaic uses "Intercept"; checking only "Intercept" left a stray
        # "const" column that would mismatch W's length and raise inside
        # LinearExplainer. Use the full intercept-name set.
        if hasattr(masker_data, "columns"):
            _intercept_cols = [
                c for c in ("const", "Intercept", "intercept") if c in masker_data.columns
            ]
            if _intercept_cols:
                masker_data = masker_data.drop(columns=_intercept_cols)
        try:
            masker = shap.maskers.Independent(masker_data)
        except Exception:
            # Fall back to passing the training data directly (SHAP accepts it).
            masker = masker_data
        explainer = shap.LinearExplainer((W, b), masker)

        return explainer

    @staticmethod
    def _get_background_data(
        fit: "ModelFit",
        background: str,
        background_size: int,
        background_data: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Get background data for KernelExplainer.

        Args:
            fit: Fitted ModelFit object
            background: Sampling strategy ("sample" or "kmeans")
            background_size: Number of background samples
            background_data: Custom background data (overrides other params)

        Returns:
            Background data DataFrame

        Raises:
            ValueError: If training data not available and no custom background provided
        """
        # Custom background data provided
        if background_data is not None:
            return ShapEngine._prepare_data(fit, background_data)

        # Get training data
        X_train = fit.fit_data.get("X_train")
        if X_train is None:
            raise ValueError(
                "Training data not available in fit object. "
                "Provide background_data parameter for KernelExplainer."
            )

        # Remove Intercept column if present
        if "Intercept" in X_train.columns:
            X_train = X_train.drop(columns=["Intercept"])

        # Random sampling
        if background == "sample":
            if len(X_train) <= background_size:
                return X_train
            return X_train.sample(n=background_size, random_state=42)

        # K-means clustering
        elif background == "kmeans":
            from sklearn.cluster import KMeans

            n_rows = len(X_train)

            # F-026 fix: KMeans raises a raw sklearn ValueError
            # ("n_samples=... should be >= n_clusters=...") when the requested
            # number of clusters exceeds the number of available rows. On small
            # training sets (e.g. <100 rows with the default background_size of
            # 100) this would crash. Guard by clamping n_clusters to the number
            # of rows, and fall back to using the data directly as background
            # when there are too few rows to cluster meaningfully.
            if n_rows == 0:
                raise ValueError(
                    "Training data has 0 rows; cannot build kmeans background. "
                    "Provide background_data parameter for KernelExplainer."
                )

            if n_rows <= 1:
                warnings.warn(
                    f"kmeans background requested {background_size} clusters but "
                    f"only {n_rows} background row(s) are available; using the "
                    "data directly as background instead.",
                    UserWarning,
                    stacklevel=2,
                )
                return X_train

            n_clusters = background_size
            if n_clusters > n_rows:
                n_clusters = n_rows
                warnings.warn(
                    f"kmeans background requested {background_size} clusters but "
                    f"only {n_rows} background rows are available; clamping to "
                    f"{n_clusters} clusters.",
                    UserWarning,
                    stacklevel=2,
                )

            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(X_train)
            return pd.DataFrame(kmeans.cluster_centers_, columns=X_train.columns)

        else:
            raise ValueError(
                f"Unknown background method: {background}. Must be 'sample' or 'kmeans'"
            )

    @staticmethod
    def _format_shap_dataframe(
        shap_values: np.ndarray,
        X: pd.DataFrame,
        data: pd.DataFrame,
        base_value: float,
        predictions: np.ndarray,
        fit: "ModelFit",
    ) -> pd.DataFrame:
        """
        Format SHAP values into standard DataFrame structure.

        Args:
            shap_values: SHAP values array (n_samples, n_features)
            X: Preprocessed feature data
            data: Original data (for date column if present)
            base_value: Expected value (SHAP baseline)
            predictions: Model predictions
            fit: Fitted ModelFit object

        Returns:
            DataFrame with standardized SHAP output format
        """
        # Standard SHAP values are 2D: (n_samples, n_features)
        rows = []
        for i in range(len(X)):
            for j, var in enumerate(X.columns):
                row = {
                    "observation_id": i,
                    "variable": var,
                    "shap_value": shap_values[i, j],
                    "abs_shap": abs(shap_values[i, j]),
                    "feature_value": X.iloc[i, j],
                    "base_value": base_value,
                    "prediction": predictions[i],
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                }
                rows.append(row)

        df = pd.DataFrame(rows)

        # Add date column if present in original data
        if "date" in data.columns:
            date_map = {i: data.iloc[i]["date"] for i in range(len(data))}
            df["date"] = df["observation_id"].map(date_map)

        # Add custom model names if set
        if fit.model_name is not None:
            df["model"] = fit.model_name
        if fit.model_group_name is not None:
            df["model_group_name"] = fit.model_group_name

        return df

    @staticmethod
    def _check_additivity(shap_df: pd.DataFrame):
        """
        Verify SHAP values sum to prediction - base_value.

        Issues warning if additivity property violated (within numerical tolerance).

        Args:
            shap_df: SHAP DataFrame from _format_shap_dataframe

        Returns:
            None (issues warnings if additivity violated)
        """
        for obs_id in shap_df["observation_id"].unique():
            obs_data = shap_df[shap_df["observation_id"] == obs_id]

            shap_sum = obs_data["shap_value"].sum()
            base = obs_data["base_value"].iloc[0]
            pred = obs_data["prediction"].iloc[0]

            expected = pred - base
            diff = abs(shap_sum - expected)

            # Tolerance for numerical errors
            if diff > 1e-3:
                warnings.warn(
                    f"Observation {obs_id}: SHAP values don't sum to prediction.\n"
                    f"  SHAP sum: {shap_sum:.6f}\n"
                    f"  Expected (pred - base): {expected:.6f}\n"
                    f"  Difference: {diff:.6f}\n"
                    f"This may indicate numerical precision issues."
                )

    @staticmethod
    def explain_interactions(
        fit: "ModelFit",
        data: pd.DataFrame,
        background_size: int = 100,
        background: Literal["sample", "kmeans"] = "sample",
        background_data: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """
        Compute SHAP interaction values for model predictions.

        Interaction values show how pairs of features interact to affect predictions.
        Only works with TreeExplainer (tree-based models). Other model types will
        raise NotImplementedError.

        Args:
            fit: Fitted ModelFit object
            data: Data to explain (must contain all features)
            background_size: Number of background samples (for fallback methods)
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (optional)

        Returns:
            3D numpy array of shape (n_observations, n_features, n_features)
            where interaction_values[i, j, k] is the interaction between
            features j and k for observation i.

        Raises:
            ImportError: If shap package not installed
            NotImplementedError: If model type doesn't support interaction values
            ValueError: If training data not available

        Examples:
            >>> # Compute interaction values for tree model
            >>> spec = rand_forest().set_mode('regression')
            >>> fit = spec.fit(train_data, 'y ~ x1 + x2 + x3')
            >>> interactions = fit.explain_interactions(test_data)
            >>>
            >>> # Shape: (n_observations, n_features, n_features)
            >>> print(interactions.shape)  # e.g., (100, 3, 3)
            >>>
            >>> # Get interaction between x1 and x2 for first observation
            >>> x1_x2_interaction = interactions[0, 0, 1]
        """
        # Try importing shap
        try:
            import shap
        except ImportError:
            raise ImportError("SHAP package not installed. Install with: pip install shap>=0.43.0")

        # Same raw-path refusal as explain(), before the tree-model check,
        # so the error names the sensitivity alternatives.
        refuse_raw_path_explanation(fit)

        # Check model type - only tree models support interaction values
        model_type = fit.spec.model_type
        tree_models = ["rand_forest", "decision_tree", "boost_tree", "bag_tree", "cubist_rules"]

        if model_type not in tree_models:
            raise NotImplementedError(
                f"Interaction values only supported for tree-based models. "
                f"Model type '{model_type}' is not supported. "
                f"Supported models: {tree_models}"
            )

        # Prepare data
        X = ShapEngine._prepare_data(fit, data)

        # Create TreeExplainer
        model = fit.fit_data.get("model")
        if model is None:
            raise ValueError("Model object not found in fit_data. Cannot compute interactions.")

        explainer = shap.TreeExplainer(model)

        # Compute interaction values
        # TreeExplainer.shap_interaction_values returns (n_observations, n_features, n_features)
        interaction_values = explainer.shap_interaction_values(X)

        # Handle potential list output for multi-class. Unlike explain(), there
        # is no meaningful scalar aggregation of a full interaction matrix that
        # preserves the (n_obs, n_features, n_features) contract, so we keep the
        # first class but warn loudly rather than failing silently (parallel to
        # the F-091 fix in explain()). Callers needing per-class interactions
        # should call the underlying TreeExplainer directly.
        if isinstance(interaction_values, list):
            if len(interaction_values) > 1:
                warnings.warn(
                    f"Multi-class model produced {len(interaction_values)} sets of "
                    "interaction values; returning class 0 only. For per-class "
                    "interactions, call shap.TreeExplainer.shap_interaction_values "
                    "directly.",
                    UserWarning,
                    stacklevel=2,
                )
            interaction_values = interaction_values[0]

        return interaction_values
