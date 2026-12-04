"""
Curated default recipes and starter model-set bundles.

``get_default_recipe`` maps a ``model_type`` string onto a preprocessing
*family* (scale-sensitive parametric/distance models, tree/boosting models,
raw-path time series engines, or trivial baselines) and builds a genuinely
runnable :class:`~py_recipes.recipe.Recipe` appropriate for that family --
e.g. ``linear_reg`` gets ``step_normalize`` + ``step_dummy``, ``decision_tree``
gets only ``step_dummy`` + ``step_naomit`` (no scaling), and raw-path time
series engines (``arima_reg``, ``exp_smoothing``, ...) get just
``step_naomit`` since date handling and value modeling happen inside the
engine's own ``fit_raw`` path, not the mold/forge/recipe path.

``STARTER_MODEL_SETS`` + ``build_starter_model_set`` resolve a curated,
named bundle of model types (e.g. ``"quick_baseline"``) into the
``{name: ModelSpec}`` dict shape ``WorkflowSet.from_cross(models=...)``
expects, so a user can go from a bundle name to a runnable WorkflowSet in
one call.

Both lookups (``MODEL_FAMILIES`` and ``STARTER_MODEL_SETS``) are plain dicts
-- extending coverage to additional model types or adding new bundles is a
matter of adding entries, not touching the dispatch logic.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from py_recipes import all_nominal_predictors, all_numeric_predictors, recipe
from py_recipes.recipe import Recipe

try:
    from py_parsnip.model_spec import ModelSpec
except ImportError:  # pragma: no cover - only during partial/circular imports
    ModelSpec = Any  # type: ignore

# NOTE: this module lives in py_workflows (Layer 4), not py_parsnip (Layer 2),
# even though it is model-type-driven. It needs both py_parsnip (model
# factories/ModelSpec) and py_recipes (Recipe/selectors) at import time, and
# per the project's layered architecture (see tests/test_architecture/
# test_dependencies.py + CLAUDE.md) only Layer 4+ may depend on both of
# those simultaneously -- py_parsnip must depend only on py_hardhat.


# ---------------------------------------------------------------------------
# Model-type -> preprocessing family
# ---------------------------------------------------------------------------

# "scale_sensitive": parametric / distance-based models where unscaled
#   predictors and raw categoricals actively hurt or break the fit
#   (coefficient magnitude comparability, gradient conditioning, distance
#   metrics). Gets: naomit -> normalize(numeric predictors) -> dummy(nominal).
# "tree": tree/boosting/rule-based models that split on raw feature values,
#   so scaling is a no-op for the model but raw string categoricals still
#   break sklearn/xgboost/lightgbm fits. Gets: naomit -> dummy(nominal).
# "ts_raw": raw-path (fit_raw) time series engines. The engine itself parses
#   the date column and models the value series; running normalize/dummy
#   through the mold/forge-style Recipe would fight the engine's own date
#   handling. Gets: naomit only.
# "baseline": trivial constant/naive baselines. Gets: naomit only.
MODEL_FAMILIES: Dict[str, str] = {
    # Baseline
    "null_model": "baseline",
    "naive_reg": "baseline",
    "manual_reg": "baseline",
    # Linear/GLM
    "linear_reg": "scale_sensitive",
    "poisson_reg": "scale_sensitive",
    "gen_additive_mod": "scale_sensitive",
    "glm": "scale_sensitive",
    # Robust/Quantile
    "bayesian_ridge": "scale_sensitive",
    "huber_reg": "scale_sensitive",
    "quantile_reg": "scale_sensitive",
    "robust_reg": "scale_sensitive",
    # Tree
    "decision_tree": "tree",
    "rand_forest": "tree",
    "bag_tree": "tree",
    "extra_trees": "tree",
    # Boosting
    "boost_tree": "tree",
    # SVM (distance/margin-based -> scale sensitive)
    "svm_rbf": "scale_sensitive",
    "svm_linear": "scale_sensitive",
    "svm_poly": "scale_sensitive",
    # Other
    "nearest_neighbor": "scale_sensitive",
    "mars": "tree",
    "mlp": "scale_sensitive",
    "naive_bayes": "tree",
    # Time Series (raw path)
    "arima_reg": "ts_raw",
    "dynamic_reg": "ts_raw",
    "prophet_reg": "ts_raw",
    "neural_prophet_reg": "ts_raw",
    "exp_smoothing": "ts_raw",
    "seasonal_reg": "ts_raw",
    "varmax_reg": "ts_raw",
    "tbats_reg": "ts_raw",
    "theta_reg": "ts_raw",
    "croston_reg": "ts_raw",
    "stl_reg": "ts_raw",
    "auto_ces": "ts_raw",
    "auto_theta": "ts_raw",
    "sarimax_reg": "ts_raw",  # deprecated, kept for completeness
    # Hybrid TS (TS engine + boosted residuals -> light tree-style recipe)
    "arima_boost": "tree",
    "prophet_boost": "tree",
    "hybrid_model": "tree",
    "lm_boost": "tree",
    "stl_boost": "tree",
    "ets_boost": "tree",
    "gam_boost": "tree",
    "lm_gam": "scale_sensitive",
    # Panel
    "panel_reg": "scale_sensitive",
    # Recursive
    "recursive_reg": "ts_raw",
    "window_reg": "ts_raw",
    # Special
    "rule_fit": "tree",
    "pls": "scale_sensitive",
    # Bayesian
    "poisson_bayes": "scale_sensitive",
    "logistic_bayes": "scale_sensitive",
    # Causal
    "causal_forest": "tree",
    "tlearner_reg": "tree",
    "slearner_reg": "tree",
    "xlearner_reg": "tree",
    "rlearner_reg": "tree",
}

DEFAULT_FAMILY = "scale_sensitive"


def get_recipe_family(model_type: str) -> str:
    """Resolve ``model_type`` to a preprocessing family name.

    Unmapped model types fall back to ``DEFAULT_FAMILY`` (the safest generic
    default: impute-safe, scaled, dummy-encoded predictors) rather than
    raising, so new model types work out of the box even before an explicit
    entry is added to ``MODEL_FAMILIES``.
    """
    return MODEL_FAMILIES.get(model_type, DEFAULT_FAMILY)


# ---------------------------------------------------------------------------
# Per-family recipe builders
# ---------------------------------------------------------------------------


def _build_scale_sensitive_recipe(formula: str, data: pd.DataFrame) -> Recipe:
    rec = recipe(formula, data)
    rec = rec.step_naomit()
    rec = rec.step_normalize(all_numeric_predictors())
    rec = rec.step_dummy(all_nominal_predictors())
    return rec


def _build_tree_recipe(formula: str, data: pd.DataFrame) -> Recipe:
    rec = recipe(formula, data)
    rec = rec.step_naomit()
    rec = rec.step_dummy(all_nominal_predictors())
    return rec


def _build_minimal_recipe(formula: str, data: pd.DataFrame) -> Recipe:
    rec = recipe(formula, data)
    rec = rec.step_naomit()
    return rec


_FAMILY_RECIPE_BUILDERS: Dict[str, Callable[[str, pd.DataFrame], Recipe]] = {
    "scale_sensitive": _build_scale_sensitive_recipe,
    "tree": _build_tree_recipe,
    "ts_raw": _build_minimal_recipe,
    "baseline": _build_minimal_recipe,
}

# Human-readable step summary per family, for surfacing in metadata/docs
# without having to build a real Recipe against real data.
FAMILY_STEP_SUMMARY: Dict[str, List[str]] = {
    "scale_sensitive": [
        "step_naomit()",
        "step_normalize(all_numeric_predictors())",
        "step_dummy(all_nominal_predictors())",
    ],
    "tree": [
        "step_naomit()",
        "step_dummy(all_nominal_predictors())",
    ],
    "ts_raw": [
        "step_naomit()",
    ],
    "baseline": [
        "step_naomit()",
    ],
}


def describe_default_recipe_steps(model_type: str) -> List[str]:
    """Return the ordered step-name summary for ``model_type``'s default recipe.

    Does not require data -- unlike ``get_default_recipe``, this only reports
    which family/steps would be applied, for use in docs/metadata surfaces.
    """
    family = get_recipe_family(model_type)
    return list(FAMILY_STEP_SUMMARY[family])


def get_default_recipe(model_type: str, data: pd.DataFrame, formula: str) -> Recipe:
    """Build a genuinely runnable default :class:`Recipe` for ``model_type``.

    Args:
        model_type: Model type string (e.g. ``"linear_reg"``, ``"boost_tree"``,
            ``"arima_reg"``). Looked up in ``MODEL_FAMILIES``; unmapped types
            fall back to ``DEFAULT_FAMILY``.
        data: Template/training DataFrame. Passed straight to
            ``py_recipes.recipe(formula, data)`` so the recipe is
            outcome-context-aware (selectors like ``all_numeric_predictors()``
            correctly exclude the outcome column parsed from ``formula``).
        formula: R-style formula string, e.g. ``"sales ~ ."`` or
            ``"sales ~ price + promo"``.

    Returns:
        An unfitted ``Recipe`` -- call ``.prep(data)`` then ``.bake(data)``
        (or hand it to ``Workflow.add_recipe(...)``) to run it.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}")
    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError(f"formula must be an R-style formula string like 'y ~ .', got {formula!r}")

    family = get_recipe_family(model_type)
    builder = _FAMILY_RECIPE_BUILDERS[family]
    return builder(formula, data)


# ---------------------------------------------------------------------------
# Starter model-set bundles
# ---------------------------------------------------------------------------

# Curated, named bundles of model_type strings spanning distinct families --
# a quick way to get a runnable WorkflowSet without hand-picking models.
STARTER_MODEL_SETS: Dict[str, List[str]] = {
    "quick_baseline": ["null_model", "naive_reg", "exp_smoothing"],
    "non_recursive": ["exp_smoothing", "arima_reg", "boost_tree"],
    "classical_ml": ["linear_reg", "decision_tree", "rand_forest", "boost_tree"],
    "distance_based": ["nearest_neighbor", "svm_rbf", "svm_linear"],
    "ts_classical": ["arima_reg", "exp_smoothing", "theta_reg", "croston_reg"],
}


def _resolve_model_factory(model_type: str) -> Callable[..., "ModelSpec"]:
    try:
        module = importlib.import_module(f"py_parsnip.models.{model_type}")
    except ImportError as exc:
        raise ValueError(f"No model factory module found for model_type={model_type!r}") from exc
    factory = getattr(module, model_type, None)
    if factory is None:
        raise ValueError(
            f"py_parsnip.models.{model_type} has no factory function named {model_type!r}"
        )
    return factory


def build_starter_model_set(
    name: str,
    overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, "ModelSpec"]:
    """Resolve a ``STARTER_MODEL_SETS`` name into ``{model_type: ModelSpec}``.

    The returned dict is exactly the shape ``WorkflowSet.from_cross(models=...)``
    accepts (dict format: keys become workflow names).

    Args:
        name: Key into ``STARTER_MODEL_SETS``.
        overrides: Optional ``{model_type: {kwarg: value}}`` passed through to
            that model's factory function (e.g. to change ``engine=`` or a
            hyperparameter for one model in the bundle).

    Returns:
        Dict of ``{model_type: ModelSpec}``.

    Example:
        >>> models = build_starter_model_set("quick_baseline")
        >>> from py_workflowsets import WorkflowSet
        >>> wf_set = WorkflowSet.from_cross(formulas=["value ~ date"], models=models)
    """
    if name not in STARTER_MODEL_SETS:
        raise ValueError(
            f"Unknown starter model set {name!r}. Available: {sorted(STARTER_MODEL_SETS)}"
        )

    overrides = overrides or {}
    resolved: Dict[str, "ModelSpec"] = {}
    for model_type in STARTER_MODEL_SETS[name]:
        factory = _resolve_model_factory(model_type)
        kwargs = overrides.get(model_type, {})
        resolved[model_type] = factory(**kwargs)
    return resolved
