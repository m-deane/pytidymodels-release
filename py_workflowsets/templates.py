"""In-memory workflow templates.

Curated setups return a :class:`~py_workflowsets.WorkflowSet`. They are Python
objects, not serialised recipe JSON. An engine whose optional dependency is
not installed is omitted with a ``UserWarning``.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any, Dict, List, Optional

from py_recipes import all_numeric, recipe
from py_workflowsets.workflowset import WorkflowSet


def list_templates() -> List[Dict[str, str]]:
    """Return the public template catalogue.

    Each entry has ``id``, ``name``, and ``description``.
    """
    return [
        {
            "id": "core_tabular",
            "name": "Core tabular",
            "description": (
                "Linear regression, XGBoost, LightGBM, CatBoost, and RuleFit "
                "on a leak-safe normalised recipe."
            ),
        },
        {
            "id": "hybrid_ts",
            "name": "Hybrid TS",
            "description": (
                "lm_boost, arima_boost, lm_gam, and gam_boost with target lags "
                "and leak-safe normalisation."
            ),
        },
    ]


def _dependency_available(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
    except ImportError:
        return False
    return True


def _skip(template_id: str, label: str, module_name: str) -> None:
    warnings.warn(
        f"{template_id}: skipping {label} because optional dependency "
        f"'{module_name}' is not installed.",
        UserWarning,
        stacklevel=3,
    )


def _require_models(template_id: str, models: Dict[str, Any]) -> Dict[str, Any]:
    if models:
        return models
    raise ValueError(
        f"{template_id}: every engine was skipped because its optional "
        "dependency is not installed. Install the missing packages and retry."
    )


def core_tabular_workflowset(
    formula: str,
    trees: int = 100,
    tree_depth: int = 4,
    learn_rate: float = 0.1,
    include_rule_fit: bool = True,
) -> WorkflowSet:
    """Build the Core tabular template.

    Models: ``linear_reg`` (always), plus ``boost_tree`` engines xgboost,
    lightgbm, and catboost, plus ``rule_fit``, when their packages import.
    The recipe normalises numeric predictors only (the outcome is excluded).

    Parameters
    ----------
    formula:
        R-style formula stored on the recipe, for example ``"y ~ ."``.
    trees, tree_depth, learn_rate:
        Shared boosting hyperparameters.
    include_rule_fit:
        When True, include RuleFit if ``imodels`` imports.
    """
    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError(f"formula must be an R-style string, got {formula!r}")

    from py_parsnip.models.boost_tree import boost_tree
    from py_parsnip.models.linear_reg import linear_reg

    rec = recipe(formula).step_normalize()
    models: Dict[str, Any] = {"linear_reg": linear_reg()}

    for engine, module_name in (
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("catboost", "catboost"),
    ):
        if not _dependency_available(module_name):
            _skip("core_tabular", f"boost_tree/{engine}", module_name)
            continue
        models[engine] = boost_tree(
            trees=trees, tree_depth=tree_depth, learn_rate=learn_rate
        ).set_engine(engine)

    if include_rule_fit:
        if not _dependency_available("imodels"):
            _skip("core_tabular", "rule_fit", "imodels")
        else:
            from py_parsnip.models.rule_fit import rule_fit

            models["rule_fit"] = rule_fit(max_rules=10, tree_depth=min(tree_depth, 3))

    return WorkflowSet.from_cross(
        recipes={"normalize": rec},
        models=_require_models("core_tabular", models),
    )


def hybrid_ts_workflowset(
    formula: str,
    date_column: Optional[str] = None,
    trees: int = 100,
    tree_depth: int = 3,
    learn_rate: float = 0.1,
    lags: Optional[List[int]] = None,
    *,
    date_col: Optional[str] = None,
) -> WorkflowSet:
    """Build the Hybrid TS template.

    Models: ``lm_boost``, ``arima_boost``, ``lm_gam``, ``gam_boost``, each
    skipped when its optional dependency is missing. Lags use
    ``all_numeric()`` so the outcome is lagged on multivariate series; the
    following normalisation uses the predictors-only default.

    Parameters
    ----------
    formula:
        R-style formula, for example ``"y ~ ."``.
    date_column:
        Name of the datetime column. Stamped onto each model spec.
    trees, tree_depth, learn_rate:
        Shared stage-2 boosting hyperparameters (explicit, not the auto sentinel).
    lags:
        Lag periods. Default ``[1, 7]``.
    date_col:
        Deprecated alias for ``date_column``. Emits :class:`DeprecationWarning`.
    """
    from dataclasses import replace
    from py_backtest.vintage_utils import _resolve_date_column

    date_column = _resolve_date_column(
        "hybrid_ts_workflowset()", date_column, date_col, required=True
    )

    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError(f"formula must be an R-style string, got {formula!r}")
    if not isinstance(date_column, str) or not date_column:
        raise ValueError(f"date_column must be a non-empty string, got {date_column!r}")

    lag_periods = [1, 7] if lags is None else list(lags)
    rec = recipe(formula).step_lag(all_numeric(), lags=lag_periods).step_normalize()

    models: Dict[str, Any] = {}
    xgb_ok = _dependency_available("xgboost")
    gam_ok = _dependency_available("pygam")

    if xgb_ok:
        from py_parsnip.models.arima_boost import arima_boost
        from py_parsnip.models.lm_boost import lm_boost

        models["lm_boost"] = replace(
            lm_boost(trees=trees, tree_depth=tree_depth, learn_rate=learn_rate),
            date_col=date_column,
        )
        models["arima_boost"] = replace(
            arima_boost(
                non_seasonal_ar=1,
                trees=trees,
                tree_depth=tree_depth,
                learn_rate=learn_rate,
            ),
            date_col=date_column,
        )
    else:
        _skip("hybrid_ts", "lm_boost", "xgboost")
        _skip("hybrid_ts", "arima_boost", "xgboost")

    if gam_ok:
        from py_parsnip.models.lm_gam import lm_gam

        models["lm_gam"] = replace(lm_gam(n_splines=6), date_col=date_column)
    else:
        _skip("hybrid_ts", "lm_gam", "pygam")

    if gam_ok and xgb_ok:
        from py_parsnip.models.gam_boost import gam_boost

        models["gam_boost"] = replace(
            gam_boost(
                n_splines=6,
                trees=trees,
                tree_depth=tree_depth,
                learn_rate=learn_rate,
                select_features=False,
            ),
            date_col=date_column,
        )
    elif not (gam_ok and xgb_ok):
        missing = "pygam" if not gam_ok else "xgboost"
        _skip("hybrid_ts", "gam_boost", missing)

    return WorkflowSet.from_cross(
        recipes={"lags_normalize": rec},
        models=_require_models("hybrid_ts", models),
    )


def workflowset_from_template(
    template_id: str,
    formula: str,
    date_column: Optional[str] = None,
    *,
    date_col: Optional[str] = None,
    **kwargs: Any,
) -> WorkflowSet:
    """Dispatch ``template_id`` to the matching builder.

    ``date_col`` is a deprecated alias for ``date_column``.
    """
    from py_backtest.vintage_utils import _resolve_date_column

    date_column = _resolve_date_column(
        "workflowset_from_template()", date_column, date_col, required=False
    )
    if template_id == "core_tabular":
        return core_tabular_workflowset(formula, **kwargs)
    if template_id == "hybrid_ts":
        if date_column is None:
            raise ValueError("hybrid_ts requires date_column")
        return hybrid_ts_workflowset(formula, date_column, **kwargs)
    known = ", ".join(item["id"] for item in list_templates())
    raise ValueError(f"Unknown template_id {template_id!r}. Known templates: {known}")
