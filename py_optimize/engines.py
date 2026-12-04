"""Names of the solvers ``py_optimize`` can run.

Importing this module does not import an optional solver.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import pandas as pd

_COLUMNS = ["engine", "kind", "applies_to", "extra", "available"]

_CORE = [
    {
        "engine": "auto",
        "kind": "dispatch",
        "applies_to": "any",
        "extra": "",
        "available": True,
    },
    {
        "engine": "differential_evolution",
        "kind": "search",
        "applies_to": "any",
        "extra": "",
        "available": True,
    },
    {
        "engine": "linprog",
        "kind": "exact",
        "applies_to": "linear",
        "extra": "",
        "available": True,
    },
    {
        "engine": "milp",
        "kind": "exact",
        "applies_to": "linear_integer",
        "extra": "",
        "available": True,
    },
]


# SciPy stays the core solver. These names run only from scalar optimize_inputs.
SCALAR_ENGINES = ("slsqp", "trust_constr", "tree_milp", "optuna", "cma")


def _module_installed(name: str) -> bool:
    """True when ``name`` can be imported. Does not import it."""
    return importlib.util.find_spec(name) is not None


def list_engines() -> pd.DataFrame:
    """One row per solver name.

    ``extra`` is empty for solvers that ship with SciPy. ``available`` is true
    when that solver can be called in this process. ``optuna`` and ``cma`` come
    from the ``[optimize]`` extra and are not imported here.
    """
    rows = list(_CORE)
    rows.extend(
        [
            {
                "engine": "slsqp",
                "kind": "local",
                "applies_to": "smooth",
                "extra": "",
                "available": True,
            },
            {
                "engine": "trust_constr",
                "kind": "local",
                "applies_to": "smooth",
                "extra": "",
                "available": True,
            },
            {
                "engine": "tree_milp",
                "kind": "exact",
                "applies_to": "piecewise_constant",
                "extra": "",
                "available": True,
            },
            {
                "engine": "optuna",
                "kind": "search",
                "applies_to": "any",
                "extra": "optimize",
                "available": _module_installed("optuna"),
            },
            {
                "engine": "cma",
                "kind": "search",
                "applies_to": "any",
                "extra": "optimize",
                "available": _module_installed("cma"),
            },
        ]
    )
    return pd.DataFrame(rows, columns=_COLUMNS)


def refuse_non_scalar(method: str) -> None:
    """Raise when a scalar-only engine is asked to search a non-scalar problem."""
    if method in SCALAR_ENGINES:
        raise ValueError(f"method={method!r} is only available for a scalar optimize_inputs search")


_TREE_MODELS = frozenset(
    {
        "decision_tree",
        "rand_forest",
        "extra_trees",
        "bag_tree",
        "boost_tree",
    }
)


def _model_spec(fit: Any) -> Any:
    """Return the parsnip spec on a spec, a model fit, or a workflow fit."""
    model_type = getattr(fit, "model_type", None)
    engine = getattr(fit, "engine", None)
    if isinstance(model_type, str) and isinstance(engine, str):
        return fit
    owners = (
        getattr(fit, "spec", None),
        getattr(getattr(fit, "fit", None), "spec", None),
        getattr(getattr(fit, "workflow", None), "spec", None),
    )
    for owner in owners:
        if isinstance(getattr(owner, "model_type", None), str):
            return owner
    return None


def surface_kind(fit: Any) -> str:
    """Classify the prediction surface of a stored fit.

    Tree and tree-ensemble specs are ``piecewise_constant``. A pygam
    ``gen_additive_mod`` is ``smooth``. ``linear_reg`` is ``linear``.
    Anything else, including a fit whose spec cannot be read, is ``unknown``.
    """
    spec = _model_spec(fit)
    if spec is None:
        return "unknown"
    model_type = getattr(spec, "model_type", None)
    engine = getattr(spec, "engine", None)
    if model_type in _TREE_MODELS:
        return "piecewise_constant"
    if model_type == "gen_additive_mod" and engine == "pygam":
        return "smooth"
    if model_type == "linear_reg":
        return "linear"
    return "unknown"
