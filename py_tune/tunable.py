"""Declare which arguments of a model, recipe step, or workflow are tunable.

``tunable()`` follows ``parsnip::tunable.model_spec``: it lists parameters
that have a dials-style range, not only the ones currently marked with
``tune()``. Ranges come from the same tables ``tune_random`` uses.
``_discover_tunables_from_workflow`` still scans for ``tune()`` markers when
a search is launched.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import is_dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

import py_parsnip
from py_parsnip import ModelSpec
from py_recipes import Recipe
from py_workflows import Workflow

from .tune import (
    TuneParameter,
    _DEFAULT_PARAM_RANGES,
    _RECIPE_PARAM_RANGES,
    _recipe_steps,
    _step_field_items,
)

_COLUMNS = ["name", "call_info", "source", "component", "component_id"]
_SKIP_FACTORY_PARAMS = {"engine"}


def tunable(x: Any) -> pd.DataFrame:
    """List tunable arguments of a model spec, recipe step, recipe, or workflow.

    Args:
        x: A parsnip ``ModelSpec``, a recipe step, a ``Recipe``, or a
            ``Workflow``.

    Returns:
        DataFrame with columns ``name``, ``call_info``, ``source``,
        ``component``, and ``component_id``. ``call_info`` is a dict
        ``{"pkg": "py_tune", "fun": <name>, ...range...}`` or ``None`` when a
        ``tune()`` marker has no default range. ``source`` is ``"model_spec"``
        or ``"recipe"``.

    Examples:
        >>> from py_parsnip import linear_reg
        >>> from py_tune import tunable
        >>> tunable(linear_reg())["name"].tolist()
        ['penalty', 'mixture']
    """
    if isinstance(x, ModelSpec):
        rows = _model_rows(x)
    elif isinstance(x, Workflow):
        rows = _workflow_rows(x)
    elif isinstance(x, Recipe):
        rows = _recipe_rows(x)
    elif _is_step(x):
        rows = _step_rows(x, component_id="step")
    else:
        raise TypeError(
            "tunable() expects a model specification, recipe step, recipe, or workflow, "
            "got {0}.".format(type(x).__name__)
        )
    return pd.DataFrame(rows, columns=_COLUMNS)


def _workflow_rows(workflow: Workflow) -> List[dict]:
    rows: List[dict] = []
    spec = getattr(workflow, "spec", None)
    if isinstance(spec, ModelSpec):
        rows.extend(_model_rows(spec))
    preprocessor = getattr(workflow, "preprocessor", None)
    if isinstance(preprocessor, Recipe):
        rows.extend(_recipe_rows(preprocessor))
    else:
        for index, step in enumerate(_recipe_steps(workflow)):
            rows.extend(_step_rows(step, component_id="step_{0}".format(index)))
    return rows


def _recipe_rows(recipe: Recipe) -> List[dict]:
    rows: List[dict] = []
    for index, step in enumerate(recipe.steps):
        rows.extend(_step_rows(step, component_id="step_{0}".format(index)))
    return rows


def _model_rows(spec: ModelSpec) -> List[dict]:
    main_names = _factory_param_names(spec)
    args = _arg_map(spec)
    rows: List[dict] = []
    seen = set()
    for name in main_names:
        info = _call_info(name, _DEFAULT_PARAM_RANGES)
        marked = isinstance(args.get(name), TuneParameter)
        if info is None and not marked:
            continue
        rows.append(_row(name, info, "model_spec", spec.model_type, "main"))
        seen.add(name)
    for name, value in args.items():
        if name in seen:
            continue
        info = _call_info(name, _DEFAULT_PARAM_RANGES)
        if info is None and not isinstance(value, TuneParameter):
            continue
        rows.append(_row(name, info, "model_spec", spec.model_type, "engine"))
    return rows


def _step_rows(step: Any, component_id: str) -> List[dict]:
    component = type(step).__name__
    rows = []
    for name, value in _step_field_items(step):
        info = _call_info(name, _RECIPE_PARAM_RANGES)
        if info is None:
            info = _call_info(name, _DEFAULT_PARAM_RANGES)
        if info is None and not isinstance(value, TuneParameter):
            continue
        rows.append(_row(name, info, "recipe", component, component_id))
    return rows


def _row(
    name: str,
    call_info: Optional[Dict[str, Any]],
    source: str,
    component: str,
    component_id: str,
) -> dict:
    return {
        "name": name,
        "call_info": call_info,
        "source": source,
        "component": component,
        "component_id": component_id,
    }


def _call_info(name: str, table: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    spec = table.get(name)
    if spec is None:
        return None
    info: Dict[str, Any] = {"pkg": "py_tune", "fun": name}
    info.update(spec)
    return info


def _factory_param_names(spec: ModelSpec) -> List[str]:
    factory = getattr(py_parsnip, spec.model_type, None)
    if factory is None or not callable(factory):
        return []
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return []
    names = []
    for name, param in signature.parameters.items():
        if name in _SKIP_FACTORY_PARAMS:
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        names.append(name)
    return names


def _arg_map(spec: ModelSpec) -> Dict[str, Any]:
    args = getattr(spec, "args", None)
    if isinstance(args, Mapping):
        return dict(args)
    if isinstance(args, (list, tuple)):
        return {name: value for name, value in args}
    return {}


def _is_step(obj: Any) -> bool:
    return is_dataclass(obj) and callable(getattr(obj, "prep", None))
