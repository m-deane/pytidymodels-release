"""Splice chosen tuning parameters into a model, recipe, or workflow.

``finalize_model`` / ``finalize_recipe`` / ``finalize_workflow`` match
``tune::finalize_*``: a one-row parameter table (or a dict from
``select_best``) replaces ``tune()`` placeholders. ``fit_best`` selects the
best row, finalizes the workflow saved on the tuning results, and fits it on
the full training data the resamples were built from.

``fit_best`` does not reimplement ``last_fit``. ``last_fit`` still scores one
analysis/assessment split. Call it on the workflow ``finalize_workflow``
returns when the assessment set should be scored separately.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import is_dataclass, replace
from typing import Any, Dict, Optional, cast
import warnings

import numpy as np
import pandas as pd

from py_parsnip import ModelSpec
from py_recipes import Recipe

from .last_fit import _unresolved_tune_labels
from .tunable import _factory_param_names
from .tune import (
    TuneParameter,
    TuneResults,
    _coerce_integral,
    _recipe_steps,
    _split_recipe_param_key,
    _step_field_items,
    _update_workflow_params,
)

_BOOKKEEPING = {
    ".config",
    ".estimator",
    ".iter",
    ".metric",
    "effective_n",
    "id",
    "mean",
    "n",
    "sem",
    "std",
    "std_err",
}


def finalize_model(x: Any, parameters: Any) -> ModelSpec:
    """Replace ``tune()`` placeholders in a model specification.

    Args:
        x: A parsnip ``ModelSpec``.
        parameters: A dict or a one-row DataFrame. Keys are argument names
            (``penalty``) or the id passed to ``tune("id")``. Columns that
            ``select_best`` / ``show_best`` add (``.config``, ``mean``, …)
            are ignored. Recipe keys are ignored.

    Returns:
        A new model specification with those arguments set. ``x`` is unchanged.

    Raises:
        TypeError: ``x`` is not a model specification, or ``parameters`` is
            not a dict or one-row table.
        ValueError: A parameter table has more than one row.
    """
    if not isinstance(x, ModelSpec):
        raise TypeError(
            "x should be a parsnip model specification, not {0}.".format(type(x).__name__)
        )
    params = _rename_model_ids(x, _coerce_parameters(parameters))
    known = set(_arg_pairs(x.args))
    known.update(_factory_param_names(x))
    applied = {key: value for key, value in params.items() if key in known}
    if not applied:
        return x
    return x.set_args(**applied)


def finalize_recipe(x: Any, parameters: Any) -> Recipe:
    """Replace ``tune()`` placeholders in recipe steps.

    Args:
        x: A ``Recipe``.
        parameters: A dict or a one-row DataFrame. Explicit keys use the
            tuning name ``recipe_{index}_{field}``. A ``tune("id")`` id or a
            field name that is tunable on exactly one step also works.

    Returns:
        A new recipe. ``x`` is unchanged.
    """
    if not isinstance(x, Recipe):
        raise TypeError("x should be a recipe, not {0}.".format(type(x).__name__))
    params = _coerce_parameters(parameters)
    steps = list(x.steps)
    updates: Dict[int, Dict[str, Any]] = {}

    id_to_slot = {}
    field_hits: Dict[str, list] = {}
    for index, step in enumerate(steps):
        for name, value in _step_field_items(step):
            field_hits.setdefault(name, []).append(index)
            if isinstance(value, TuneParameter) and value.id:
                id_to_slot[value.id] = (index, name)

    for key, value in params.items():
        parsed = _split_recipe_param_key(key)
        if parsed is not None:
            index, attr = parsed
            if index < 0 or index >= len(steps):
                raise ValueError(
                    "recipe tuning index out of range for {0} steps: {1}".format(len(steps), index)
                )
            updates.setdefault(index, {})[attr] = value
            continue
        if key in id_to_slot:
            index, attr = id_to_slot[key]
            updates.setdefault(index, {})[attr] = value
            continue
        hits = field_hits.get(key, [])
        if len(hits) == 1:
            updates.setdefault(hits[0], {})[key] = value

    if not updates:
        return x

    new_steps = []
    for index, step in enumerate(steps):
        step_updates = updates.get(index)
        if not step_updates:
            new_steps.append(step)
            continue
        if not is_dataclass(step):
            raise TypeError(
                "Cannot finalize non-dataclass step {0} at index {1}".format(
                    type(step).__name__, index
                )
            )
        new_steps.append(replace(cast(Any, step), **step_updates))
    return replace(x, steps=new_steps)


def finalize_workflow(workflow: Any, best_params: Any) -> Any:
    """Finalize a workflow with the chosen parameters.

    Args:
        workflow: Workflow whose model or recipe still contains ``tune()``.
        best_params: Dict or one-row DataFrame from ``select_best`` /
            ``show_best``. ``tune()`` ids are rewritten to argument names and
            ``recipe_{index}_{field}`` keys before they are applied.

    Returns:
        A new workflow ready to fit. The original workflow is unchanged.
    """
    params = _rename_workflow_ids(workflow, _coerce_parameters(best_params))
    return _update_workflow_params(workflow, params)


def fit_best(
    x: Any,
    parameters: Any = None,
    metric: Optional[str] = None,
    verbose: bool = False,
) -> Any:
    """Fit the workflow at the best tuning parameters on the full training data.

    This is the shortcut for ``select_best`` → ``finalize_workflow`` →
    ``workflow.fit`` on the data the resamples were drawn from (the original
    frame stored on the first split). It does not score an assessment split;
    use ``last_fit`` for that.

    Args:
        x: A ``TuneResults`` from ``tune_grid``, ``fit_resamples``, or another
            tuning function that saved its workflow.
        parameters: Optional dict or one-row DataFrame of parameter values.
            When omitted, ``select_best(metric)`` chooses them. When supplied,
            ``metric`` is ignored.
        metric: Metric passed to ``select_best``. When omitted, the first
            metric in the results is used. Direction (minimize RMSE, maximize
            R-squared) is inferred the same way as ``select_best``.
        verbose: Print the chosen parameters and the number of rows fitted.

    Returns:
        The fitted workflow (``WorkflowFit``).

    Raises:
        TypeError: ``x`` is not a ``TuneResults``.
        ValueError: The workflow was not saved, no metric can be chosen, or a
            parameter is still marked ``tune()`` after finalizing.
    """
    if not isinstance(x, TuneResults):
        raise TypeError(
            "No fit_best exists for {0}. Pass TuneResults from tune_grid() "
            "or fit_resamples().".format(type(x).__name__)
        )
    workflow = x.workflow
    if workflow is None:
        raise ValueError(
            "fit_best() needs the workflow saved on the tuning results. "
            "tune_grid() and fit_resamples() store it automatically."
        )

    if parameters is None:
        chosen_metric = metric if metric is not None else _default_metric(x)
        parameters = x.select_best(chosen_metric)
        if verbose:
            _print_chosen(parameters, chosen_metric)
    elif metric is not None:
        warnings.warn(
            "metric is being ignored because parameters has been specified.",
            UserWarning,
            stacklevel=2,
        )

    final_wf = finalize_workflow(workflow, parameters)
    pending = _unresolved_tune_labels(final_wf)
    if pending:
        raise ValueError(
            "The parameter(s) {0} are still marked for tuning.".format(", ".join(pending))
        )

    data = _training_data_from_resamples(x.resamples)
    if verbose:
        print("Fitting using {0} data points...".format(len(data)))
    fitted = final_wf.fit(data)
    if verbose:
        print("Done.")
    return fitted


def _coerce_parameters(parameters: Any) -> Dict[str, Any]:
    if isinstance(parameters, pd.DataFrame):
        if len(parameters) != 1:
            raise ValueError(
                "The parameter table should have a single row, not {0}.".format(len(parameters))
            )
        raw = parameters.iloc[0].to_dict()
    elif isinstance(parameters, pd.Series):
        raw = parameters.to_dict()
    elif isinstance(parameters, Mapping):
        raw = dict(parameters)
    else:
        raise TypeError(
            "parameters must be a dict or a single-row DataFrame, not {0}.".format(
                type(parameters).__name__
            )
        )
    cleaned = {}
    for key, value in raw.items():
        if key in _BOOKKEEPING:
            continue
        cleaned[str(key)] = _plain_number(value)
    return cleaned


def _plain_number(value: Any) -> Any:
    value = _coerce_integral(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _rename_model_ids(spec: ModelSpec, params: Dict[str, Any]) -> Dict[str, Any]:
    id_to_name = {}
    for name, value in _arg_pairs(spec.args).items():
        if isinstance(value, TuneParameter) and value.id:
            id_to_name[value.id] = name
    return {id_to_name.get(key, key): value for key, value in params.items()}


def _rename_workflow_ids(workflow: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    id_to_key: Dict[str, str] = {}
    spec = getattr(workflow, "spec", None)
    if spec is not None:
        for name, value in _arg_pairs(getattr(spec, "args", None)).items():
            if isinstance(value, TuneParameter) and value.id:
                id_to_key[value.id] = name
    for index, step in enumerate(_recipe_steps(workflow)):
        for name, value in _step_field_items(step):
            if isinstance(value, TuneParameter) and value.id:
                id_to_key[value.id] = "recipe_{0}_{1}".format(index, name)
    return {id_to_key.get(key, key): value for key, value in params.items()}


def _arg_pairs(args: Any) -> Dict[str, Any]:
    if isinstance(args, Mapping):
        return dict(args)
    if isinstance(args, (list, tuple)):
        return {name: value for name, value in args}
    return {}


def _default_metric(results: TuneResults) -> str:
    frame = results.metrics
    if frame is None or len(frame) == 0:
        raise ValueError("fit_best() found no metrics to select from. Pass parameters= explicitly.")
    if "metric" in frame.columns:
        return str(frame["metric"].iloc[0])
    skip = {".config", ".resample", ".row", "id"}
    columns = [column for column in frame.columns if column not in skip]
    if not columns:
        raise ValueError("fit_best() found no metrics to select from. Pass parameters= explicitly.")
    return str(columns[0])


def _print_chosen(parameters: Any, metric: str) -> None:
    chosen = parameters
    if not isinstance(chosen, Mapping):
        chosen = _coerce_parameters(parameters)
    items = [(key, value) for key, value in dict(chosen).items() if key not in _BOOKKEEPING]
    if not items:
        return
    noun = "parameter was" if len(items) == 1 else "parameters were"
    print("Using {0} as the metric, the optimal {1}:".format(metric, noun))
    for key, value in items:
        print("  {0}: {1}".format(key, value))
    print()


def _training_data_from_resamples(resamples: Any) -> pd.DataFrame:
    if resamples is None:
        raise ValueError("fit_best() needs the resamples used during tuning.")
    try:
        splits = list(resamples)
    except TypeError as exc:
        raise ValueError("fit_best() could not read the tuning resamples.") from exc
    if not splits:
        raise ValueError("fit_best() needs at least one resample to recover the training data.")
    split = splits[0]
    inner = getattr(split, "split", None)
    data = getattr(inner, "data", None) if inner is not None else None
    if data is None:
        data = getattr(split, "data", None)
    if not isinstance(data, pd.DataFrame):
        raise ValueError(
            "fit_best() could not recover the full training data from the first resample."
        )
    return data
