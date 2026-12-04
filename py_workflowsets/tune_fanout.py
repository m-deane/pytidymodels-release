"""Tune fan-out helpers for WorkflowSet parallel py_tune dispatch.

LIB-GOD-WFSET slice 4: extracted from ``workflowset.py``. The public
``WorkflowSet.tune_*`` methods and ``_tune_workflows_parallel`` stay on
the dataclass and construct ``WorkflowSetResults``. ``workflowset.py``
re-exports the helper names so in-tree private imports stay valid.

This module owns the per-workflow broadcast / fan-out cluster that does
**not** construct ``WorkflowSetResults`` (circular-import risk if that
construction moved here):

* ``_per_workflow_dict`` — shared-or-per-workflow value → ``{wflow_id: value}``
* ``_build_tune_work_items`` — resolve param_info + per-workflow kwargs
* ``_collect_tune_parallel_results`` — pair worker returns with work items
* ``_run_tune_workflows_parallel`` — ``parallel_map`` fan-out + collect

``WorkflowSetResults.desirability()`` / ``pareto()`` method bodies stay
in ``workflowset.py``. Ranking helpers live in ``ranking.py`` (slice 1);
the Derringer ramp lives in ``derringer.py`` (slice 2); backtest
alignment lives in ``backtest_align.py`` (slice 3).

The public WorkflowSet API is unchanged.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from .parallel_utils import format_parallel_info, parallel_map, validate_n_jobs

TuneWorkItem = Tuple[str, Any, Any, Any, Dict[str, Any]]
TuneWorkerReturn = Tuple[Optional[Dict[str, Any]], Optional[str]]


def _per_workflow_dict(workflow_ids: Iterable[str], value: Any) -> Dict[str, Any]:
    """Resolve a shared-or-per-workflow value into a ``{wflow_id: value}`` dict.

    Mirrors ``tune_grid()``/``tune_bayes()``'s existing convention: a dict
    whose keys intersect ``workflow_ids`` is treated as already
    per-workflow (one entry per workflow); anything else (including a
    plain dict that isn't keyed by wflow_id, e.g. a shared param_info
    spec) is broadcast to every workflow unchanged.
    """
    ids = list(workflow_ids)
    if isinstance(value, dict) and set(value.keys()) & set(ids):
        return value
    return {wf_id: value for wf_id in ids}


def _build_tune_work_items(
    workflows: Mapping[str, Any],
    resamples: Any,
    param_info: Any,
    per_workflow_kwargs: Optional[Mapping[str, Dict[str, Any]]] = None,
) -> List[TuneWorkItem]:
    """Resolve param_info broadcast and build parallel work items.

    Each item is ``(wf_id, wf, resamples, param_info, extra_kwargs)``.
    """
    param_infos = _per_workflow_dict(workflows.keys(), param_info)
    per_workflow_kwargs = per_workflow_kwargs or {}
    # A per-workflow dict that omits a workflow means "no tunables of its own",
    # not "give it the whole dict": fall back to an empty spec so the workflow
    # is dropped rather than handed other workflows' parameters.
    unkeyed = [wf_id for wf_id in workflows if wf_id not in param_infos]
    if unkeyed:
        warnings.warn(
            f"param_info is keyed per workflow but has no entry for {unkeyed}; "
            "those workflows get an empty param_info and will not be tuned.",
            UserWarning,
            stacklevel=3,
        )
    return [
        (
            wf_id,
            wf,
            resamples,
            param_infos.get(wf_id, {}),
            per_workflow_kwargs.get(wf_id, {}),
        )
        for wf_id, wf in workflows.items()
    ]


def _collect_tune_parallel_results(
    work_items: Iterable[Any],
    results: Iterable[TuneWorkerReturn],
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Pair work items with worker ``(result_dict, error_msg)`` returns.

    ``work_items[0]`` is always ``wflow_id``. Failed workflows are
    dropped with a warning and recorded in ``errors_by_id``. Does **not**
    construct ``WorkflowSetResults``.
    """
    all_results: List[Dict[str, Any]] = []
    errors_by_id: Dict[str, str] = {}
    for item, (result_dict, error_msg) in zip(work_items, results):
        wf_id = item[0]
        if error_msg:
            print(f"Warning: {error_msg}")
            errors_by_id[wf_id] = error_msg
            continue
        all_results.append(result_dict)
    return all_results, errors_by_id


def _run_tune_workflows_parallel(
    workflows: Mapping[str, Any],
    tune_fn: Callable,
    resamples: Any,
    param_info: Any,
    call_kwargs: Dict[str, Any],
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    desc: str = "Tuning workflows",
    per_workflow_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Shared per-workflow parallel-fan-out driver for py_tune methods.

    Mirrors ``tune_grid()``/``tune_bayes()``'s structure: workflow-level
    parallelism via ``parallel_map`` (``n_jobs`` scales across workflows,
    not just the inner search), a per-workflow ``param_info`` dict is
    honoured (see ``_per_workflow_dict``), each per-workflow call runs
    with ``n_jobs=1`` to avoid nested parallelism, and a failing
    workflow is dropped with a warning rather than crashing the whole
    set.

    Returns ``(all_results, errors_by_id)``. Does **not** construct
    ``WorkflowSetResults`` — the ``WorkflowSet._tune_workflows_parallel``
    method stays the orchestrator that wraps these lists.
    """
    work_items = _build_tune_work_items(workflows, resamples, param_info, per_workflow_kwargs)

    effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=verbose)
    if verbose:
        info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
        print(f"{desc}: {info}...")

    def tune_workflow(args):
        wf_id_i, wf_i, resamples_i, param_info_i, extra_kwargs_i = args
        try:
            merged_kwargs = {**call_kwargs, **extra_kwargs_i}
            tune_results = tune_fn(
                wf_i, resamples_i, param_info=param_info_i, n_jobs=1, **merged_kwargs
            )
            metrics_df = tune_results.collect_metrics()
            metrics_df["wflow_id"] = wf_id_i
            return (
                {"wflow_id": wf_id_i, "tune_results": tune_results, "metrics": metrics_df},
                None,
            )
        except Exception as e:
            return (None, f"Workflow '{wf_id_i}' failed: {str(e)}")

    results = parallel_map(
        tune_workflow, work_items, n_jobs=effective_n_jobs, verbose=verbose, desc=desc
    )
    return _collect_tune_parallel_results(work_items, results)
