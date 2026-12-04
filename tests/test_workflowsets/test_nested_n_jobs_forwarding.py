"""WorkflowSet.fit_nested spends n_jobs where the pools do not nest.

One workflow forwards n_jobs into Workflow.fit_nested, so the per-group
fan-out and the 120-group cap both run. Several workflows keep that inner
fit sequential and use n_jobs on the outer pool.
"""

import importlib
import warnings

import numpy as np
import pandas as pd

workflow_mod = importlib.import_module("py_workflows.workflow")
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.parallel_utils import (
    MAX_WORKERS_LARGE_GROUPS,
    OOM_GROUP_THRESHOLD,
)
from py_workflowsets import WorkflowSet
import py_workflowsets.workflowset as workflowset_mod
import py_workflows.parallel_utils as parallel_utils


def _panel(n_groups: int, n_per_group: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    x = np.arange(n_per_group, dtype=float)
    for g in range(n_groups):
        frames.append(
            pd.DataFrame(
                {
                    "group_id": f"g{g:04d}",
                    "trend": x,
                    "y": 2.0 * x + g + rng.normal(0, 0.1, n_per_group),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _one(formula="y ~ trend"):
    return workflow().add_formula(formula).add_model(linear_reg())


def test_single_workflow_forwards_n_jobs(monkeypatch):
    captured = []
    real = workflow_mod.Workflow.fit_nested

    def spy(self, *args, **kwargs):
        captured.append(kwargs.get("n_jobs"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(workflow_mod.Workflow, "fit_nested", spy)
    wf_set = WorkflowSet.from_workflows([_one()], ids=["only"])
    wf_set.fit_nested(_panel(4), group_col="group_id", n_jobs=2)
    assert captured == [2]


def test_several_workflows_keep_inner_fit_sequential(monkeypatch):
    captured = []
    real = workflow_mod.Workflow.fit_nested

    def spy(self, *args, **kwargs):
        captured.append(kwargs.get("n_jobs"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(workflow_mod.Workflow, "fit_nested", spy)

    # The outer pool is a loky process pool, so an in-process method spy
    # never sees the worker calls. Record the worker count handed to
    # parallel_map, then run those same workers in this process.
    outer = {}
    real_map = workflowset_mod.parallel_map

    def map_in_process(func, items, n_jobs=1, **kwargs):
        items_list = list(items)
        outer["n_jobs"] = n_jobs
        outer["inner"] = [item[-1] for item in items_list]
        return real_map(func, items_list, n_jobs=1, **kwargs)

    monkeypatch.setattr(workflowset_mod, "parallel_map", map_in_process)
    wf_set = WorkflowSet.from_workflows([_one(), _one()], ids=["a", "b"])
    wf_set.fit_nested(_panel(3), group_col="group_id", n_jobs=2)
    assert outer["n_jobs"] == 2
    assert outer["inner"] == [1, 1]
    assert captured == [1, 1]


def test_single_workflow_large_panel_uses_group_cap(monkeypatch):
    monkeypatch.setattr(parallel_utils, "get_cpu_count", lambda: 8)
    captured = {}
    real = workflow_mod.validate_n_jobs

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        if kwargs.get("group_count") is not None:
            captured["result"] = result
            captured["group_count"] = kwargs.get("group_count")
        return result

    monkeypatch.setattr(workflow_mod, "validate_n_jobs", spy)
    n_groups = OOM_GROUP_THRESHOLD
    wf_set = WorkflowSet.from_workflows([_one()], ids=["only"])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        results = wf_set.fit_nested(_panel(n_groups), group_col="group_id", n_jobs=-1)

    assert captured["group_count"] == n_groups
    assert captured["result"] == MAX_WORKERS_LARGE_GROUPS
    nested = results.results[0]["nested_fit"]
    assert len(nested.group_fits) == n_groups
