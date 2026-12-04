"""LIB-GOD-WFSET slice 4: tune fan-out helpers live in tune_fanout.py.

``workflowset.py`` re-exports ``_per_workflow_dict``,
``_build_tune_work_items``, ``_collect_tune_parallel_results``, and
``_run_tune_workflows_parallel`` so in-tree private helper imports stay
valid.

``WorkflowSet.tune_*`` and ``_tune_workflows_parallel`` stay the public
API and still construct ``WorkflowSetResults``. End-to-end coverage
stays in ``test_remaining_tune_methods_workflowset.py``,
``test_tune_bayes_workflowset.py``, and
``test_workflowset_results_errors.py``. These tests lock the extracted
helpers themselves and do not require a fitted WorkflowSet.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd

import py_workflowsets.workflowset as workflowset_mod
from py_workflowsets.tune_fanout import (
    _build_tune_work_items as _build_tune_work_items_mod,
    _collect_tune_parallel_results as _collect_tune_parallel_results_mod,
    _per_workflow_dict as _per_workflow_dict_mod,
    _run_tune_workflows_parallel as _run_tune_workflows_parallel_mod,
)
from py_workflowsets.workflowset import (
    WorkflowSet,
    _build_tune_work_items,
    _collect_tune_parallel_results,
    _per_workflow_dict,
    _run_tune_workflows_parallel,
)


# --------------------------------------------------------------------------- #
# LIB-GOD-WFSET slice 4: helpers live in tune_fanout.py, re-exported
# --------------------------------------------------------------------------- #
class TestTuneFanoutModuleReexport:
    def test_workflowset_reexports_helpers(self):
        """Source-level lock: helper import stays on the workflowset facade."""
        root = Path(__file__).resolve().parents[2]
        src = (root / "py_workflowsets" / "workflowset.py").read_text(encoding="utf-8")
        assert "from .tune_fanout import" in src
        assert "_per_workflow_dict" in src
        assert "_build_tune_work_items" in src
        assert "_collect_tune_parallel_results" in src
        assert "_run_tune_workflows_parallel" in src
        class_src = (root / "py_workflowsets" / "workflow_set.py").read_text(encoding="utf-8")
        assert "return WorkflowSetResults(" in class_src

    def test_functions_are_same_objects(self):
        assert _per_workflow_dict is _per_workflow_dict_mod
        assert _build_tune_work_items is _build_tune_work_items_mod
        assert _collect_tune_parallel_results is _collect_tune_parallel_results_mod
        assert _run_tune_workflows_parallel is _run_tune_workflows_parallel_mod

    def test_names_remain_on_workflowset_module(self):
        assert hasattr(workflowset_mod, "_per_workflow_dict")
        assert hasattr(workflowset_mod, "_build_tune_work_items")
        assert hasattr(workflowset_mod, "_collect_tune_parallel_results")
        assert hasattr(workflowset_mod, "_run_tune_workflows_parallel")
        assert workflowset_mod._per_workflow_dict is _per_workflow_dict_mod
        assert workflowset_mod._run_tune_workflows_parallel is _run_tune_workflows_parallel_mod

    def test_results_constructor_stays_on_workflowset(self):
        """The helper module must not import or construct WorkflowSetResults."""
        src = (
            Path(__file__).resolve().parents[2] / "py_workflowsets" / "tune_fanout.py"
        ).read_text(encoding="utf-8")
        assert "return WorkflowSetResults" not in src
        assert "from .workflowset import" not in src
        assert "from py_workflowsets.workflowset import" not in src

    def test_method_wrapper_delegates_to_free_function(self):
        wf_set = WorkflowSet(workflows={"a": object(), "b": object()}, info=pd.DataFrame())
        shared = {"tree_depth": {"range": (2, 10)}}
        assert wf_set._per_workflow_dict(shared) == _per_workflow_dict(["a", "b"], shared)
        per = {"a": {"x": 1}, "b": {"x": 2}}
        assert wf_set._per_workflow_dict(per) is per


# --------------------------------------------------------------------------- #
# _per_workflow_dict
# --------------------------------------------------------------------------- #
class TestPerWorkflowDict:
    def test_broadcasts_shared_param_info_spec(self):
        spec = {"tree_depth": {"range": (2, 10), "type": "int"}}
        out = _per_workflow_dict(["wf_a", "wf_b"], spec)
        assert out == {"wf_a": spec, "wf_b": spec}
        assert out["wf_a"] is spec
        assert out["wf_b"] is spec

    def test_returns_per_workflow_dict_when_keys_intersect(self):
        per = {"wf_a": {"tree_depth": {"range": (2, 3)}}, "wf_b": {}}
        assert _per_workflow_dict(["wf_a", "wf_b"], per) is per

    def test_partial_key_overlap_is_treated_as_per_workflow(self):
        """Any intersection with wflow_ids is enough — do not broadcast."""
        per = {"wf_a": {"x": 1}, "other": {"x": 2}}
        assert _per_workflow_dict(["wf_a", "wf_b"], per) is per

    def test_empty_dict_is_broadcast_not_treated_as_per_workflow(self):
        """Empty {} has no key intersection, so every workflow gets {}."""
        out = _per_workflow_dict(["wf_a", "wf_b"], {})
        assert out == {"wf_a": {}, "wf_b": {}}

    def test_none_is_broadcast(self):
        out = _per_workflow_dict(["wf_a"], None)
        assert out == {"wf_a": None}

    def test_non_dict_is_broadcast(self):
        out = _per_workflow_dict(["wf_a", "wf_b"], 3)
        assert out == {"wf_a": 3, "wf_b": 3}

    def test_preserves_workflow_id_order_on_broadcast(self):
        out = _per_workflow_dict(["z", "a", "m"], "shared")
        assert list(out) == ["z", "a", "m"]


# --------------------------------------------------------------------------- #
# _build_tune_work_items
# --------------------------------------------------------------------------- #
class TestBuildTuneWorkItems:
    def test_broadcasts_shared_param_info_and_empty_extra_kwargs(self):
        workflows = {"a": "wf-a", "b": "wf-b"}
        items = _build_tune_work_items(workflows, resamples="folds", param_info="shared")
        assert items == [
            ("a", "wf-a", "folds", "shared", {}),
            ("b", "wf-b", "folds", "shared", {}),
        ]

    def test_honours_per_workflow_param_info_and_kwargs(self):
        workflows = {"a": "wf-a", "b": "wf-b"}
        param_info = {"a": {"p": 1}, "b": {"p": 2}}
        extra = {"a": {"grid": 3}, "b": {"grid": 5}}
        items = _build_tune_work_items(workflows, "folds", param_info, per_workflow_kwargs=extra)
        assert items[0] == ("a", "wf-a", "folds", {"p": 1}, {"grid": 3})
        assert items[1] == ("b", "wf-b", "folds", {"p": 2}, {"grid": 5})

    def test_missing_per_workflow_kwargs_default_to_empty_dict(self):
        workflows = {"a": "wf-a"}
        items = _build_tune_work_items(
            workflows, "folds", {"a": "spec"}, per_workflow_kwargs={"other": {"grid": 1}}
        )
        assert items[0][4] == {}


# --------------------------------------------------------------------------- #
# _collect_tune_parallel_results
# --------------------------------------------------------------------------- #
class TestCollectTuneParallelResults:
    def test_keeps_successes_and_records_errors(self, capsys):
        work_items = [
            ("good", object(), None, None, {}),
            ("bad", object(), None, None, {}),
        ]
        results = [
            ({"wflow_id": "good", "metrics": 1}, None),
            (None, "Workflow 'bad' failed: boom"),
        ]
        all_results, errors = _collect_tune_parallel_results(work_items, results)
        assert all_results == [{"wflow_id": "good", "metrics": 1}]
        assert errors == {"bad": "Workflow 'bad' failed: boom"}
        assert "Warning: Workflow 'bad' failed: boom" in capsys.readouterr().out

    def test_all_successes_empty_errors(self):
        work_items = [("a",), ("b",)]
        results = [({"wflow_id": "a"}, None), ({"wflow_id": "b"}, None)]
        all_results, errors = _collect_tune_parallel_results(work_items, results)
        assert [r["wflow_id"] for r in all_results] == ["a", "b"]
        assert errors == {}


# --------------------------------------------------------------------------- #
# _run_tune_workflows_parallel — fake tune_fn, no WorkflowSetResults
# --------------------------------------------------------------------------- #
class _FakeTuneResults:
    def __init__(self, value):
        self.value = value

    def collect_metrics(self):
        return pd.DataFrame({"metric": ["rmse"], "mean": [self.value]})


def _ok_tune(wf, resamples, param_info=None, n_jobs=1, **kwargs):
    assert n_jobs == 1
    return _FakeTuneResults(kwargs.get("size", 0) + (param_info or 0))


def _failing_tune(wf, resamples, param_info=None, n_jobs=1, **kwargs):
    if wf == "bad-wf":
        raise ValueError("nope")
    return _FakeTuneResults(1)


class TestRunTuneWorkflowsParallel:
    def test_returns_lists_not_workflowset_results(self):
        workflows = {"a": "wf-a", "b": "wf-b"}
        all_results, errors = _run_tune_workflows_parallel(
            workflows,
            _ok_tune,
            resamples="folds",
            param_info=2,
            call_kwargs={"size": 3},
            n_jobs=1,
        )
        assert errors == {}
        assert {r["wflow_id"] for r in all_results} == {"a", "b"}
        for row in all_results:
            assert list(row["metrics"]["mean"]) == [5]
            assert row["metrics"]["wflow_id"].eq(row["wflow_id"]).all()
        assert not hasattr(all_results, "workflow_set")

    def test_per_workflow_kwargs_merge_into_call(self):
        seen = {}

        def tune_fn(wf, resamples, param_info=None, n_jobs=1, **kwargs):
            seen[wf] = kwargs
            return _FakeTuneResults(0)

        _run_tune_workflows_parallel(
            {"a": "a", "b": "b"},
            tune_fn,
            resamples=None,
            param_info=None,
            call_kwargs={"metrics": "m", "size": 4},
            per_workflow_kwargs={"a": {"grid": 2}, "b": {"grid": 9}},
            n_jobs=1,
        )
        assert seen["a"] == {"metrics": "m", "size": 4, "grid": 2}
        assert seen["b"] == {"metrics": "m", "size": 4, "grid": 9}

    def test_failed_workflow_is_dropped_with_warning(self, capsys):
        all_results, errors = _run_tune_workflows_parallel(
            {"good": "ok-wf", "bad": "bad-wf"},
            _failing_tune,
            resamples=None,
            param_info=None,
            call_kwargs={},
            n_jobs=1,
        )
        assert [r["wflow_id"] for r in all_results] == ["good"]
        assert "bad" in errors
        assert "failed: nope" in errors["bad"]
        assert "Warning:" in capsys.readouterr().out

    def test_verbose_prints_parallel_info(self, capsys):
        _run_tune_workflows_parallel(
            {"a": "wf-a"},
            _ok_tune,
            resamples=None,
            param_info=0,
            call_kwargs={"size": 1},
            n_jobs=1,
            verbose=True,
            desc="Random-searching workflows",
        )
        out = capsys.readouterr().out
        assert "Random-searching workflows:" in out


class TestTuneWorkflowsParallelOrchestrator:
    def test_method_wraps_helper_lists_in_results(self):
        wf_set = WorkflowSet(workflows={"a": "wf-a"}, info=pd.DataFrame())

        fake_results = [{"wflow_id": "a", "metrics": pd.DataFrame()}]
        fake_errors = {}

        def fake_run(*args, **kwargs):
            return fake_results, fake_errors

        with patch.object(workflowset_mod, "_run_tune_workflows_parallel", fake_run):
            out = wf_set._tune_workflows_parallel(
                tune_fn=_ok_tune,
                resamples=None,
                param_info=None,
                call_kwargs={},
                metrics_for_results="metric-set",
            )

        from py_workflowsets.workflowset import WorkflowSetResults

        assert isinstance(out, WorkflowSetResults)
        assert out.results is fake_results
        assert out.errors is fake_errors
        assert out.workflow_set is wf_set
        assert out.metrics == "metric-set"
