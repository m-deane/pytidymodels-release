"""
Regression: serialize_tune_landscape()'s per-workflow loop over
inner_tune_results (workflow_executor.py) must not silently swallow a
workflow whose collect_metrics()/grid-merge raises. Before the fix, the
`except Exception: pass` dropped the workflow's rows from `combinations`
with zero logging -- indistinguishable from "this workflow had no tunable
params". The fix logs a warning naming the dropped wflow_id so the failure
is traceable, matching the sibling per-item handlers (select_best /
select_by_one_std_err) and the function's own outer exception handler.
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.workflow_executor import serialize_tune_landscape  # noqa: E402


class _GoodTuneResults:
    """A well-formed TuneResults stand-in: collect_metrics + grid both work."""

    def __init__(self):
        self.grid = pd.DataFrame(
            {".config": ["cfg1", "cfg2"], "tree_depth": [3, 5]}
        )

    def collect_metrics(self, summarize=True):
        return pd.DataFrame(
            {
                ".config": ["cfg1", "cfg2"],
                "metric": ["rmse", "rmse"],
                "mean": [1.1, 0.9],
                "std": [0.1, 0.05],
                "n": [3, 3],
            }
        )

    def select_best(self, metric="rmse"):
        return pd.DataFrame({"tree_depth": [5]})

    def select_by_one_std_err(self, metric="rmse"):
        return pd.DataFrame({"tree_depth": [3]})


class _BrokenTuneResults:
    """Simulates a workflow whose metrics collection raises mid-merge --
    e.g. a heterogeneous WorkflowSet entry or a fully-failed tuning run."""

    grid = pd.DataFrame({".config": ["cfg1"], "tree_depth": [4]})

    def collect_metrics(self, summarize=True):
        raise ValueError("malformed metrics frame for this workflow")


class _FakeWorkflowSetResults:
    """Mimics the `.results` list shape shared by _TuneResultsCollection and
    WorkflowSetResults: a list of {"tune_results": ..., "wflow_id": ...}."""

    def __init__(self, results):
        self.results = results


def _build_mixed_results():
    return _FakeWorkflowSetResults(
        [
            {"tune_results": _GoodTuneResults(), "wflow_id": "wf_good"},
            {"tune_results": _BrokenTuneResults(), "wflow_id": "wf_broken"},
        ]
    )


def test_broken_workflow_metrics_are_logged_not_silently_dropped(caplog):
    with caplog.at_level(logging.WARNING, logger="services.workflow_executor"):
        landscape = serialize_tune_landscape(_build_mixed_results(), primary_metric="rmse")

    assert landscape is not None
    wflow_ids = {c.get("wflow_id") for c in landscape["combinations"]}
    assert wflow_ids == {"wf_good"}

    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("wf_broken" in msg for msg in warnings), (
        f"expected a warning naming the dropped workflow 'wf_broken', got: {warnings}"
    )


def test_all_workflows_broken_returns_none_without_crashing():
    all_broken = _FakeWorkflowSetResults(
        [
            {"tune_results": _BrokenTuneResults(), "wflow_id": "wf_a"},
            {"tune_results": _BrokenTuneResults(), "wflow_id": "wf_b"},
        ]
    )
    assert serialize_tune_landscape(all_broken, primary_metric="rmse") is None


def test_healthy_multi_workflow_landscape_still_includes_all_workflows():
    good_only = _FakeWorkflowSetResults(
        [
            {"tune_results": _GoodTuneResults(), "wflow_id": "wf_1"},
            {"tune_results": _GoodTuneResults(), "wflow_id": "wf_2"},
        ]
    )
    landscape = serialize_tune_landscape(good_only, primary_metric="rmse")
    assert landscape is not None
    wflow_ids = {c.get("wflow_id") for c in landscape["combinations"]}
    assert wflow_ids == {"wf_1", "wf_2"}
