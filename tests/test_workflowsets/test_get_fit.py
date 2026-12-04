"""WorkflowSetResults.get_fit and the lazy py_backtest import."""

import ast
from pathlib import Path

import pytest

from py_workflowsets.workflow_set_nested_results import WorkflowSetNestedResults
from py_workflowsets.workflow_set_results import WorkflowSetResults
from py_workflowsets.workflowset import WorkflowSetResults as Reexported

_ROOT = Path(__file__).resolve().parents[2]


def _results():
    fitted = object()
    tuned = object()
    nested = object()
    results = WorkflowSetResults(
        results=[
            {"wflow_id": "global", "fit": fitted},
            {"wflow_id": "aliased", "workflow_fit": object(), "fit": fitted},
            {"wflow_id": "cv", "tune_results": tuned, "metrics": None},
            {"wflow_id": "panel", "nested_fit": nested},
            {"wflow_id": "failed", "fit": None, "metrics": None},
        ],
        workflow_set=object(),
        metrics=None,
    )
    return results, fitted, tuned, nested


def test_reexport_is_the_same_class():
    assert Reexported is WorkflowSetResults


def test_get_fit_prefers_fit_then_tune_then_nested():
    results, fitted, tuned, nested = _results()
    assert results.get_fit("global") is fitted
    assert results.get_fit("aliased") is fitted
    assert results.get_fit("cv") is tuned
    assert results.get_fit("panel") is nested


def test_nested_results_get_fit_returns_nested_fit():
    nested = object()
    results = WorkflowSetNestedResults(
        results=[
            {"wflow_id": "panel", "nested_fit": nested},
            {"wflow_id": "failed", "nested_fit": None},
        ],
        workflow_set=object(),
        group_col="group",
    )
    assert results.get_fit("panel") is nested
    with pytest.raises(KeyError, match="not found"):
        results.get_fit("missing")
    with pytest.raises(KeyError, match="no fitted object"):
        results.get_fit("failed")


def test_get_fit_missing_or_empty_raises_key_error():
    results, _fitted, _tuned, _nested = _results()
    with pytest.raises(KeyError, match="not found"):
        results.get_fit("missing")
    with pytest.raises(KeyError, match="no fitted object"):
        results.get_fit("failed")


def test_py_backtest_is_not_imported_at_module_level():
    """Importing workflowset must not execute a py_backtest import."""
    for rel in (
        "py_workflowsets/workflowset.py",
        "py_workflowsets/workflow_set.py",
        "py_workflowsets/workflow_set_results.py",
        "py_workflowsets/workflow_set_nested_results.py",
        "py_workflowsets/workflow_set_nested_resamples.py",
        "py_workflowsets/ranking.py",
        "py_workflowsets/metric_set.py",
    ):
        tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.If):
                test = node.test
                if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
                    continue
            module = ""
            names = []
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            assert "py_backtest" not in module, rel
            assert not any(name.startswith("py_backtest") for name in names), rel

    body = (_ROOT / "py_workflowsets" / "workflow_set.py").read_text(encoding="utf-8")
    assert "from py_backtest import BacktestResults\n" in body
    assert "from py_backtest import BacktestResultsGrouped\n" in body
