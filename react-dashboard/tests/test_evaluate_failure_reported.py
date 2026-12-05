"""A nested model whose test evaluation fails is reported in ``workflow_errors``.

Real-use audit (cluster C15): a nested run kept such a model with its train
rows only, and ``workflow_errors`` stayed empty, so the run looked complete.
``WorkflowSetNestedResults.evaluate`` records the failure as
``evaluate_error``; the executor's nested path now turns it into a
``workflow_errors`` entry through ``nested_evaluate_error_entry``. The results
here come from real library fits and a real failed evaluation (test rows that
lack the group column), with no mocks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from py_workflowsets import WorkflowSet  # noqa: E402
from services.executor.tune_dispatch import nested_evaluate_error_entry  # noqa: E402


def _panel() -> pd.DataFrame:
    frames = []
    for i, name in enumerate(("A", "B")):
        rng = np.random.default_rng(10 + i)
        frame = pd.DataFrame({"x1": rng.normal(size=60)})
        frame["y"] = 3 * frame["x1"] + rng.normal(scale=0.3, size=60)
        frame["grp"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _nested_results():
    data = _panel()
    wf_set = WorkflowSet.from_workflows([workflow().add_formula("y ~ x1").add_model(linear_reg())])
    return wf_set.fit_nested(data, group_col="grp", min_group_size=10), data


def test_failed_evaluation_becomes_a_workflow_error():
    results, data = _nested_results()
    # Test rows without the group column: every workflow's evaluation fails.
    results = results.evaluate(data.drop(columns=["grp"]))

    result = results.results[0]
    assert result.get("evaluate_error")
    entry = nested_evaluate_error_entry(result)
    assert entry is not None
    assert entry["wflow_id"] == result["wflow_id"]
    assert "no test rows" in entry["error"]
    assert "grp" in entry["error"]


def test_successful_evaluation_adds_no_entry():
    results, data = _nested_results()
    results = results.evaluate(data)
    assert nested_evaluate_error_entry(results.results[0]) is None
