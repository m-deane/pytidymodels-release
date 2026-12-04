"""Plain readers for an OptimizeResult that leave to_dict() on its locked keys."""

import pandas as pd
import pytest

from py_optimize import OptimizeResult, optimize_inputs
from py_optimize.result_access import decision_note, result_summary, to_frame
from py_optimize.result import empty_sign_check
from py_parsnip import linear_reg
from py_workflows import workflow


def _result():
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0], "y": [0.0, 2.0, 4.0, 6.0, 8.0]})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    found = optimize_inputs(
        fit,
        {"x": 1.0},
        {"x": {"low": 0.0, "high": 5.0}},
        objective="maximize",
        method="linprog",
        seed=1,
    )
    return found


def test_summary_adds_baseline_inputs_without_changing_to_dict():
    found = _result()
    locked = set(found.to_dict())
    summary = result_summary(found)
    assert "baseline_inputs" not in locked
    assert summary["baseline_inputs"]["x"] == pytest.approx(1.0)
    assert set(summary) == locked | {"baseline_inputs"}
    assert set(found.to_dict()) == locked


def test_to_frame_adds_delta_and_the_note_names_the_move():
    found = _result()
    frame = to_frame(found)
    assert list(frame.columns) == ["variable", "baseline", "recommended", "delta"]
    assert frame["variable"].iloc[0] == "x"
    assert float(frame["recommended"].iloc[0]) == pytest.approx(5.0, abs=1e-6)
    assert float(frame["delta"].iloc[0]) == pytest.approx(4.0, abs=1e-6)
    note = decision_note(found)
    assert "x" in note
    assert "linprog" in note
    assert "5" in note


def test_hand_built_result_keeps_a_missing_baseline():
    found = OptimizeResult(
        best_inputs={"x": 1.0},
        predicted=2.0,
        baseline_predicted=2.0,
        improvement=0.0,
        history=pd.DataFrame({"eval": [0], "x": [1.0], "predicted": [2.0]}),
        n_evals=1,
        converged=True,
        method="differential_evolution",
        warnings=[],
        sign_check=empty_sign_check(),
    )
    frame = to_frame(found)
    assert pd.isna(frame["baseline"].iloc[0])
    assert pd.isna(frame["delta"].iloc[0])
    assert result_summary(found)["baseline_inputs"] is None
