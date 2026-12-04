"""OptimizeResult.augment() is a one-row-per-candidate view of history. AC-2."""

import pandas as pd

from py_optimize.result import OptimizeResult


def _result(history, best_inputs, predicted, baseline_inputs=None):
    return OptimizeResult(
        best_inputs=best_inputs,
        predicted=predicted,
        baseline_predicted=1.0,
        improvement=predicted - 1.0,
        history=history,
        n_evals=len(history),
        converged=True,
        method="differential_evolution+polish",
        warnings=[],
        sign_check=pd.DataFrame(),
        baseline_inputs=baseline_inputs,
    )


def test_augment_renames_history_and_marks_one_best_row():
    history = pd.DataFrame(
        {
            "eval": [0, 1],
            "feasible": [True, True],
            "violation": [0.0, 0.0],
            "predicted": [1.0, 3.0],
            "objective": [1.0, 3.0],
            "x": [0.0, 1.5],
        }
    )
    frame = _result(history, {"x": 1.5}, 3.0, {"x": 0.0}).augment()
    assert list(frame.columns) == [
        ".eval",
        "x",
        ".pred",
        ".objective",
        ".violation",
        ".feasible",
        ".best",
    ]
    assert len(frame) == 2
    assert frame[".best"].tolist() == [False, True]


def test_augment_keeps_a_leading_group_column():
    history = pd.DataFrame(
        {
            "group": ["A", "B"],
            "eval": [0, 1],
            "feasible": [True, True],
            "violation": [0.0, 0.0],
            "predicted": [2.0, 4.0],
            "objective": [2.0, 4.0],
            "x": [1.0, 3.0],
        }
    )
    frame = _result(history, {"x": 3.0}, 4.0).augment()
    assert list(frame.columns)[:2] == ["group", ".eval"]
    assert frame[".best"].tolist() == [False, True]
