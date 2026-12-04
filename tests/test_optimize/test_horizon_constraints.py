"""Ramp and cumulative constraints on a multi-row decision path."""

import pandas as pd

from py_optimize.constraints import (
    parse_constraints,
    parse_path_constraints,
    path_violation,
)


def test_ramp_bound():
    frame = pd.DataFrame({"price": [10.0, 12.0]})
    specs = parse_path_constraints(
        [
            {"type": "ramp", "column": "price", "max_delta": 1.0},
        ]
    )
    score = path_violation(frame, [], [], specs)
    assert score > 0


def test_cumulative_budget_binds():
    frame = pd.DataFrame({"spend": [60.0, 50.0]})
    specs = parse_path_constraints(
        [
            {"type": "cumulative", "column": "spend", "ub": 100.0},
        ]
    )
    score = path_violation(frame, [], [], specs)
    assert score > 0


def test_feasible_path_has_zero_violation():
    frame = pd.DataFrame(
        {
            "price": [10.0, 10.5, 11.0],
            "spend": [20.0, 30.0, 40.0],
        }
    )
    specs = parse_path_constraints(
        [
            {"type": "ramp", "column": "price", "max_delta": 1.0},
            {
                "type": "cumulative",
                "column": "spend",
                "lb": 50.0,
                "ub": 100.0,
            },
        ]
    )
    score = path_violation(frame, [], [], specs)
    assert score == 0.0


def test_parse_constraints_still_returns_two_tuple():
    def budget(row):
        return float(row["x"] - 1.0)

    parsed = parse_constraints(
        [
            {"coef": {"x": 1.0}, "ub": 2.0},
            {"coef": {"y": 1.0}, "lb": 0.0, "ub": 3.0},
            budget,
        ]
    )
    assert isinstance(parsed, tuple)
    assert len(parsed) == 2
    linear, callables = parsed
    assert len(linear) == 2
    assert linear[0].coef == {"x": 1.0}
    assert linear[0].ub == 2.0
    assert linear[1].lb == 0.0
    assert callables == [budget]
    path_specs = parse_path_constraints(
        [
            {"type": "ramp", "column": "price", "max_delta": 1.0},
        ]
    )
    assert len(path_specs) == 1
