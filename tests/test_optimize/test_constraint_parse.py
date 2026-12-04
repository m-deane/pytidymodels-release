"""Fail-closed linear-constraint parsing and non-finite callable scoring.

``py_optimize.__init__`` imports pandas via desirability. This file loads
``constraints.py`` by path so the gates can run with numpy only.

A dropped both-bounds check accepts a constraint that never binds. A dropped
``isfinite`` check treats ``nan`` / ``-inf`` as feasible (``nan > 0`` is False).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "py_optimize_constraints_under_test",
    ROOT / "py_optimize" / "constraints.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_constraints = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _constraints
_SPEC.loader.exec_module(_constraints)

parse_constraints = _constraints.parse_constraints
parse_path_constraints = _constraints.parse_path_constraints
violation = _constraints.violation
assert_known_columns = _constraints.assert_known_columns


def _raises(fn, match: str) -> None:
    try:
        fn()
    except ValueError as exc:
        message = str(exc)
        assert match in message, f"expected {match!r} in {message!r}"
        return
    raise AssertionError(f"expected ValueError matching {match!r}")


def test_parse_constraints_none_is_empty():
    linear, callables = parse_constraints(None)
    assert linear == []
    assert callables == []


def test_parse_constraints_both_bounds_none_raises():
    _raises(
        lambda: parse_constraints({"coef": {"x": 1.0}}),
        "needs 'lb', 'ub', or both",
    )
    _raises(
        lambda: parse_constraints({"coef": {"x": 1.0}, "lb": None, "ub": None}),
        "needs 'lb', 'ub', or both",
    )


def test_parse_constraints_empty_coef_raises():
    _raises(
        lambda: parse_constraints({"coef": {}, "ub": 1.0}),
        "must name at least one column",
    )


def test_parse_constraints_lb_greater_than_ub_raises():
    _raises(
        lambda: parse_constraints({"coef": {"x": 1.0}, "lb": 5.0, "ub": 1.0}),
        "lb > ub",
    )


def test_parse_constraints_rejects_unknown_item():
    _raises(lambda: parse_constraints("not-a-constraint"), "callable")
    _raises(lambda: parse_constraints({"ub": 1.0}), "callable")


def test_parse_constraints_lb_only_and_ub_only():
    lower, _ = parse_constraints({"coef": {"x": 1.0}, "lb": 0.0})
    assert len(lower) == 1
    assert lower[0].lb == 0.0
    assert lower[0].ub is None
    upper, _ = parse_constraints({"coef": {"x": 1.0}, "ub": 2.0})
    assert upper[0].lb is None
    assert upper[0].ub == 2.0


def test_violation_nonfinite_callable_is_a_large_penalty():
    row = {"x": 1.0}
    assert violation(row, [], [lambda _: float("nan")]) == 1e6
    assert violation(row, [], [lambda _: float("inf")]) == 1e6
    assert violation(row, [], [lambda _: float("-inf")]) == 1e6
    assert not np.isfinite(float("nan"))
    # nan > 0 is False: without the isfinite gate this would score as feasible.
    assert not (float("nan") > 0.0)
    assert not (float("-inf") > 0.0)


def test_violation_finite_callable_and_linear_bounds():
    row = {"x": 3.0}
    assert violation(row, [], [lambda _: -1.0]) == 0.0
    assert violation(row, [], [lambda _: 2.5]) == 2.5
    lower, _ = parse_constraints({"coef": {"x": 1.0}, "lb": 5.0})
    assert violation(row, lower, []) == 2.0
    upper, _ = parse_constraints({"coef": {"x": 1.0}, "ub": 1.0})
    assert violation(row, upper, []) == 2.0
    ok, _ = parse_constraints({"coef": {"x": 1.0}, "lb": 0.0, "ub": 5.0})
    assert violation(row, ok, []) == 0.0


def test_violation_missing_column_raises():
    linear, _ = parse_constraints({"coef": {"missing": 1.0}, "ub": 1.0})
    _raises(lambda: violation({"x": 1.0}, linear, []), "missing")


def test_assert_known_columns_refuses_unknown_names():
    linear, _ = parse_constraints({"coef": {"x": 1.0, "z": 1.0}, "ub": 1.0})
    _raises(lambda: assert_known_columns(linear, ["x"]), "z")
    assert_known_columns(linear, ["x", "z", "other"])


def test_parse_path_constraints_cumulative_needs_a_bound():
    _raises(
        lambda: parse_path_constraints({"type": "cumulative", "column": "spend"}),
        "needs 'lb', 'ub', or both",
    )


def test_parse_path_constraints_ramp_refuses_negative_or_unknown():
    _raises(
        lambda: parse_path_constraints({"type": "ramp", "column": "price", "max_delta": -1.0}),
        "max_delta must be >= 0",
    )
    _raises(
        lambda: parse_path_constraints({"type": "floor", "column": "price"}),
        "unknown path constraint type",
    )
    _raises(
        lambda: parse_path_constraints({"type": "ramp", "column": "", "max_delta": 1.0}),
        "non-empty column",
    )


if __name__ == "__main__":
    failures: list[str] = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                print(f"FAIL {name}: {exc}")
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        sys.exit(1)
    print("All constraint-parse checks passed.")
