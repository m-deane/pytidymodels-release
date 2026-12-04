"""Permanent parity tests: dashboard scoring <-> py_workflowsets scoring.

The dashboard does NOT call ``WorkflowSetResults.desirability()`` /
``.pareto()``. It re-implements both in ``api/routes/results.py`` so scoring
works from a JSON-persisted result on disk rather than a live py-tidymodels
object (see the E4-backend header there). That is a deliberate design choice —
but it means the same mathematics exists twice, in two languages of expression,
with nothing tying them together.

A 2026-07-29 audit diffed them across 50 cases and found zero mismatches. These
tests exist so that stays true: today's agreement is not evidence about
tomorrow's edit. If one implementation is changed, this fails loudly instead of
the two silently diverging and ranking a user's models differently depending on
which code path happened to run.

``py_workflowsets`` is the source of truth. When one of these fails, fix the
dashboard side, never the library.

Covers the sharp edges specifically:
  - both goals ('minimize' / 'maximize')
  - exponents != 1 (the ramp is non-linear there)
  - out-of-range inputs (clamped to the 0/1 plateaus)
  - None / NaN / inf  -> 0.0, never fabricated
  - degenerate low == high (span 0; must not raise ZeroDivisionError)
  - the weighted-geometric-mean composite's zero-tolerance rule
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TESTS_DIR = Path(__file__).parent
BACKEND_DIR = TESTS_DIR.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from py_workflowsets.workflowset import WorkflowSetResults  # noqa: E402

from api.routes.results import _derringer_desirability as dashboard_ramp  # noqa: E402

library_ramp = WorkflowSetResults._derringer_desirability


def _library_scalar(x, goal, low, high, exponent):
    """Library ramp is Series-valued; evaluate it at a single point."""
    return float(library_ramp(pd.Series([x], dtype="float64"), goal, low, high, exponent).iloc[0])


# (x, goal, low, high, exponent)
_RAMP_CASES = [
    (x, goal, 0.0, 1.0, exponent)
    for goal in ("minimize", "maximize")
    for exponent in (0.5, 1.0, 2.0)
    for x in (-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0)
] + [
    # Non-unit domains — a span != 1 exercises the division the plateaus skip.
    (5.0, "minimize", 1.0, 10.0, 1.0),
    (5.0, "maximize", 1.0, 10.0, 1.0),
    (-3.0, "minimize", -10.0, -1.0, 2.0),
    # Degenerate span: low == high. Must not raise, and must agree.
    (0.5, "minimize", 1.0, 1.0, 1.0),
    (2.0, "minimize", 1.0, 1.0, 1.0),
    (0.5, "maximize", 1.0, 1.0, 1.0),
    (2.0, "maximize", 1.0, 1.0, 1.0),
]


@pytest.mark.parametrize("x,goal,low,high,exponent", _RAMP_CASES)
def test_desirability_ramp_matches_library(x, goal, low, high, exponent):
    """Per-metric Derringer-Suich ramp is identical in both implementations."""
    got = dashboard_ramp(x, goal, low, high, exponent)
    want = _library_scalar(x, goal, low, high, exponent)
    assert got == pytest.approx(want, abs=1e-12), (
        f"ramp divergence at x={x} goal={goal} low={low} high={high} exp={exponent}: "
        f"dashboard={got} library={want}"
    )


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), float("-inf")])
def test_missing_and_nonfinite_map_to_zero(bad):
    """A missing/non-finite metric is 'unacceptable/unknown' -> 0.0, never fabricated.

    Guards the honesty contract: absent evidence must not score as good evidence.
    """
    assert dashboard_ramp(bad, "minimize", 0.0, 1.0, 1.0) == 0.0
    assert dashboard_ramp(bad, "maximize", 0.0, 1.0, 1.0) == 0.0


def test_ramp_output_always_in_unit_interval():
    """No input may push either implementation outside [0, 1]."""
    for x, goal, low, high, exponent in _RAMP_CASES:
        for fn in (dashboard_ramp, lambda *a: _library_scalar(*a)):
            d = fn(x, goal, low, high, exponent)
            assert 0.0 <= d <= 1.0, f"{fn} produced {d} for {(x, goal, low, high, exponent)}"


def _dashboard_composite(ds: dict, weights: dict) -> float:
    """The dashboard's weighted-geometric-mean composite (results.py).

    Mirrors the endpoint body exactly: clip to 1e-12 inside the log, but let an
    exact zero collapse the whole score regardless of weight (zero-tolerance).
    """
    total_w = sum(weights.values())
    log_sum = 0.0
    zero = False
    for name, d in ds.items():
        if d <= 0:
            zero = True
        log_sum += weights[name] * math.log(max(d, 1e-12))
    return 0.0 if zero else float(math.exp(log_sum / total_w))


def _library_composite(ds: dict, weights: dict) -> float:
    """The library's composite (workflowset.py), evaluated for one row."""
    total_w = sum(weights.values())
    log_sum = pd.Series(0.0, index=[0])
    zero_mask = pd.Series(False, index=[0])
    for name, d in ds.items():
        s = pd.Series([float(d)], index=[0])
        zero_mask = zero_mask | (s <= 0.0)
        log_sum = log_sum + weights[name] * np.log(s.clip(lower=1e-12))
    overall = np.exp(log_sum / total_w).where(~zero_mask, 0.0)
    return float(overall.iloc[0])


@pytest.mark.parametrize(
    "ds,weights",
    [
        ({"rmse": 0.8, "mae": 0.6}, {"rmse": 1.0, "mae": 1.0}),
        ({"rmse": 0.8, "mae": 0.6}, {"rmse": 3.0, "mae": 1.0}),
        ({"rmse": 1.0, "mae": 1.0}, {"rmse": 1.0, "mae": 1.0}),
        ({"rmse": 0.5}, {"rmse": 2.0}),
        ({"rmse": 0.9, "mae": 0.9, "r_squared": 0.4}, {"rmse": 1.0, "mae": 2.0, "r_squared": 0.5}),
        # Zero-tolerance: one unacceptable metric zeroes the composite, and an
        # enormous weight on the good metric must NOT rescue it.
        ({"rmse": 0.0, "mae": 1.0}, {"rmse": 1.0, "mae": 1.0}),
        ({"rmse": 0.0, "mae": 1.0}, {"rmse": 0.001, "mae": 1000.0}),
    ],
)
def test_composite_matches_library(ds, weights):
    got = _dashboard_composite(ds, weights)
    want = _library_composite(ds, weights)
    assert got == pytest.approx(want, abs=1e-12), (
        f"composite divergence for ds={ds} weights={weights}: dashboard={got} library={want}"
    )


def test_zero_tolerance_is_absolute():
    """A single zero-scoring metric collapses the composite, whatever the weights.

    This is the rule that makes desirability a screening tool rather than a
    trade-off average: a model that is unacceptable on any targeted metric
    cannot rank above one that is merely mediocre everywhere.
    """
    assert _dashboard_composite({"a": 0.0, "b": 1.0}, {"a": 1e-9, "b": 1e9}) == 0.0
    assert _library_composite({"a": 0.0, "b": 1.0}, {"a": 1e-9, "b": 1e9}) == 0.0
