"""
Tests for the StepSelectKnockoff NumPy 2.0 argsort(stable=...) compatibility fix.

knockpy >= 1.3 calls ``np.argsort(..., stable="stable")``. The ``stable=`` keyword
was only added to ``numpy.argsort`` in NumPy 2.0; on NumPy < 2.0 the same intent is
``kind="stable"``. Without a shim, the knockpy call raises ``TypeError`` under
NumPy < 2.0, which StepSelectKnockoff's broad ``except`` swallows — silently
keeping ALL candidate features and destroying the FDR guarantee.

These tests verify the shim makes FDR-controlled selection actually run (instead
of silently falling back) and that null features are dropped.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

knockpy = pytest.importorskip("knockpy")

from py_recipes.steps.knockoff_selection import (  # noqa: E402
    StepSelectKnockoff,
    _argsort_stable_compat,
)


@pytest.fixture
def signal_df():
    """x1 is the only real signal; x2..x4 are pure noise (null features)."""
    rng = np.random.default_rng(0)
    n = 300
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    x4 = rng.standard_normal(n)
    y = 3.0 * x1 + rng.standard_normal(n) * 0.3
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


# ---------------------------------------------------------------------------
# The compat shim itself
# ---------------------------------------------------------------------------


def test_argsort_stable_compat_handles_stable_kwarg():
    """Under the shim, np.argsort(stable=...) works on any NumPy version."""
    a = np.array([3.0, 1.0, 2.0])
    with _argsort_stable_compat():
        # This is the exact call shape knockpy uses; must not raise.
        idx = np.argsort(-a, stable="stable")
    assert list(idx) == [0, 2, 1]


def test_argsort_stable_compat_restores_original():
    """The shim restores np.argsort after the context exits."""
    orig = np.argsort
    with _argsort_stable_compat():
        pass
    assert np.argsort is orig


def test_argsort_stable_compat_normal_calls_still_work():
    """Ordinary argsort calls are unaffected inside the shim."""
    a = np.array([5, 1, 3, 2, 4])
    with _argsort_stable_compat():
        assert list(np.argsort(a)) == [1, 3, 2, 4, 0]
        assert list(np.argsort(a, kind="stable")) == [1, 3, 2, 4, 0]


# ---------------------------------------------------------------------------
# End-to-end: FDR selection runs (no silent fallback)
# ---------------------------------------------------------------------------


def test_knockoff_does_not_silently_fall_back(signal_df):
    """The knockoff filter runs without hitting the 'keeping all columns' fallback."""
    step = StepSelectKnockoff(outcome="y", fdr_level=0.2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = step.prep(signal_df)
    fallback_warnings = [
        str(w.message) for w in caught if "keeping all candidate columns" in str(w.message)
    ]
    assert fallback_warnings == [], (
        "knockoff hit the silent all-features fallback (FDR control lost): " f"{fallback_warnings}"
    )
    assert fitted._is_fitted


def test_knockoff_selects_signal_drops_nulls(signal_df):
    """With a real signal, the knockoff filter keeps x1 and drops the nulls."""
    step = StepSelectKnockoff(outcome="y", fdr_level=0.2)
    fitted = step.prep(signal_df)
    selected = fitted.get_selected_features()

    assert "x1" in selected, f"true signal x1 must be selected, got {selected}"
    # FDR control should NOT keep all four candidates.
    assert len(selected) < 4, f"null features should be dropped, got {selected}"


def test_knockoff_bake_keeps_only_selected_and_outcome(signal_df):
    """bake() retains the selected features plus the outcome."""
    step = StepSelectKnockoff(outcome="y", fdr_level=0.2)
    fitted = step.prep(signal_df)
    baked = fitted.bake(signal_df)

    assert "y" in baked.columns
    assert "x1" in baked.columns
    for col in fitted.get_selected_features():
        assert col in baked.columns
