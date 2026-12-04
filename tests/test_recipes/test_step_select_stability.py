"""
Tests for StepSelectStability parallelised bootstrap loop (n_jobs parameter).

Test IDs:
  P1  n_jobs=None runs sequentially without error
  P2  n_jobs=-1 runs in parallel and produces a non-empty selected-feature list
  P3  n_jobs=1 and n_jobs=-1 produce the same selected features (deterministic seeds)
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.advanced_selection import StepSelectStability

# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    """Synthetic dataset with 3 real + 2 noise predictors (n=120, seed=42)."""
    rng = np.random.default_rng(42)
    n = 120
    y = np.cumsum(rng.standard_normal(n))
    x1 = 0.9 * y + rng.standard_normal(n) * 0.1
    x2 = 0.8 * y + rng.standard_normal(n) * 0.2
    x3 = 0.6 * y + rng.standard_normal(n) * 0.4
    noise1 = rng.standard_normal(n)
    noise2 = rng.standard_normal(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "noise1": noise1, "noise2": noise2, "y": y})


# ---------------------------------------------------------------------------
# TestStabilityParallel
# ---------------------------------------------------------------------------


class TestStabilityParallel:
    """Tests for the parallelised bootstrap loop in StepSelectStability."""

    # ------------------------------------------------------------------
    # P1 — n_jobs=None (sequential) runs without error
    # ------------------------------------------------------------------

    def test_n_jobs_none_sequential(self, regression_data):
        """n_jobs=None runs sequentially without error and returns expected types."""
        step = StepSelectStability(
            outcome="y",
            threshold=0.5,
            n_bootstrap=20,
            sample_fraction=0.5,
            cv_type="kfold",
            random_state=42,
            n_jobs=None,
        )
        prepared = step.prep(regression_data)

        # Check types match existing contract
        assert isinstance(prepared._selected_features, list)
        assert isinstance(prepared._selection_frequencies, dict)
        assert prepared._is_prepared is True

        # Bake should work
        baked = prepared.bake(regression_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) == len(regression_data)

    # ------------------------------------------------------------------
    # P2 — n_jobs=-1 (all cores) runs and produces non-empty selection
    # ------------------------------------------------------------------

    def test_n_jobs_minus_one_parallel(self, regression_data):
        """n_jobs=-1 runs in parallel and produces a non-empty selected feature list."""
        step = StepSelectStability(
            outcome="y",
            threshold=0.3,
            n_bootstrap=20,
            sample_fraction=0.5,
            cv_type="kfold",
            random_state=42,
            n_jobs=-1,
        )
        prepared = step.prep(regression_data)

        assert prepared._is_prepared is True
        assert len(prepared._selected_features) >= 1

        # All returned feature names must be valid predictor columns
        valid_cols = set(regression_data.columns) - {"y"}
        for col in prepared._selected_features:
            assert col in valid_cols, f"'{col}' not a valid predictor column"

    # ------------------------------------------------------------------
    # P3 — deterministic: n_jobs=1 and n_jobs=-1 produce the same result
    # ------------------------------------------------------------------

    def test_parallel_matches_sequential_deterministic(self, regression_data):
        """With random_state=42, n_jobs=1 and n_jobs=-1 produce identical selected features.

        Seeds are pre-drawn from a fixed RandomState before any parallel dispatch,
        so each bootstrap worker receives a deterministic seed regardless of execution order.
        """
        common_kwargs = dict(
            outcome="y",
            threshold=0.4,
            n_bootstrap=30,
            sample_fraction=0.5,
            cv_type="kfold",
            random_state=42,
        )

        step_seq = StepSelectStability(**common_kwargs, n_jobs=1)
        step_par = StepSelectStability(**common_kwargs, n_jobs=-1)

        prepared_seq = step_seq.prep(regression_data)
        prepared_par = step_par.prep(regression_data)

        # Selected feature sets must be identical
        assert set(prepared_seq._selected_features) == set(prepared_par._selected_features), (
            f"Sequential selected: {sorted(prepared_seq._selected_features)}\n"
            f"Parallel selected:   {sorted(prepared_par._selected_features)}"
        )

        # Selection frequencies must match exactly (same seeds → same counts)
        assert set(prepared_seq._selection_frequencies.keys()) == set(
            prepared_par._selection_frequencies.keys()
        )
        for col in prepared_seq._selection_frequencies:
            freq_seq = prepared_seq._selection_frequencies[col]
            freq_par = prepared_par._selection_frequencies[col]
            assert (
                freq_seq == freq_par
            ), f"Column '{col}': sequential freq={freq_seq}, parallel freq={freq_par}"
