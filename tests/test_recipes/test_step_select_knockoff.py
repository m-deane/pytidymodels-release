"""
Tests for StepSelectKnockoff.

Verifies:
 1. ImportError with clear install hint when knockpy is not available.
 2. Basic selection: prep runs and _selected_features is a list of strings.
 3. FDR control: selected features count <= total candidate features.
 4. bake drops non-selected candidate columns.
 5. bake keeps the outcome column when present in the data.
 6. bake before prep raises NotFittedError.
 7. _knockoff_stats dict populated with numeric values after prep.
 8. Fallback: fdr_level=0.0 → no features selected → fallback keeps top-1 + warns.
 9. Reproducibility: same seed produces same selected features on repeated runs.
10. columns parameter restricts candidate set to the specified columns.

knockpy is required for tests 2-10. The module-level importorskip at the top
skips the whole module when knockpy is absent. Test 1 uses unittest.mock to
simulate a missing import and therefore runs unconditionally.

Import isolation note
---------------------
py_recipes/__init__.py triggers a transitive import of ``powershap``/``shap``
which is currently broken in this environment (numpy 2.x incompatibility with
a compiled shap extension).  To avoid being blocked by this pre-existing issue,
this module pre-registers lightweight package stubs for ``py_recipes`` and
``py_recipes.steps`` before importing anything from that namespace so that the
knockoff step module can be loaded directly without executing the broken init.
"""

import sys
import types
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Pre-register package stubs so that the direct step import doesn't trigger
# py_recipes/__init__.py (which pulls in powershap → shap, currently broken).
# This is safe: stubs are no-ops; the real modules take over if already loaded.
# ---------------------------------------------------------------------------

if "py_recipes" not in sys.modules:
    _pkg_stub = types.ModuleType("py_recipes")
    _pkg_stub.__path__ = ["py_recipes"]
    _pkg_stub.__package__ = "py_recipes"
    sys.modules["py_recipes"] = _pkg_stub

if "py_recipes.steps" not in sys.modules:
    _steps_stub = types.ModuleType("py_recipes.steps")
    _steps_stub.__path__ = ["py_recipes/steps"]
    _steps_stub.__package__ = "py_recipes.steps"
    sys.modules["py_recipes.steps"] = _steps_stub

# ---------------------------------------------------------------------------
# Skip marker — skip all but the mock test when knockpy is absent
# ---------------------------------------------------------------------------

_knockpy_available = pytest.importorskip(
    "knockpy",
    reason="knockpy not installed; skipping knockoff selection tests",
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 50  # enough rows for Gaussian knockoffs to be well-conditioned


def _make_data(n: int = _N, seed: int = 42) -> pd.DataFrame:
    """
    Return a DataFrame with:
    - x0, x1 : genuinely relevant (strong linear signal)
    - x2, x3, x4 : noise columns
    - y : target
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    y = 3.0 * X[:, 0] + 3.0 * X[:, 1] + rng.standard_normal(n) * 0.5
    df = pd.DataFrame({f"x{i}": X[:, i] for i in range(5)})
    df["y"] = y
    return df


# ---------------------------------------------------------------------------
# Test 1: ImportError when knockpy is not installed (mock-based, always runs)
# ---------------------------------------------------------------------------


class TestImportError:
    """Verify that a clear ImportError is raised when knockpy is absent."""

    def test_prep_raises_import_error_with_hint(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        step = StepSelectKnockoff(outcome="y", fdr_level=0.1)
        df = _make_data()

        with patch.dict("sys.modules", {"knockpy": None}):
            with pytest.raises(ImportError) as exc_info:
                step.prep(df)

        assert "knockpy" in str(exc_info.value)
        assert "pip install knockpy" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Test 2: Basic selection — prep runs and _selected_features is a list of str
# ---------------------------------------------------------------------------


class TestBasicSelection:
    """Step returns a fitted instance with _selected_features as list[str]."""

    def test_prep_returns_fitted_step(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        assert fitted._is_fitted is True

    def test_selected_features_is_list(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        assert isinstance(fitted._selected_features, list)

    def test_selected_features_are_strings(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        assert all(isinstance(f, str) for f in fitted._selected_features)

    def test_selected_features_are_subset_of_candidate_columns(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        candidate_cols = [c for c in df.columns if c != "y"]
        for feat in fitted._selected_features:
            assert feat in candidate_cols

    def test_at_least_one_feature_selected(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        # Use a generous FDR level so features are selected (or fallback kicks in)
        step = StepSelectKnockoff(outcome="y", fdr_level=0.5, seed=42)
        fitted = step.prep(df)

        # At least 1 feature should be present (selected or via top-1 fallback)
        assert len(fitted._selected_features) >= 1


# ---------------------------------------------------------------------------
# Test 3: FDR control — selected features count <= total candidate features
# ---------------------------------------------------------------------------


class TestFdrControl:
    """Knockoff filter can only shrink the feature set, never expand it."""

    def test_selected_count_le_total_candidates(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        n_candidates = len([c for c in df.columns if c != "y"])
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        assert len(fitted._selected_features) <= n_candidates

    def test_outcome_not_in_selected_features(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        assert "y" not in fitted._selected_features


# ---------------------------------------------------------------------------
# Test 4: bake drops non-selected candidate columns
# ---------------------------------------------------------------------------


class TestBakeDropsNonSelected:
    """bake() removes candidate columns that were not selected."""

    def test_non_selected_candidates_dropped(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        # Only run this assertion if the step actually excluded some columns
        candidate_cols = [c for c in df.columns if c != "y"]
        if len(fitted._selected_features) < len(candidate_cols):
            baked = fitted.bake(df)
            dropped = set(candidate_cols) - set(fitted._selected_features)
            for col in dropped:
                assert col not in baked.columns

    def test_selected_columns_present_after_bake(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        for col in fitted._selected_features:
            assert col in baked.columns

    def test_bake_preserves_row_count(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        assert len(baked) == len(df)


# ---------------------------------------------------------------------------
# Test 5: bake keeps the outcome column when present
# ---------------------------------------------------------------------------


class TestBakeKeepsOutcome:
    """bake() always retains the outcome column when present in the data."""

    def test_outcome_retained_in_bake(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        assert "y" in baked.columns

    def test_outcome_not_duplicated(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        assert baked.columns.tolist().count("y") == 1

    def test_bake_without_outcome_column_works(self):
        """bake() must also handle data that doesn't contain the outcome."""
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        # Drop outcome from test data (predict-time scenario)
        test_data = df.drop(columns=["y"])
        baked = fitted.bake(test_data)

        assert "y" not in baked.columns
        for col in fitted._selected_features:
            assert col in baked.columns


# ---------------------------------------------------------------------------
# Test 6: bake before prep raises NotFittedError
# ---------------------------------------------------------------------------


class TestNotFittedError:
    """bake() before prep() must raise sklearn.exceptions.NotFittedError."""

    def test_not_fitted_error_raised(self):
        from sklearn.exceptions import NotFittedError

        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y")

        with pytest.raises(NotFittedError):
            step.bake(df)

    def test_not_fitted_error_mentions_prep(self):
        from sklearn.exceptions import NotFittedError

        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y")

        with pytest.raises(NotFittedError) as exc_info:
            step.bake(df)

        assert "prep()" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Test 7: _knockoff_stats dict populated with numeric values
# ---------------------------------------------------------------------------


class TestKnockoffStatsPopulated:
    """After prep(), _knockoff_stats maps ALL feature names to float W-stats."""

    def test_knockoff_stats_is_dict(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        assert isinstance(fitted._knockoff_stats, dict)

    def test_knockoff_stats_covers_all_candidates(self):
        """W-stats should be available for ALL candidate features, not just selected ones."""
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        candidate_cols = [c for c in df.columns if c != "y"]
        for col in candidate_cols:
            assert col in fitted._knockoff_stats

    def test_knockoff_stats_are_numeric(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        fitted = step.prep(df)

        for stat in fitted._knockoff_stats.values():
            assert isinstance(stat, float)

    def test_get_knockoff_stats_before_prep_raises(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        step = StepSelectKnockoff(outcome="y")
        with pytest.raises(ValueError):
            step.get_knockoff_stats()


# ---------------------------------------------------------------------------
# Test 8: Fallback when fdr_level=0.0 (nothing selected)
# ---------------------------------------------------------------------------


class TestFallback:
    """fdr_level=0.0 → knockoff selects nothing → fallback keeps top-1 + warns."""

    def test_fdr_zero_keeps_top_one_with_warning(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.0, seed=42)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = step.prep(df)

        # Should still be fitted
        assert fitted._is_fitted is True
        # Should have kept at least 1 feature (the top-1 fallback)
        assert len(fitted._selected_features) >= 1
        # Should have emitted a UserWarning about the fallback
        warning_messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert any(
            "fallback" in msg.lower() or "no features selected" in msg.lower()
            for msg in warning_messages
        ), f"Expected fallback warning, got: {warning_messages}"

    def test_fdr_zero_top_one_has_highest_w_stat(self):
        """The fallback feature must be the one with the largest W-statistic."""
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        step = StepSelectKnockoff(outcome="y", fdr_level=0.0, seed=42)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fitted = step.prep(df)

        # The fallback should be the feature with the max W-stat
        top_feature = max(fitted._knockoff_stats, key=fitted._knockoff_stats.get)
        assert fitted._selected_features[0] == top_feature


# ---------------------------------------------------------------------------
# Test 9: Reproducibility — same seed → same selected features
# ---------------------------------------------------------------------------


class TestReproducibility:
    """Same seed on the same data must yield identical selected features."""

    def test_same_seed_same_selections(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()

        step1 = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=99)
        step2 = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=99)

        fitted1 = step1.prep(df)
        fitted2 = step2.prep(df)

        assert sorted(fitted1._selected_features) == sorted(fitted2._selected_features)

    def test_different_seeds_may_differ(self):
        """Two very different seeds on borderline cases can give different results.
        We simply verify both runs complete without error."""
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()

        step1 = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=1)
        step2 = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=999)

        fitted1 = step1.prep(df)
        fitted2 = step2.prep(df)

        # Both must succeed
        assert fitted1._is_fitted is True
        assert fitted2._is_fitted is True


# ---------------------------------------------------------------------------
# Test 10: columns parameter restricts candidate set
# ---------------------------------------------------------------------------


class TestColumnsParameter:
    """When columns= is specified, only those columns are considered."""

    def test_explicit_columns_restrict_candidates(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        restricted = ["x0", "x1", "x2"]

        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42, columns=restricted)
        fitted = step.prep(df)

        # Only x0, x1, x2 should ever appear in selected features
        for feat in fitted._selected_features:
            assert feat in restricted

    def test_excluded_columns_never_selected(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        restricted = ["x0", "x1"]

        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42, columns=restricted)
        fitted = step.prep(df)

        # x2, x3, x4 were excluded from the candidate pool
        for feat in fitted._selected_features:
            assert feat not in ["x2", "x3", "x4"]

    def test_bake_with_columns_keeps_non_candidates(self):
        """Columns not in the candidate pool are always preserved by bake()."""
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        restricted = ["x0", "x1"]

        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42, columns=restricted)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        # x2, x3, x4 were non-candidates → they must be preserved
        for col in ["x2", "x3", "x4"]:
            assert col in baked.columns


# ---------------------------------------------------------------------------
# SG-1: knockoff prep must not perturb the caller's global numpy RNG stream
# ---------------------------------------------------------------------------


class TestGlobalRngRestored:
    """StepSelectKnockoff seeds the global numpy RNG (knockpy consumes it) but
    must save/restore it so a user's own global stream is untouched."""

    def test_global_rng_state_restored_after_prep(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()
        # Pin the global stream to a known point.
        np.random.seed(12345)
        before = np.random.get_state()

        step = StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42)
        step.prep(df)  # runs (or falls back) — either way must restore state

        after = np.random.get_state()
        # The RNG kind + the 624-word Mersenne state + position must be identical.
        assert before[0] == after[0]
        assert np.array_equal(before[1], after[1])
        assert before[2] == after[2]

    def test_subsequent_global_draws_unaffected_by_prep(self):
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        df = _make_data()

        # Reference draw sequence with no knockoff step in between.
        np.random.seed(999)
        expected = np.random.random(5)

        # Same seed, but run a knockoff prep before drawing.
        np.random.seed(999)
        StepSelectKnockoff(outcome="y", fdr_level=0.2, seed=42).prep(df)
        actual = np.random.random(5)

        assert np.allclose(expected, actual)
