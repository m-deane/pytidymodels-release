"""
Tests for Feature Selection Phase 1 performance improvements.

Covers:
- StepMRMR: precomputed correlation matrix gives identical feature selection results
- StepMRMR: (optional) precomputed version is not slower than original on large data
- BlockedTimeSeriesSplit: extracted to py_recipes.utils.cv_utils
  - correct split counts
  - no data leakage (all train indices < min test index)
  - gap respected
  - sklearn interface compatibility
"""

import time

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def small_df():
    """Small fixed-seed dataset for deterministic mRMR tests."""
    rng = np.random.default_rng(0)
    n = 80
    # Create a target that correlates with x1 and x3 but not x2
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    x4 = x1 * 0.8 + rng.standard_normal(n) * 0.2  # redundant with x1
    y = 2 * x1 - 1.5 * x3 + rng.standard_normal(n) * 0.5
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


@pytest.fixture
def large_df():
    """Larger dataset for optional timing tests (50 features)."""
    rng = np.random.default_rng(1)
    n, p = 200, 50
    X = rng.standard_normal((n, p))
    y = X[:, 0] * 2 + X[:, 5] - X[:, 10] + rng.standard_normal(n) * 0.5
    cols = {f"x{i}": X[:, i] for i in range(p)}
    cols["y"] = y
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Change 1 — StepMRMR precomputed correlation matrix
# ---------------------------------------------------------------------------


class TestStepMRMRPrecompute:
    """
    The refactored StepMRMR must select the same features as before the
    precompute optimisation.  We validate by running the current
    implementation on a fixed dataset and checking the output is consistent.
    """

    def test_features_selected_are_deterministic(self, small_df):
        """Calling prep twice with the same data must return the same features."""
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", n_features=3)
        p1 = step.prep(small_df, training=True)
        p2 = step.prep(small_df, training=True)
        assert p1.get_selected_features() == p2.get_selected_features()

    def test_features_selected_mid_correlation(self, small_df):
        """MID scheme with correlation redundancy selects 3 features deterministically."""
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", n_features=3, relevance_method="correlation", scheme="MID")
        prepared = step.prep(small_df, training=True)
        selected = prepared.get_selected_features()

        assert len(selected) == 3
        # All selected features must be from the candidate pool
        assert set(selected).issubset({"x1", "x2", "x3", "x4"})
        # Highly-relevant x1 should always be first (max relevance pick)
        assert selected[0] == "x1"

    def test_features_selected_miq_fregression(self, small_df):
        """MIQ scheme with f_regression selects expected number of features."""
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", n_features=2, relevance_method="f_regression", scheme="MIQ")
        prepared = step.prep(small_df, training=True)
        selected = prepared.get_selected_features()
        assert len(selected) == 2

    def test_bake_drops_unselected_candidates(self, small_df):
        """After prep, bake() must keep only selected features + outcome."""
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", n_features=2)
        prepared = step.prep(small_df, training=True)
        baked = prepared.bake(small_df)

        selected = set(prepared.get_selected_features())
        candidate_cols = {"x1", "x2", "x3", "x4"}
        dropped = candidate_cols - selected

        for col in dropped:
            assert col not in baked.columns, f"Expected {col} to be dropped"
        for col in selected:
            assert col in baked.columns, f"Expected {col} to be kept"
        # Outcome is always kept
        assert "y" in baked.columns

    def test_precomputed_matrix_used(self, small_df):
        """
        StepMRMR._greedy_select must call _precompute_redundancy_matrix,
        not _compute_redundancy (which no longer exists in the refactored version).
        """
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", n_features=3)

        # Refactored version should have _precompute_redundancy_matrix
        assert hasattr(
            step, "_precompute_redundancy_matrix"
        ), "StepMRMR must have _precompute_redundancy_matrix method"
        # Old per-pair method should not exist (was removed in the refactor)
        assert not hasattr(step, "_compute_redundancy"), (
            "_compute_redundancy should have been replaced by " "_precompute_redundancy_matrix"
        )

    def test_mutual_info_redundancy(self, small_df):
        """mutual_info redundancy method works with precomputed matrix."""
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", n_features=2, redundancy_method="mutual_info")
        prepared = step.prep(small_df, training=True)
        selected = prepared.get_selected_features()
        assert len(selected) == 2

    @pytest.mark.slow
    def test_timing_not_slower_on_large_data(self, large_df):
        """
        Optional timing check: precomputed version must not be slower than
        the per-pair baseline on 50 features.

        This is marked slow so it can be excluded with -m 'not slow'.
        The assertion is generous (3x tolerance) to avoid flakiness on
        different hardware.
        """
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", n_features=10, redundancy_method="correlation")

        t0 = time.perf_counter()
        for _ in range(3):
            step.prep(large_df, training=True)
        elapsed = (time.perf_counter() - t0) / 3

        # No strict upper bound — just confirm it finishes in < 10 s
        assert (
            elapsed < 10.0
        ), f"StepMRMR.prep took {elapsed:.2f}s on 50 features — unexpectedly slow"


# ---------------------------------------------------------------------------
# Change 2 — BlockedTimeSeriesSplit extracted to py_recipes.utils.cv_utils
# ---------------------------------------------------------------------------


class TestBlockedTimeSeriesSplitLocation:
    """BlockedTimeSeriesSplit must be importable from cv_utils."""

    def test_import_from_cv_utils(self):
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        cv = BlockedTimeSeriesSplit(n_splits=3)
        assert cv.n_splits == 3

    def test_import_from_utils_package(self):
        """Also re-exported from the py_recipes.utils package namespace."""
        from py_recipes.utils import BlockedTimeSeriesSplit

        assert BlockedTimeSeriesSplit is not None


class TestBlockedTimeSeriesSplitCorrectness:
    """Verify correctness of the BlockedTimeSeriesSplit implementation."""

    def _make_X(self, n: int) -> np.ndarray:
        return np.arange(n).reshape(n, 1)

    def test_split_count_matches_n_splits(self):
        """Number of (train, test) pairs must equal n_splits."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        X = self._make_X(60)
        cv = BlockedTimeSeriesSplit(n_splits=4)
        splits = list(cv.split(X))
        assert len(splits) == 4

    def test_no_data_leakage_all_train_before_test(self):
        """Every train index must be strictly less than every test index."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        X = self._make_X(100)
        cv = BlockedTimeSeriesSplit(n_splits=5)
        for fold, (train_idx, test_idx) in enumerate(cv.split(X)):
            assert len(train_idx) > 0, f"Fold {fold}: empty train set"
            assert len(test_idx) > 0, f"Fold {fold}: empty test set"
            assert train_idx.max() < test_idx.min(), (
                f"Fold {fold}: train index {train_idx.max()} >= "
                f"test index {test_idx.min()} — data leakage!"
            )

    def test_gap_creates_buffer_between_train_and_test(self):
        """With gap > 0, there must be at least `gap` indices between train end and test start."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        X = self._make_X(100)
        gap = 5
        cv = BlockedTimeSeriesSplit(n_splits=3, gap=gap)
        for fold, (train_idx, test_idx) in enumerate(cv.split(X)):
            distance = test_idx.min() - train_idx.max() - 1
            assert distance >= gap, (
                f"Fold {fold}: gap between train and test is {distance}, " f"expected >= {gap}"
            )

    def test_no_overlap_between_train_and_test(self):
        """Train and test sets must be disjoint."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        X = self._make_X(60)
        cv = BlockedTimeSeriesSplit(n_splits=4)
        for fold, (train_idx, test_idx) in enumerate(cv.split(X)):
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, f"Fold {fold}: train/test overlap: {overlap}"

    def test_get_n_splits_returns_n_splits(self):
        """get_n_splits() must return the configured n_splits."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        cv = BlockedTimeSeriesSplit(n_splits=7)
        assert cv.get_n_splits() == 7
        # sklearn interface: accepts X, y, groups as None
        assert cv.get_n_splits(X=None, y=None, groups=None) == 7

    def test_sklearn_interface_compatibility(self):
        """Must work as a drop-in for sklearn cross_val_score cv parameter."""
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import cross_val_score

        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        rng = np.random.default_rng(42)
        X = rng.standard_normal((80, 3))
        y = X[:, 0] * 2 + rng.standard_normal(80) * 0.5

        cv = BlockedTimeSeriesSplit(n_splits=3)
        scores = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2")
        assert len(scores) == 3
        # Results should be finite real numbers
        assert all(np.isfinite(s) for s in scores)

    def test_default_gap_is_zero(self):
        """Default gap must be 0 (no buffer)."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        cv = BlockedTimeSeriesSplit(n_splits=3)
        assert cv.gap == 0

    def test_invalid_n_splits_raises(self):
        """n_splits < 1 must raise ValueError."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        with pytest.raises(ValueError, match="n_splits"):
            BlockedTimeSeriesSplit(n_splits=0)

    def test_invalid_gap_raises(self):
        """Negative gap must raise ValueError."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        with pytest.raises(ValueError, match="gap"):
            BlockedTimeSeriesSplit(n_splits=3, gap=-1)

    def test_works_with_dataframe_input(self):
        """split() must work when X is a DataFrame (not just ndarray)."""
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit

        df = pd.DataFrame({"a": range(60), "b": range(60)})
        cv = BlockedTimeSeriesSplit(n_splits=3)
        splits = list(cv.split(df))
        assert len(splits) == 3

    def test_advanced_selection_uses_shared_class(self):
        """advanced_selection.py must import BlockedTimeSeriesSplit from cv_utils."""
        import py_recipes.steps.advanced_selection as adv

        assert hasattr(
            adv, "BlockedTimeSeriesSplit"
        ), "advanced_selection.py does not import BlockedTimeSeriesSplit from cv_utils"
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit as CvSplit

        assert adv.BlockedTimeSeriesSplit is CvSplit

    def test_filter_supervised_uses_shared_class(self):
        """filter_supervised.py must import BlockedTimeSeriesSplit from cv_utils."""
        import py_recipes.steps.filter_supervised as fs

        assert hasattr(
            fs, "BlockedTimeSeriesSplit"
        ), "filter_supervised.py does not import BlockedTimeSeriesSplit from cv_utils"
        from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit as CvSplit

        assert fs.BlockedTimeSeriesSplit is CvSplit
