"""
Tests for vfold_cv() function - V-fold cross-validation

Tests cover:
- Basic k-fold splitting
- Stratified splitting
- Seed reproducibility
- Edge cases (v=2, v=n, v > n)
- Data sizes (small, medium)
- Column preservation
- Repeats
- Fold sizes and balance
- No data leakage between folds
"""

import pytest
import pandas as pd
import numpy as np
import warnings

from py_rsample import vfold_cv, VFoldCV

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def small_data():
    """Small dataset for testing (10 rows)."""
    return pd.DataFrame(
        {
            "y": range(10),
            "x1": np.arange(10) * 2.0,
            "x2": np.arange(10) * 3.0,
        }
    )


@pytest.fixture
def medium_data():
    """Medium dataset for testing (100 rows)."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "y": np.random.randn(100),
            "x1": np.random.randn(100) * 2 + 10,
            "x2": np.random.randn(100) * 3 + 5,
            "group": np.repeat(["A", "B", "C", "D"], 25),
        }
    )


@pytest.fixture
def stratified_data():
    """Dataset with imbalanced classes for stratification testing."""
    return pd.DataFrame(
        {
            "y": np.arange(50),
            "x": np.random.randn(50),
            "class": ["positive"] * 10 + ["negative"] * 40,
        }
    )


# ============================================================================
# Basic Functionality
# ============================================================================


class TestVFoldCVBasic:
    """Test basic vfold_cv() functionality."""

    def test_default_10_fold(self, medium_data):
        """Test default 10-fold CV."""
        folds = vfold_cv(medium_data, seed=42)

        assert isinstance(folds, VFoldCV)
        assert len(folds) == 10
        assert folds.v == 10
        assert folds.stratified is False
        assert folds.strata is None

    def test_custom_fold_count(self, small_data):
        """Test with custom v (5-fold)."""
        folds = vfold_cv(small_data, v=5, seed=42)

        assert len(folds) == 5
        assert folds.v == 5

    def test_2_fold(self, small_data):
        """Test minimum v=2 (effectively a train/test split)."""
        folds = vfold_cv(small_data, v=2, seed=42)

        assert len(folds) == 2
        for fold in folds:
            train = fold.training()
            test = fold.testing()
            assert len(train) + len(test) == len(small_data)
            assert len(train) == 5
            assert len(test) == 5

    def test_v_equals_n_loocv(self, small_data):
        """Test v=n (Leave-One-Out CV)."""
        n = len(small_data)
        folds = vfold_cv(small_data, v=n, seed=42)

        assert len(folds) == n
        for fold in folds:
            train = fold.training()
            test = fold.testing()
            assert len(test) == 1
            assert len(train) == n - 1

    def test_v_less_than_2_raises_error(self, small_data):
        """Test that v < 2 raises ValueError."""
        with pytest.raises(ValueError, match="v must be at least 2"):
            vfold_cv(small_data, v=1)

    def test_v_exceeds_row_count_raises_error(self):
        """Test that v > len(data) raises ValueError instead of silently
        producing folds with empty test sets (np.array_split(indices, v)
        would otherwise yield empty out_id arrays for the excess folds)."""
        data = pd.DataFrame({"y": range(3), "x": range(3)})
        with pytest.raises(ValueError, match=r"v=5 exceeds number of rows \(3\)"):
            vfold_cv(data, v=5, seed=0)

    def test_fold_ids(self, small_data):
        """Test that fold IDs are assigned correctly."""
        folds = vfold_cv(small_data, v=5, seed=42)

        for i, fold in enumerate(folds):
            expected_id = f"Fold{i+1:02d}"
            assert fold._split.id == expected_id

    def test_3_fold(self, small_data):
        """Test 3-fold CV."""
        folds = vfold_cv(small_data, v=3, seed=42)

        assert len(folds) == 3
        for fold in folds:
            train = fold.training()
            test = fold.testing()
            # Each fold should have roughly 10/3 = 3-4 test observations
            assert len(test) >= 3
            assert len(test) <= 4
            assert len(train) >= 6
            assert len(train) <= 7


# ============================================================================
# Data Integrity
# ============================================================================


class TestVFoldCVDataIntegrity:
    """Test data integrity in vfold_cv splits."""

    def test_no_data_leakage(self, medium_data):
        """Test that training and testing sets do not overlap (by positional indices)."""
        folds = vfold_cv(medium_data, v=5, seed=42)

        for fold in folds:
            # Use underlying positional indices since reset_index resets them
            train_pos = set(fold._split.in_id.tolist())
            test_pos = set(fold._split.out_id.tolist())
            assert len(train_pos & test_pos) == 0, "Train and test positional indices overlap"

    def test_all_data_used(self, medium_data):
        """Test that all data points appear across test folds (total count matches)."""
        folds = vfold_cv(medium_data, v=5, seed=42)

        total_test_rows = sum(len(fold.testing()) for fold in folds)
        assert total_test_rows == len(
            medium_data
        ), "Total test observations should equal dataset size"

    def test_each_observation_tested_once(self, medium_data):
        """Test that each observation appears exactly once in test sets (by value)."""
        folds = vfold_cv(medium_data, v=5, seed=42)

        # Use the underlying split's out_id to track positional indices
        all_positional_indices = []
        for fold in folds:
            all_positional_indices.extend(fold._split.out_id.tolist())

        # No duplicates in positional indices
        assert len(all_positional_indices) == len(
            set(all_positional_indices)
        ), "Some observations appear in multiple test sets"
        assert len(all_positional_indices) == len(medium_data)

    def test_column_preservation(self, medium_data):
        """Test that all columns are preserved in splits."""
        folds = vfold_cv(medium_data, v=5, seed=42)

        for fold in folds:
            train = fold.training()
            test = fold.testing()
            assert list(train.columns) == list(medium_data.columns)
            assert list(test.columns) == list(medium_data.columns)

    def test_dtypes_preserved(self, medium_data):
        """Test that data types are preserved in splits."""
        folds = vfold_cv(medium_data, v=5, seed=42)

        for fold in folds:
            train = fold.training()
            test = fold.testing()
            for col in medium_data.columns:
                assert (
                    train[col].dtype == medium_data[col].dtype
                ), f"dtype changed for column {col} in training"
                assert (
                    test[col].dtype == medium_data[col].dtype
                ), f"dtype changed for column {col} in testing"


# ============================================================================
# Fold Balance
# ============================================================================


class TestVFoldCVBalance:
    """Test fold size balance."""

    def test_fold_sizes_balanced(self, medium_data):
        """Test that fold sizes are approximately equal."""
        folds = vfold_cv(medium_data, v=5, seed=42)

        test_sizes = [len(fold.testing()) for fold in folds]
        # For 100 rows / 5 folds = 20 each (exactly balanced)
        assert all(s == 20 for s in test_sizes)

    def test_fold_sizes_uneven_split(self):
        """Test fold sizes when n is not divisible by v."""
        data = pd.DataFrame({"y": range(13), "x": range(13)})
        folds = vfold_cv(data, v=5, seed=42)

        test_sizes = [len(fold.testing()) for fold in folds]
        # 13 / 5 = 2 or 3 per fold
        assert min(test_sizes) >= 2
        assert max(test_sizes) <= 3
        assert sum(test_sizes) == 13


# ============================================================================
# Reproducibility
# ============================================================================


class TestVFoldCVReproducibility:
    """Test seed reproducibility."""

    def test_same_seed_same_splits(self, medium_data):
        """Test that same seed produces identical splits."""
        folds1 = vfold_cv(medium_data, v=5, seed=42)
        folds2 = vfold_cv(medium_data, v=5, seed=42)

        for f1, f2 in zip(folds1, folds2):
            pd.testing.assert_frame_equal(f1.training(), f2.training())
            pd.testing.assert_frame_equal(f1.testing(), f2.testing())

    def test_different_seed_different_splits(self, medium_data):
        """Test that different seeds produce different splits."""
        folds1 = vfold_cv(medium_data, v=5, seed=42)
        folds2 = vfold_cv(medium_data, v=5, seed=99)

        # At least one fold should differ
        any_different = False
        for f1, f2 in zip(folds1, folds2):
            if not f1.testing().equals(f2.testing()):
                any_different = True
                break
        assert any_different, "Different seeds produced identical splits"

    def test_no_seed_randomness(self, medium_data):
        """Test that no seed produces (likely) different results each time."""
        folds1 = vfold_cv(medium_data, v=5)
        folds2 = vfold_cv(medium_data, v=5)

        # Very unlikely to get identical results without seed
        # But we just verify it runs without error
        assert len(folds1) == 5
        assert len(folds2) == 5


# ============================================================================
# Stratification
# ============================================================================


class TestVFoldCVStratification:
    """Test stratified sampling."""

    def test_stratified_basic(self, stratified_data):
        """Test stratified CV preserves class proportions."""
        folds = vfold_cv(stratified_data, v=5, strata="class", seed=42)

        assert folds.stratified is True
        assert folds.strata == "class"

        # Each fold should have roughly proportional representation
        for fold in folds:
            test = fold.testing()
            pos_count = (test["class"] == "positive").sum()
            neg_count = (test["class"] == "negative").sum()
            # Original ratio: 10/40 = 0.25, each test fold ~10 obs
            # Expect ~2 positive and ~8 negative per fold
            assert pos_count >= 1, "Positive class missing from test fold"
            assert neg_count >= 5, "Too few negative class in test fold"

    def test_stratified_all_classes_represented(self, stratified_data):
        """Test that all classes appear in each fold's training set."""
        folds = vfold_cv(stratified_data, v=5, strata="class", seed=42)

        for fold in folds:
            train = fold.training()
            classes_in_train = set(train["class"].unique())
            assert classes_in_train == {
                "positive",
                "negative",
            }, "Not all classes present in training fold"

    def test_stratified_invalid_column_raises(self, stratified_data):
        """Test that invalid strata column raises error."""
        with pytest.raises((ValueError, KeyError)):
            vfold_cv(stratified_data, v=5, strata="nonexistent", seed=42)

    def test_small_strata_warning(self):
        """Test warning when strata has fewer samples than v."""
        data = pd.DataFrame(
            {
                "y": range(20),
                "x": range(20),
                "class": ["rare"] * 3 + ["common"] * 17,
            }
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            vfold_cv(data, v=5, strata="class", seed=42)
            strata_warnings = [x for x in w if "strata" in str(x.message).lower()]
            assert len(strata_warnings) >= 1, "Expected warning about small strata"


# ============================================================================
# Repeats
# ============================================================================


class TestVFoldCVRepeats:
    """Test repeated cross-validation."""

    def test_repeats_multiplies_folds(self, small_data):
        """Test that repeats=3 produces 3x the folds."""
        folds = vfold_cv(small_data, v=5, repeats=3, seed=42)

        assert len(folds) == 15  # 5 folds * 3 repeats

    def test_repeats_fold_ids(self, small_data):
        """Test that repeated fold IDs include repeat number."""
        folds = vfold_cv(small_data, v=3, repeats=2, seed=42)

        ids = [fold._split.id for fold in folds]
        assert "Repeat1_Fold01" in ids
        assert "Repeat1_Fold02" in ids
        assert "Repeat1_Fold03" in ids
        assert "Repeat2_Fold01" in ids
        assert "Repeat2_Fold02" in ids
        assert "Repeat2_Fold03" in ids


# ============================================================================
# VFoldCV Container
# ============================================================================


class TestVFoldCVContainer:
    """Test VFoldCV container behavior."""

    def test_iteration(self, small_data):
        """Test that VFoldCV is iterable."""
        folds = vfold_cv(small_data, v=5, seed=42)

        count = 0
        for fold in folds:
            count += 1
            train = fold.training()
            test = fold.testing()
            assert isinstance(train, pd.DataFrame)
            assert isinstance(test, pd.DataFrame)
        assert count == 5

    def test_indexing(self, small_data):
        """Test that VFoldCV supports indexing."""
        folds = vfold_cv(small_data, v=5, seed=42)

        first_fold = folds[0]
        last_fold = folds[4]
        assert isinstance(first_fold.training(), pd.DataFrame)
        assert isinstance(last_fold.testing(), pd.DataFrame)

    def test_len(self, small_data):
        """Test that len(VFoldCV) returns correct count."""
        folds = vfold_cv(small_data, v=5, seed=42)
        assert len(folds) == 5

    def test_training_testing_aliases(self, small_data):
        """Test that training()/analysis() and testing()/assessment() are aliases."""
        folds = vfold_cv(small_data, v=3, seed=42)

        for fold in folds:
            pd.testing.assert_frame_equal(fold.training(), fold.analysis())
            pd.testing.assert_frame_equal(fold.testing(), fold.assessment())


# ============================================================================
# Edge Cases
# ============================================================================


class TestVFoldCVEdgeCases:
    """Test edge cases."""

    def test_very_small_dataset(self):
        """Test with minimal dataset (2 rows, v=2)."""
        data = pd.DataFrame({"y": [1, 2], "x": [10, 20]})
        folds = vfold_cv(data, v=2, seed=42)

        assert len(folds) == 2
        for fold in folds:
            assert len(fold.training()) == 1
            assert len(fold.testing()) == 1

    def test_single_column(self):
        """Test with single-column DataFrame."""
        data = pd.DataFrame({"y": range(20)})
        folds = vfold_cv(data, v=5, seed=42)

        assert len(folds) == 5
        for fold in folds:
            assert list(fold.training().columns) == ["y"]
            assert list(fold.testing().columns) == ["y"]

    def test_with_missing_values(self):
        """Test that missing values are preserved (not dropped)."""
        data = pd.DataFrame(
            {
                "y": [1, np.nan, 3, 4, np.nan, 6, 7, 8, 9, 10],
                "x": range(10),
            }
        )
        folds = vfold_cv(data, v=5, seed=42)

        total_test_rows = sum(len(fold.testing()) for fold in folds)
        assert total_test_rows == 10, "Missing values should not be dropped"

    def test_large_v_for_small_data(self):
        """Test when v equals number of rows."""
        data = pd.DataFrame({"y": range(5), "x": range(5)})
        folds = vfold_cv(data, v=5, seed=42)

        assert len(folds) == 5
        for fold in folds:
            assert len(fold.testing()) == 1
            assert len(fold.training()) == 4

    def test_values_preserved_across_folds(self):
        """Test that original data values are preserved across folds."""
        data = pd.DataFrame(
            {
                "y": range(10),
                "x": np.arange(10) * 100.0,
            }
        )
        folds = vfold_cv(data, v=5, seed=42)

        # Collect all y values from test sets
        all_test_y = []
        for fold in folds:
            test = fold.testing()
            all_test_y.extend(test["y"].tolist())

        assert sorted(all_test_y) == list(
            range(10)
        ), "All original y values should appear exactly once across test folds"
