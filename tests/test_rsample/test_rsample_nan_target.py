"""
Tests for NaN-aware target filtering in py_rsample splitting functions.

Tests the `target` and `drop_na_target` parameters added to:
- initial_time_split()
- time_series_cv() / TimeSeriesCV
- time_series_nested_cv()
- time_series_global_cv()
- vfold_cv()
"""

import warnings
import numpy as np
import pandas as pd
import pytest

from py_rsample.initial_split import initial_time_split
from py_rsample.time_series_cv import (
    time_series_cv,
    time_series_nested_cv,
    time_series_global_cv,
)
from py_rsample.vfold_cv import vfold_cv

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ts_data():
    """Time series data with trailing NaN target rows (like future forecast rows)."""
    n_valid = 100
    n_nan = 20
    dates = pd.date_range("2020-01-01", periods=n_valid + n_nan, freq="D")
    target = list(np.random.default_rng(42).normal(10, 2, n_valid)) + [np.nan] * n_nan
    return pd.DataFrame(
        {
            "date": dates,
            "x1": np.random.default_rng(42).normal(0, 1, n_valid + n_nan),
            "y": target,
        }
    )


@pytest.fixture
def grouped_ts_data():
    """Grouped time series with NaN targets in some groups."""
    rows = []
    rng = np.random.default_rng(99)
    for group in ["A", "B"]:
        n_valid = 60
        n_nan = 10 if group == "A" else 5
        dates = pd.date_range("2021-01-01", periods=n_valid + n_nan, freq="ME")
        target = list(rng.normal(50, 5, n_valid)) + [np.nan] * n_nan
        for i, d in enumerate(dates):
            rows.append({"group": group, "date": d, "x": rng.normal(), "y": target[i]})
    return pd.DataFrame(rows)


@pytest.fixture
def plain_data():
    """Non-time-series data with some NaN targets."""
    rng = np.random.default_rng(7)
    n = 50
    y = rng.normal(0, 1, n).tolist()
    # Inject NaN at specific positions
    for idx in [5, 10, 15, 40, 45]:
        y[idx] = np.nan
    return pd.DataFrame(
        {
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "y": y,
        }
    )


# ---------------------------------------------------------------------------
# initial_time_split tests
# ---------------------------------------------------------------------------


class TestInitialTimeSplitNaN:
    def test_drops_nan_target(self, ts_data):
        """NaN rows removed when target specified."""
        split = initial_time_split(ts_data, prop=0.8, target="y")
        train = split.training()
        test = split.testing()
        # No NaN in either split's target
        assert train["y"].isna().sum() == 0
        assert test["y"].isna().sum() == 0
        # Total rows should equal original valid rows (100)
        assert len(train) + len(test) == 100

    def test_no_target_preserves_nans(self, ts_data):
        """Without target param, NaN rows are preserved (backward compat)."""
        split = initial_time_split(ts_data, prop=0.8)
        train = split.training()
        test = split.testing()
        total = len(train) + len(test)
        assert total == 120  # All rows including NaN

    def test_warns_on_drop(self, ts_data):
        """A UserWarning is issued when NaN rows are dropped."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            initial_time_split(ts_data, prop=0.8, target="y")
            nan_warnings = [x for x in w if "Dropped" in str(x.message) and "NaN" in str(x.message)]
            assert (
                len(nan_warnings) >= 1
            ), f"Expected NaN drop warning, got {[str(x.message) for x in w]}"
            assert "20 row(s)" in str(nan_warnings[0].message)

    def test_drop_na_false_keeps_nans(self, ts_data):
        """drop_na_target=False keeps NaN rows."""
        split = initial_time_split(ts_data, prop=0.8, target="y", drop_na_target=False)
        train = split.training()
        test = split.testing()
        total = len(train) + len(test)
        assert total == 120

    def test_target_not_found_raises(self, ts_data):
        """ValueError raised if target column doesn't exist."""
        with pytest.raises(ValueError, match="not found in data columns"):
            initial_time_split(ts_data, prop=0.8, target="nonexistent")

    def test_all_nan_target_raises(self):
        """ValueError raised if target is entirely NaN."""
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=10, freq="D"),
                "y": [np.nan] * 10,
            }
        )
        with pytest.raises(ValueError, match="All 10 rows have NaN"):
            initial_time_split(df, prop=0.8, target="y")

    def test_no_nan_no_warning(self):
        """No warning when target has no NaN values."""
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=50, freq="D"),
                "y": range(50),
            }
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            initial_time_split(df, prop=0.8, target="y")
            nan_warnings = [x for x in w if "Dropped" in str(x.message)]
            assert len(nan_warnings) == 0

    def test_date_mode_with_target(self, ts_data):
        """Explicit date mode also respects target filtering."""
        split = initial_time_split(
            ts_data,
            date_column="date",
            train_start="2020-01-01",
            train_end="2020-03-01",
            test_start="2020-03-02",
            test_end="2020-04-10",
            target="y",
        )
        train = split.training()
        test = split.testing()
        assert train["y"].isna().sum() == 0
        assert test["y"].isna().sum() == 0


# ---------------------------------------------------------------------------
# time_series_cv tests
# ---------------------------------------------------------------------------


class TestTimeSeriesCVNaN:
    def test_drops_nan_target(self, ts_data):
        """CV splits exclude NaN target rows."""
        cv = time_series_cv(ts_data, date_column="date", initial=50, assess=10, target="y")
        for split in cv:
            train = split.training()
            test = split.testing()
            assert train["y"].isna().sum() == 0
            assert test["y"].isna().sum() == 0

    def test_no_target_backward_compat(self, ts_data):
        """Without target, NaN rows are included as before (total includes NaN rows)."""
        cv = time_series_cv(ts_data, date_column="date", initial=80, assess=40)
        # Should get 1 fold: 80 train + 40 test = 120 rows (includes NaN rows)
        assert len(cv) >= 1
        split = cv[0]
        total = len(split.training()) + len(split.testing())
        assert total == 120  # All rows including NaN
        # Test set should contain NaN rows (the trailing 20)
        assert split.testing()["y"].isna().sum() > 0


# ---------------------------------------------------------------------------
# time_series_nested_cv tests
# ---------------------------------------------------------------------------


class TestNestedCVNaN:
    def test_drops_nan_target_per_group(self, grouped_ts_data):
        """Per-group filtering removes NaN rows from each group independently."""
        cv_by_group = time_series_nested_cv(
            grouped_ts_data,
            group_col="group",
            date_column="date",
            initial=30,
            assess=5,
            target="y",
        )
        for group_name, cv in cv_by_group.items():
            for split in cv:
                train = split.training()
                test = split.testing()
                assert train["y"].isna().sum() == 0, f"NaN in train for group {group_name}"
                assert test["y"].isna().sum() == 0, f"NaN in test for group {group_name}"


# ---------------------------------------------------------------------------
# time_series_global_cv tests
# ---------------------------------------------------------------------------


class TestGlobalCVNaN:
    def test_drops_nan_target(self, grouped_ts_data):
        """Global CV on full dataset also filters NaN target rows."""
        cv_by_group = time_series_global_cv(
            grouped_ts_data,
            group_col="group",
            date_column="date",
            initial=80,
            assess=10,
            target="y",
        )
        # All groups share the same CV object
        cv = list(cv_by_group.values())[0]
        for split in cv:
            train = split.training()
            test = split.testing()
            assert train["y"].isna().sum() == 0
            assert test["y"].isna().sum() == 0

    def test_fully_nan_group_excluded_not_phantom(self):
        """Regression test: a group whose target is entirely NaN (e.g. a
        newly-added panel member with only future placeholder rows) must not
        appear as a phantom key in the returned dict. Before the fix, `groups`
        was captured from the unfiltered data, so a fully-NaN group survived
        into `cv_by_group` even though `time_series_cv()`'s internal dropna()
        removed every one of its rows from the pooled CV dataset -- leaving
        that group's CV object with zero rows belonging to it.
        """
        rows = []
        for d in pd.date_range("2020-01-01", periods=150, freq="D"):
            rows.append({"group": "A", "date": d, "y": 1.0})
        for d in pd.date_range("2020-01-01", periods=150, freq="D"):
            rows.append({"group": "B", "date": d, "y": np.nan})  # no valid target at all
        data = pd.DataFrame(rows)

        cv_by_group = time_series_global_cv(
            data,
            group_col="group",
            date_column="date",
            initial=80,
            assess=10,
            target="y",
        )

        # Group B must not be a phantom key: it has zero valid rows.
        assert "B" not in cv_by_group
        assert list(cv_by_group.keys()) == ["A"]

        # The surviving group's underlying data must actually contain its own rows.
        cv_a = cv_by_group["A"]
        assert (cv_a.data["group"] == "A").sum() > 0
        assert (cv_a.data["group"] == "B").sum() == 0

    def test_partially_nan_group_still_present(self, grouped_ts_data):
        """A group with only SOME NaN target rows (not all) must still be
        present in the output, with only its NaN rows filtered out -- the
        fix must not over-broadly exclude partially-valid groups."""
        cv_by_group = time_series_global_cv(
            grouped_ts_data,
            group_col="group",
            date_column="date",
            initial=80,
            assess=10,
            target="y",
        )
        assert set(cv_by_group.keys()) == {"A", "B"}


# ---------------------------------------------------------------------------
# vfold_cv tests
# ---------------------------------------------------------------------------


class TestVFoldCVNaN:
    def test_drops_nan_target(self, plain_data):
        """V-fold CV excludes NaN target rows."""
        folds = vfold_cv(plain_data, v=5, seed=42, target="y")
        for fold in folds:
            train = fold.training()
            test = fold.testing()
            assert train["y"].isna().sum() == 0
            assert test["y"].isna().sum() == 0

    def test_total_rows_after_filter(self, plain_data):
        """Filtered folds have correct total row count."""
        n_nan = plain_data["y"].isna().sum()
        expected_rows = len(plain_data) - n_nan
        folds = vfold_cv(plain_data, v=5, seed=42, target="y")
        # Each row appears in exactly one test fold
        total_test = sum(len(fold.testing()) for fold in folds)
        assert total_test == expected_rows


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------


class TestBackwardCompat:
    def test_initial_time_split_default_unchanged(self):
        """Calling without target/drop_na_target works exactly as before."""
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=100, freq="D"),
                "y": list(range(90)) + [np.nan] * 10,
                "x": range(100),
            }
        )
        split = initial_time_split(df, prop=0.8)
        assert len(split.training()) + len(split.testing()) == 100

    def test_vfold_cv_default_unchanged(self):
        """Calling vfold_cv without target works exactly as before."""
        df = pd.DataFrame(
            {
                "y": list(range(45)) + [np.nan] * 5,
                "x": range(50),
            }
        )
        folds = vfold_cv(df, v=5, seed=1)
        total_test = sum(len(f.testing()) for f in folds)
        assert total_test == 50  # NaN rows included

    def test_time_series_cv_default_unchanged(self):
        """Calling time_series_cv without target works exactly as before."""
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=50, freq="D"),
                "y": list(range(40)) + [np.nan] * 10,
            }
        )
        cv = time_series_cv(df, date_column="date", initial=30, assess=10)
        for split in cv:
            total = len(split.training()) + len(split.testing())
            assert total > 0
