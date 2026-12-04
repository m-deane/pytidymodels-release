"""
Tests for plot_cv_splits() in py_visualize/resampling.py.

Covers:
- Real py_rsample.time_series_cv() output (datetime x-axis, boundary lines)
- Real py_rsample.vfold_cv() output (no date column, row-position x-axis)
- max_folds truncation
- Explicit target_col / date_col overrides
- Auto-detection of target/date columns
- Subplot titles carry split id + train/test counts
- Height scales with number of folds
- Validation errors: empty splits, missing columns, no numeric target
"""

import numpy as np
import pandas as pd
import pytest

from py_rsample import time_series_cv, vfold_cv
from py_rsample.split import RSplit, Split
from py_visualize import plot_cv_splits

# ---------------------------------------------------------------------------
# Shared fixtures — real py_rsample splitters
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ts_data():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2020-01-01", periods=150, freq="D")
    sales = 100 + rng.normal(scale=3.0, size=150).cumsum()
    return pd.DataFrame({"date": dates, "sales": sales})


@pytest.fixture(scope="module")
def ts_cv(ts_data):
    return time_series_cv(
        ts_data,
        date_column="date",
        initial="60 days",
        assess="15 days",
        skip="15 days",
        cumulative=True,
    )


@pytest.fixture(scope="module")
def tabular_data():
    rng = np.random.default_rng(12)
    return pd.DataFrame(
        {
            "x1": rng.normal(size=60),
            "y": rng.normal(size=60),
        }
    )


@pytest.fixture(scope="module")
def cv_vfold(tabular_data):
    return vfold_cv(tabular_data, v=5, seed=42)


# ---------------------------------------------------------------------------
# time_series_cv: datetime x-axis
# ---------------------------------------------------------------------------


class TestPlotCvSplitsTimeSeriesCv:
    def test_returns_figure(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        assert fig is not None

    def test_two_traces_per_fold(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        assert len(fig.data) == 2 * len(ts_cv)

    def test_train_test_trace_names(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        assert fig.data[0].name == "Train"
        assert fig.data[1].name == "Test"

    def test_auto_detects_date_and_target(self, ts_cv):
        """date_col/target_col omitted: auto-detected from the fold's own data."""
        fig_auto = plot_cv_splits(ts_cv)
        fig_explicit = plot_cv_splits(ts_cv, target_col="sales", date_col="date")
        assert len(fig_auto.data) == len(fig_explicit.data)
        assert list(fig_auto.data[0].x) == list(fig_explicit.data[0].x)

    def test_lines_markers_mode_used_with_dates(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        assert fig.data[0].mode == "lines+markers"

    def test_x_axis_uses_dates(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        x_vals = pd.to_datetime(pd.Series(fig.data[0].x))
        assert pd.api.types.is_datetime64_any_dtype(x_vals)

    def test_subplot_titles_include_split_id_and_counts(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        titles = [ann.text for ann in fig.layout.annotations]
        assert len(titles) == len(ts_cv)
        for i, split in enumerate(ts_cv):
            assert split.split.id in titles[i]
            assert f"train={len(split.split.in_id)}" in titles[i]
            assert f"test={len(split.split.out_id)}" in titles[i]

    def test_train_test_row_counts_match_split(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        for i, split in enumerate(ts_cv):
            train_trace = fig.data[2 * i]
            test_trace = fig.data[2 * i + 1]
            assert len(train_trace.x) == len(split.split.in_id)
            assert len(test_trace.x) == len(split.split.out_id)

    def test_default_title_includes_fold_count(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales")
        assert f"{len(ts_cv)} folds" in str(fig.layout.title.text)

    def test_custom_title(self, ts_cv):
        fig = plot_cv_splits(ts_cv, target_col="sales", title="Expanding Window CV")
        assert "Expanding Window CV" in str(fig.layout.title.text)

    def test_height_scales_with_fold_count(self, ts_cv):
        fig_all = plot_cv_splits(ts_cv, target_col="sales", height_per_fold=150)
        fig_capped = plot_cv_splits(ts_cv, target_col="sales", max_folds=1, height_per_fold=150)
        assert fig_all.layout.height > fig_capped.layout.height

    def test_max_folds_truncates(self, ts_cv):
        assert len(ts_cv) >= 2
        fig = plot_cv_splits(ts_cv, target_col="sales", max_folds=1)
        assert len(fig.data) == 2


# ---------------------------------------------------------------------------
# vfold_cv: no date column, row-position x-axis
# ---------------------------------------------------------------------------


class TestPlotCvSplitsVfoldCv:
    def test_returns_figure(self, cv_vfold):
        fig = plot_cv_splits(cv_vfold, target_col="y")
        assert fig is not None

    def test_two_traces_per_fold(self, cv_vfold):
        fig = plot_cv_splits(cv_vfold, target_col="y")
        assert len(fig.data) == 2 * len(cv_vfold)
        assert len(cv_vfold) == 5

    def test_markers_only_mode_without_date_col(self, cv_vfold):
        fig = plot_cv_splits(cv_vfold, target_col="y")
        assert fig.data[0].mode == "markers"

    def test_x_axis_uses_row_positions(self, cv_vfold):
        fig = plot_cv_splits(cv_vfold, target_col="y")
        first_split = list(cv_vfold)[0]
        assert list(fig.data[0].x) == list(first_split.split.in_id)
        assert list(fig.data[1].x) == list(first_split.split.out_id)

    def test_train_test_row_counts_match_split(self, cv_vfold):
        fig = plot_cv_splits(cv_vfold, target_col="y")
        for i, split in enumerate(cv_vfold):
            train_trace = fig.data[2 * i]
            test_trace = fig.data[2 * i + 1]
            assert len(train_trace.x) == len(split.split.in_id)
            assert len(test_trace.x) == len(split.split.out_id)

    def test_folds_partition_all_rows_as_test_exactly_once(self, cv_vfold, tabular_data):
        """Standard v-fold CV: each row is the test set in exactly one fold."""
        all_test_indices = np.concatenate([s.split.out_id for s in cv_vfold])
        assert sorted(all_test_indices.tolist()) == list(range(len(tabular_data)))


# ---------------------------------------------------------------------------
# Accepts a plain list of RSplit (not just TimeSeriesCV/VFoldCV containers)
# ---------------------------------------------------------------------------


class TestPlotCvSplitsPlainList:
    def test_accepts_list_of_rsplits(self, ts_cv):
        fig = plot_cv_splits(list(ts_cv), target_col="sales")
        assert len(fig.data) == 2 * len(ts_cv)

    def test_accepts_manually_built_rsplit(self):
        data = pd.DataFrame({"val": np.arange(20, dtype=float)})
        split = Split(data=data, in_id=np.arange(0, 15), out_id=np.arange(15, 20), id="Manual01")
        fig = plot_cv_splits([RSplit(split)], target_col="val")
        assert len(fig.data) == 2
        assert len(fig.data[0].x) == 15
        assert len(fig.data[1].x) == 5


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


class TestPlotCvSplitsValidation:
    def test_empty_splits_raises(self):
        with pytest.raises(ValueError, match="no folds"):
            plot_cv_splits([])

    def test_invalid_target_col_raises(self, ts_cv):
        with pytest.raises(ValueError, match="no_such"):
            plot_cv_splits(ts_cv, target_col="no_such")

    def test_invalid_date_col_raises(self, ts_cv):
        with pytest.raises(ValueError, match="no_such"):
            plot_cv_splits(ts_cv, target_col="sales", date_col="no_such")

    def test_no_numeric_target_raises(self):
        data = pd.DataFrame({"label": ["a"] * 10})
        split = Split(data=data, in_id=np.arange(0, 7), out_id=np.arange(7, 10), id="S1")
        with pytest.raises(ValueError, match="No numeric target column"):
            plot_cv_splits([RSplit(split)])
