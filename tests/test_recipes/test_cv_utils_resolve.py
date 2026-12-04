"""
Tests for the standardized CV-splitter helper used by feature-selection steps.

Covers py_recipes/utils/cv_utils.py::resolve_cv_splitter and warn_non_timeseries_cv,
which centralize the cv_type -> splitter mapping so every selection step defaults
to a time-series-safe split, honours `gap`, and warns on shuffled k-fold.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, TimeSeriesSplit

from py_recipes.utils.cv_utils import (
    BlockedTimeSeriesSplit,
    WindowedTimeSeriesSplit,
    CV_TYPES,
    resolve_cv_splitter,
    warn_non_timeseries_cv,
)


class TestResolveCvSplitter:
    def test_default_is_timeseries(self):
        cv = resolve_cv_splitter(n_splits=3)
        assert isinstance(cv, TimeSeriesSplit)
        assert cv.get_n_splits() == 3

    def test_timeseries_honours_gap(self):
        """The old per-step dispatch silently ignored gap on the timeseries path."""
        cv = resolve_cv_splitter(cv_type="timeseries", n_splits=3, gap=5)
        assert isinstance(cv, TimeSeriesSplit)
        assert cv.gap == 5

    def test_default_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            resolve_cv_splitter(cv_type="timeseries", n_splits=3, gap=2)

    def test_blocked_returns_blocked_split_with_gap(self):
        cv = resolve_cv_splitter(cv_type="blocked", n_splits=4, gap=2)
        assert isinstance(cv, BlockedTimeSeriesSplit)
        assert cv.n_splits == 4
        assert cv.gap == 2

    def test_kfold_returns_kfold_and_warns(self, monkeypatch):
        recorded: list[str] = []

        def _capture(message, category=None, stacklevel=1, source=None):
            recorded.append(str(message))

        monkeypatch.setattr(warnings, "warn", _capture)
        cv = resolve_cv_splitter(cv_type="kfold", n_splits=3, random_state=0)
        assert isinstance(cv, KFold)
        assert cv.shuffle is True
        assert any("kfold" in msg.lower() for msg in recorded)

    def test_kfold_warning_suppressible(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # warn_on_leaky=False must not raise even though simplefilter='error'
            cv = resolve_cv_splitter(cv_type="kfold", n_splits=3, warn_on_leaky=False)
        assert isinstance(cv, KFold)

    def test_case_insensitive(self):
        assert isinstance(resolve_cv_splitter(cv_type="TimeSeries", n_splits=2), TimeSeriesSplit)

    def test_unknown_cv_type_raises(self):
        with pytest.raises(ValueError, match="unknown cv_type"):
            resolve_cv_splitter(cv_type="bogus", n_splits=3)

    def test_step_name_in_warning(self, monkeypatch):
        recorded: list[str] = []

        def _capture(message, category=None, stacklevel=1, source=None):
            recorded.append(str(message))

        monkeypatch.setattr(warnings, "warn", _capture)
        resolve_cv_splitter(cv_type="kfold", n_splits=3, step_name="StepFoo")
        assert any("StepFoo" in msg for msg in recorded)

    def test_splitter_actually_splits(self):
        """The returned object honours the sklearn split() interface."""
        X = np.arange(40).reshape(40, 1)
        cv = resolve_cv_splitter(cv_type="timeseries", n_splits=3, gap=1)
        folds = list(cv.split(X))
        assert len(folds) == 3
        for train_idx, test_idx in folds:
            # Forward-chaining: every train index precedes every test index.
            assert train_idx.max() < test_idx.min()

    def test_cv_types_constant(self):
        assert set(CV_TYPES) == {"timeseries", "blocked", "kfold"}


class TestWindowedTimeSeriesSplit:
    def test_expanding_window_is_forward_chaining(self):
        X = np.arange(100).reshape(100, 1)
        cv = WindowedTimeSeriesSplit(initial=40, assess=10, cumulative=True)
        folds = list(cv.split(X))
        assert len(folds) >= 1
        for train_idx, test_idx in folds:
            assert train_idx[0] == 0  # expanding from row 0
            assert train_idx.max() < test_idx.min()  # no look-ahead
            assert len(test_idx) == 10
        # Training window grows across folds.
        assert len(folds[-1][0]) > len(folds[0][0])

    def test_rolling_window_fixed_size(self):
        X = np.arange(100).reshape(100, 1)
        cv = WindowedTimeSeriesSplit(initial=40, assess=10, cumulative=False)
        folds = list(cv.split(X))
        assert all(len(train_idx) == 40 for train_idx, _ in folds)
        for train_idx, test_idx in folds:
            assert train_idx.max() < test_idx.min()

    def test_skip_increases_stride(self):
        X = np.arange(120).reshape(120, 1)
        no_skip = list(WindowedTimeSeriesSplit(initial=30, assess=10, skip=0).split(X))
        skipped = list(WindowedTimeSeriesSplit(initial=30, assess=10, skip=20).split(X))
        # Larger stride => fewer folds.
        assert len(skipped) < len(no_skip)

    def test_lag_creates_gap_between_train_and_test(self):
        X = np.arange(100).reshape(100, 1)
        cv = WindowedTimeSeriesSplit(initial=40, assess=10, lag=5)
        train_idx, test_idx = next(iter(cv.split(X)))
        assert test_idx.min() - train_idx.max() - 1 == 5  # exactly `lag` rows skipped

    def test_slice_limit_caps_folds(self):
        X = np.arange(200).reshape(200, 1)
        cv = WindowedTimeSeriesSplit(initial=20, assess=10, slice_limit=3)
        assert len(list(cv.split(X))) == 3

    def test_matches_py_rsample_integer_windows(self):
        """Indices must match py_rsample.time_series_cv's integer-window path."""
        from py_rsample import time_series_cv

        n = 80
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "y": np.arange(n, dtype=float),
            }
        )
        rs = time_series_cv(df, date_column="date", initial=30, assess=10, skip=5, cumulative=True)
        # y == row index, so training/testing 'y' values recover the indices
        # regardless of RSplit's internal attribute names.
        rs_folds = [
            (s.training()["y"].to_numpy().astype(int), s.testing()["y"].to_numpy().astype(int))
            for s in rs
        ]

        wt = WindowedTimeSeriesSplit(initial=30, assess=10, skip=5, cumulative=True)
        wt_folds = list(wt.split(np.arange(n).reshape(n, 1)))

        assert len(rs_folds) == len(wt_folds)
        for (rtr, rte), (wtr, wte) in zip(rs_folds, wt_folds):
            np.testing.assert_array_equal(rtr, wtr)
            np.testing.assert_array_equal(rte, wte)

    def test_resolve_returns_windowed_when_window_params_given(self):
        assert isinstance(
            resolve_cv_splitter(cv_type="timeseries", initial=40, assess=10),
            WindowedTimeSeriesSplit,
        )
        assert isinstance(
            resolve_cv_splitter(cv_type="timeseries", slice_limit=3),
            WindowedTimeSeriesSplit,
        )
        # No window params -> plain TimeSeriesSplit (backward compatible).
        assert isinstance(
            resolve_cv_splitter(cv_type="timeseries", n_splits=3),
            TimeSeriesSplit,
        )

    def test_resolve_blocked_with_window_is_rolling(self):
        cv = resolve_cv_splitter(cv_type="blocked", initial=30, assess=10, cumulative=True)
        assert isinstance(cv, WindowedTimeSeriesSplit)
        assert cv.cumulative is False  # blocked forces rolling


class TestWarnNonTimeseriesCv:
    def test_emits_user_warning(self):
        with pytest.warns(UserWarning, match="non-time-series"):
            warn_non_timeseries_cv("StepBar")

    def test_includes_step_name_and_detail(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_non_timeseries_cv("StepBar", detail="extra context here")
        msg = str(caught[0].message)
        assert "StepBar" in msg
        assert "extra context here" in msg
