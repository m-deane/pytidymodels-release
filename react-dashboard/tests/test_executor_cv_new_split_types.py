"""Dashboard CV types backed by py_rsample split functions that were previously
unreachable (report 08, rows 8 and 12): purged_cv, combinatorial_purged_cv,
walk_forward_cv, sliding_index, sliding_period, plus drop_na_target passthrough
and the Sliding Window "Expanding" toggle.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_rsample.combinatorial_purged_cv import CombinatorialPurgedCV  # noqa: E402
from py_rsample.purged_cv import PurgedCV  # noqa: E402
from py_rsample.sliding import SlidingResamples  # noqa: E402
from py_rsample.time_series_cv import TimeSeriesCV  # noqa: E402
from py_rsample.walk_forward_cv import WalkForwardCV  # noqa: E402

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _executor(tmp_path, cv, n=120, with_date=True, nan_target=False):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"x1": rng.randn(n), "y": rng.randn(n) + 3})
    if nan_target:
        df.loc[[5, 6, 7], "y"] = np.nan
    if with_date:
        df["date"] = pd.date_range("2020-01-01", periods=n, freq="D")
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    config = {"column_roles": {"target": "y", "date": "date"}, "cv": cv}
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


def _assert_folds(cv, expected_len=None):
    folds = list(cv)
    assert len(folds) > 0
    if expected_len is not None:
        assert len(folds) == expected_len
    for f in folds:
        assert len(f.training()) > 0
        assert len(f.testing()) > 0
    return folds


class TestNewSplitTypes:
    def test_purged_cv(self, tmp_path):
        ex = _executor(tmp_path, {"type": "purged_cv", "v": 4, "purge": 2, "embargo": 1})
        cv = ex._create_cv_splits()
        assert isinstance(cv, PurgedCV)
        folds = _assert_folds(cv, 4)
        # purge/embargo actually applied: training excludes rows next to the test block
        full = _executor(tmp_path, {"type": "purged_cv", "v": 4})._create_cv_splits()
        assert len(folds[1].training()) < len(list(full)[1].training())

    def test_combinatorial_purged_cv(self, tmp_path):
        ex = _executor(
            tmp_path,
            {"type": "combinatorial_purged_cv", "n_groups": 5, "k_test": 2, "horizon": 1, "embargo": 1},
        )
        cv = ex._create_cv_splits()
        assert isinstance(cv, CombinatorialPurgedCV)
        _assert_folds(cv, 10)  # C(5, 2)

    def test_walk_forward_cv(self, tmp_path):
        ex = _executor(
            tmp_path,
            {"type": "walk_forward_cv", "rebalance": "weekly", "embargo": 1, "min_train": 20},
        )
        cv = ex._create_cv_splits()
        assert isinstance(cv, WalkForwardCV)
        _assert_folds(cv)

    def test_sliding_index(self, tmp_path):
        ex = _executor(
            tmp_path,
            {"type": "sliding_index", "lookback": 30, "assess_start": 1, "assess_stop": 7, "step": 7},
        )
        cv = ex._create_cv_splits()
        assert isinstance(cv, SlidingResamples)
        _assert_folds(cv)

    def test_sliding_period(self, tmp_path):
        ex = _executor(
            tmp_path,
            {"type": "sliding_period", "period": "month", "lookback": 1, "assess_start": 1, "assess_stop": 1},
        )
        cv = ex._create_cv_splits()
        assert isinstance(cv, SlidingResamples)
        _assert_folds(cv)

    @pytest.mark.parametrize(
        "cv_type", ["combinatorial_purged_cv", "walk_forward_cv", "sliding_index", "sliding_period"]
    )
    def test_date_required_types_raise_without_date(self, tmp_path, cv_type):
        ex = _executor(tmp_path, {"type": cv_type}, with_date=False)
        ex.config["column_roles"].pop("date")
        with pytest.raises(ValueError, match="date column"):
            ex._create_cv_splits()

    def test_purged_cv_without_date_uses_row_order(self, tmp_path):
        ex = _executor(tmp_path, {"type": "purged_cv", "v": 3}, with_date=False)
        ex.config["column_roles"].pop("date")
        _assert_folds(ex._create_cv_splits(), 3)

    def test_purged_cv_invalid_param_surfaces(self, tmp_path):
        ex = _executor(tmp_path, {"type": "combinatorial_purged_cv", "n_groups": 3, "k_test": 3})
        with pytest.raises(ValueError):
            ex._create_cv_splits()


class TestDropNaTargetPassthrough:
    def test_false_keeps_nan_target_rows(self, tmp_path):
        keep = _executor(
            tmp_path, {"type": "purged_cv", "v": 3, "drop_na_target": False}, nan_target=True
        )._create_cv_splits()
        drop = _executor(
            tmp_path, {"type": "purged_cv", "v": 3, "drop_na_target": True}, nan_target=True
        )._create_cv_splits()
        n_keep = sum(len(f.training()) + len(f.testing()) for f in keep)
        n_drop = sum(len(f.training()) + len(f.testing()) for f in drop)
        assert n_keep > n_drop

    def test_time_series_cv_forwards_flag(self, tmp_path):
        base = {"type": "time_series_cv", "initial": 30, "assess": 10, "skip": 0}
        keep = _executor(tmp_path, {**base, "drop_na_target": False}, nan_target=True)._create_cv_splits()
        drop = _executor(tmp_path, {**base, "drop_na_target": True}, nan_target=True)._create_cv_splits()
        assert sum(len(f.training()) for f in keep) > sum(len(f.training()) for f in drop)

    def test_vfold_forwards_flag(self, tmp_path):
        keep = _executor(tmp_path, {"type": "vfold_cv", "v": 3, "drop_na_target": False}, nan_target=True)._create_cv_splits()
        drop = _executor(tmp_path, {"type": "vfold_cv", "v": 3, "drop_na_target": True}, nan_target=True)._create_cv_splits()
        assert sum(len(f.training()) for f in keep) > sum(len(f.training()) for f in drop)


class TestSlidingWindowCumulativeToggle:
    BASE = {"type": "sliding_window", "initial": 20, "assess": 10, "skip": 0, "slices": 3}

    def test_default_is_fixed_window(self, tmp_path):
        cv = _executor(tmp_path, dict(self.BASE))._create_cv_splits()
        assert isinstance(cv, TimeSeriesCV)
        assert cv.cumulative is False

    def test_expanding_toggle_is_honoured(self, tmp_path):
        cv = _executor(tmp_path, {**self.BASE, "cumulative": True})._create_cv_splits()
        assert cv.cumulative is True
        sizes = [len(f.training()) for f in cv]
        assert sizes == sorted(sizes) and sizes[-1] > sizes[0]

    def test_fixed_window_keeps_size(self, tmp_path):
        cv = _executor(tmp_path, {**self.BASE, "cumulative": False})._create_cv_splits()
        assert len({len(f.training()) for f in cv}) == 1
