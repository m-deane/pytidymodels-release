"""internal_calibration_split on the widget_orders and series_1_to_10 fixtures.

``widget_orders`` is the Wave C panel: 20 daily rows, WO-001..WO-020, dates
from 2024-01-01, orders 100..119. Time-ordered cuts below are the rsample
floors, so the ids are the R result, not a draw.

``series_1_to_10`` is the rsample sliding-window fixture (x = 1..10,
lookback 4, assess_start 3, assess_stop 5). The first split's inner cut is
analysis positions 1:3 and calibration positions 4:5 (1-based), from
``tests/testthat/test-internal_calibration_split.R``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_rsample import (
    Split,
    analysis,
    assessment,
    calibration,
    get_split_args,
    group_vfold_cv,
    initial_time_split,
    initial_validation_split,
    initial_validation_time_split,
    internal_calibration_split,
    make_splits,
    manual_rset,
    sliding_index,
    sliding_period,
    sliding_window,
    time_series_cv,
    validation_set,
    vfold_cv,
    walk_forward_cv,
)
from py_rsample.split import RSplit


def widget_orders() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    return pd.DataFrame(
        {
            "order_id": [f"WO-{i:03d}" for i in range(1, 21)],
            "region": ["north" if i % 2 == 0 else "south" for i in range(20)],
            "date": dates,
            "orders": np.arange(100, 120),
        }
    )


def series_1_to_10() -> pd.DataFrame:
    return pd.DataFrame({"x": list(range(1, 11))})


def _ids(frame: pd.DataFrame) -> list:
    return frame["order_id"].tolist()


TIME_INNER_ANALYSIS = [f"WO-{i:03d}" for i in range(1, 10)]
TIME_INNER_CALIBRATION = ["WO-010", "WO-011", "WO-012"]
TIME_VALIDATION = [f"WO-{i:03d}" for i in range(13, 17)]
TIME_TEST = [f"WO-{i:03d}" for i in range(17, 21)]
# 0.6 / (0.6 + 0.2) is 0.7499... in IEEE, so floor(12 * ratio) is 8, not 9.
VAL_INNER_ANALYSIS = [f"WO-{i:03d}" for i in range(1, 9)]
VAL_INNER_CALIBRATION = ["WO-009", "WO-010", "WO-011", "WO-012"]


class TestWidgetOrdersTimeValidation:
    """Named golden fixture ``widget_orders``, prop (0.6, 0.2).

    Training is WO-001..WO-012 (12 rows). The training:validation ratio is
    ``0.6 / 0.8``. That quotient is just under 0.75 in IEEE arithmetic, so
    ``floor(12 * ratio)`` is 8. Calibration is WO-009..WO-012. Validation and
    test stay out. This is the same floor rsample applies.
    """

    def test_initial_validation_time_split_ids(self):
        data = widget_orders()
        outer = initial_validation_time_split(data, prop=(0.6, 0.2), date_column="date")
        inner = internal_calibration_split(outer, get_split_args(outer))
        assert _ids(analysis(inner)) == VAL_INNER_ANALYSIS
        assert _ids(calibration(inner)) == VAL_INNER_CALIBRATION
        assert _ids(inner.split.data) == [f"WO-{i:03d}" for i in range(1, 13)]
        assert set(TIME_VALIDATION).isdisjoint(_ids(inner.split.data))
        assert set(TIME_TEST).isdisjoint(_ids(inner.split.data))
        assert inner.classes == (
            "initial_validation_time_split_cal",
            "internal_calibration_split",
            "rsplit",
        )
        assert repr(inner) == "<Analysis/Calibration/Total>\n<8/4/12>"
        second = internal_calibration_split(outer, get_split_args(outer))
        assert inner.split.in_id.tolist() == second.split.in_id.tolist()
        assert inner.split.out_id.tolist() == second.split.out_id.tolist()

    def test_time_validation_set_matches_the_three_way_cut(self):
        outer = initial_validation_time_split(widget_orders(), prop=(0.6, 0.2), date_column="date")
        rset = validation_set(outer)
        inner = internal_calibration_split(rset[0], get_split_args(rset))
        assert _ids(analysis(inner)) == VAL_INNER_ANALYSIS
        assert _ids(calibration(inner)) == VAL_INNER_CALIBRATION
        assert set(TIME_VALIDATION).isdisjoint(_ids(inner.split.data))
        assert inner.classes[0] == "time_val_split_cal"

    def test_assessment_raises_and_calibration_is_the_holdout(self):
        outer = initial_validation_time_split(widget_orders(), prop=(0.6, 0.2))
        inner = internal_calibration_split(outer)
        with pytest.raises(ValueError, match="analysis and calibration"):
            assessment(inner)
        with pytest.raises(ValueError, match="analysis and calibration"):
            inner.assessment()
        assert _ids(inner.calibration()) == VAL_INNER_CALIBRATION


class TestWidgetOrdersRolling:
    def test_rolling_and_expanding_tails_exclude_the_assessment_set(self):
        data = widget_orders()
        rolling = time_series_cv(data, "date", initial=12, assess=4, cumulative=False)
        inner = internal_calibration_split(rolling[0], get_split_args(rolling))
        assert _ids(analysis(inner)) == TIME_INNER_ANALYSIS
        assert _ids(calibration(inner)) == TIME_INNER_CALIBRATION
        assert set(_ids(rolling[0].testing())).isdisjoint(_ids(inner.split.data))
        assert analysis(inner)["date"].max() < calibration(inner)["date"].min()

        expanding = time_series_cv(data, "date", initial=12, assess=4, cumulative=True)
        second = internal_calibration_split(expanding[1], get_split_args(expanding))
        assert _ids(analysis(second)) == [f"WO-{i:03d}" for i in range(1, 13)]
        assert _ids(calibration(second)) == [f"WO-{i:03d}" for i in range(13, 17)]
        assert set(_ids(expanding[1].testing())).isdisjoint(_ids(second.split.data))
        assert _ids(expanding[1].testing()) == TIME_TEST

    def test_initial_time_split_keeps_order_and_lag_gap(self):
        data = widget_orders()
        outer = initial_time_split(data, prop=0.75, date_column="date")
        inner = internal_calibration_split(outer, get_split_args(outer))
        assert _ids(analysis(inner)) == [f"WO-{i:03d}" for i in range(1, 12)]
        assert _ids(calibration(inner)) == [f"WO-{i:03d}" for i in range(12, 16)]
        assert set(_ids(outer.testing())).isdisjoint(_ids(inner.split.data))

        lagged = initial_time_split(data, prop=0.6, lag=2, date_column="date")
        held = internal_calibration_split(lagged, get_split_args(lagged))
        assert _ids(analysis(held)) == [f"WO-{i:03d}" for i in range(1, 8)]
        assert _ids(calibration(held)) == TIME_INNER_CALIBRATION
        gap = {"WO-008", "WO-009"}
        assert gap.isdisjoint(_ids(analysis(held)))
        assert gap.isdisjoint(_ids(calibration(held)))
        assert gap.issubset(_ids(held.split.data))
        assert set(_ids(lagged.testing())).isdisjoint(_ids(held.split.data))


class TestSeries1To10Sliding:
    def test_first_window_matches_rsample_indices(self):
        cv = sliding_window(series_1_to_10(), lookback=4, assess_start=3, assess_stop=5)
        outer = cv[0]
        inner = internal_calibration_split(outer, get_split_args(cv))
        assert outer.split.in_id.tolist() == [0, 1, 2, 3, 4]
        assert inner.split.data["x"].tolist() == [1, 2, 3, 4, 5]
        assert inner.split.in_id.tolist() == [0, 1, 2]
        assert inner.split.out_id.tolist() == [3, 4]
        assert set(outer.split.out_id.tolist()).isdisjoint(set(outer.split.in_id.tolist()))
        assert inner.classes == (
            "sliding_window_split_cal",
            "internal_calibration_split",
            "sliding_window_split",
            "rsplit",
        )
        again = internal_calibration_split(outer, get_split_args(cv))
        assert again.split.in_id.tolist() == [0, 1, 2]
        assert again.split.out_id.tolist() == [3, 4]

    def test_incomplete_windows_match_rsample(self):
        cv = sliding_window(
            series_1_to_10(),
            lookback=4,
            assess_start=3,
            assess_stop=5,
            complete=False,
        )
        with pytest.warns(UserWarning, match="Cannot create calibration split"):
            early = internal_calibration_split(cv[1], get_split_args(cv))
        assert early.split.out_id.tolist() == []
        assert len(analysis(early)) == len(cv[1].analysis())

        later = internal_calibration_split(cv[2], get_split_args(cv))
        assert later.split.in_id.tolist() == [0]
        assert later.split.out_id.tolist() == [1, 2]

    def test_single_analysis_row_warns(self):
        cv = sliding_window(series_1_to_10(), lookback=0)
        with pytest.warns(UserWarning, match="only one row"):
            inner = internal_calibration_split(cv[0], get_split_args(cv))
        assert len(calibration(inner)) == 0
        assert len(analysis(inner)) == 1

    def test_sliding_index_regular_and_irregular(self):
        regular = sliding_index(series_1_to_10(), "x", lookback=4, assess_start=3, assess_stop=5)
        inner = internal_calibration_split(regular[0], get_split_args(regular))
        assert inner.split.in_id.tolist() == [0, 1, 2]
        assert inner.split.out_id.tolist() == [3, 4]

        irregular = sliding_index(
            pd.DataFrame({"x": [1, 3, 4, 5, 6, 7, 8, 9, 10]}),
            "x",
            lookback=4,
            assess_start=3,
            assess_stop=5,
        )
        inner = internal_calibration_split(irregular[0], get_split_args(irregular))
        assert inner.split.in_id.tolist() == [0, 1]
        assert inner.split.out_id.tolist() == [2, 3]

        gapped = pd.DataFrame({"x": list(range(1, 8)) + list(range(9, 21))})
        wide = sliding_index(gapped, "x", lookback=9, assess_start=3, assess_stop=10)
        inner = internal_calibration_split(wide[0], get_split_args(wide))
        assert inner.split.in_id.tolist() == [0, 1, 2, 3, 4]
        assert inner.split.out_id.tolist() == [6, 7, 8]

    def test_sliding_period_month_matches_rsample(self):
        origin = pd.Timestamp("1970-01-01")
        offsets = [-18, -14, -2, 0, 1, *range(3, 11), 31]
        frame = pd.DataFrame({"index": origin + pd.to_timedelta(offsets, unit="D")})
        cv = sliding_period(frame, "index", period="month", lookback=1)
        inner = internal_calibration_split(cv[0], get_split_args(cv))
        assert inner.split.in_id.tolist() == [0, 1, 2]
        assert inner.split.out_id.tolist() == list(range(3, 13))

        short_offsets = [-32, -1, 0, 1, 31]
        short = pd.DataFrame({"index": origin + pd.to_timedelta(short_offsets, unit="D")})
        cv = sliding_period(short, "index", period="month", lookback=1)
        inner = internal_calibration_split(cv[0], get_split_args(cv))
        assert inner.split.in_id.tolist() == [0]
        assert inner.split.out_id.tolist() == [1]


class TestRandomCutsDoNotTouchAssessment:
    def test_vfold_sizes_and_disjoint_holdout(self):
        data = widget_orders()
        folds = vfold_cv(data, v=5, seed=11)
        outer = folds[0]
        inner = internal_calibration_split(outer, get_split_args(folds), seed=11)
        assert set(_ids(inner.split.data)) == set(_ids(outer.analysis()))
        assert set(_ids(outer.testing())).isdisjoint(_ids(inner.split.data))
        assert set(_ids(analysis(inner))).isdisjoint(_ids(calibration(inner)))
        assert len(analysis(inner)) == 12
        assert len(calibration(inner)) == 4
        assert len(analysis(inner)) + len(calibration(inner)) == len(outer.analysis())
        again = internal_calibration_split(outer, get_split_args(folds), seed=11)
        assert _ids(analysis(inner)) == _ids(analysis(again))
        assert _ids(calibration(inner)) == _ids(calibration(again))
        assert inner.classes[0] == "vfold_split_cal"

    def test_group_vfold_keeps_groups_intact(self):
        data = widget_orders()
        data["team"] = np.repeat(["A", "B", "C", "D"], 5)
        folds = group_vfold_cv(data, group_col="team", v=2, seed=1)
        outer = folds[0]
        inner = internal_calibration_split(outer, get_split_args(folds), seed=1)
        test_teams = set(outer.testing()["team"])
        assert test_teams.isdisjoint(set(inner.split.data["team"]))
        analysis_teams = set(analysis(inner)["team"])
        calibration_teams = set(calibration(inner)["team"])
        assert analysis_teams.isdisjoint(calibration_teams)
        assert analysis_teams | calibration_teams == set(outer.analysis()["team"])

    def test_random_validation_uses_only_training_rows(self):
        outer = initial_validation_split(widget_orders(), prop=(0.6, 0.2), seed=1353)
        inner = internal_calibration_split(outer, seed=7)
        assert _ids(inner.split.data) == _ids(outer.training())
        assert set(_ids(outer.validation())).isdisjoint(_ids(inner.split.data))
        assert set(_ids(outer.testing())).isdisjoint(_ids(inner.split.data))
        assert set(_ids(analysis(inner))).isdisjoint(_ids(calibration(inner)))
        assert inner.classes[0] == "initial_validation_split_cal"

    def test_bootstrap_oob_is_inside_the_unique_analysis_rows(self):
        data = widget_orders()
        in_id = np.array([0, 0, *range(1, 16)], dtype=int)
        out_id = np.arange(16, 20)
        outer = RSplit(
            Split(data=data, in_id=in_id, out_id=out_id, id="Boot01"),
            rsplit_class="boot_split",
            split_args={"kind": "boot_split", "times": 5},
        )
        inner = internal_calibration_split(outer, seed=11)
        assert set(_ids(data.iloc[16:])).isdisjoint(_ids(inner.split.data))
        assert set(_ids(calibration(inner))).isdisjoint(_ids(analysis(inner)))
        assert len(calibration(inner)) > 0
        assert inner.classes[0] == "boot_split_cal"

    def test_bootstrap_of_one_row_is_an_empty_calibration_set(self):
        data = pd.DataFrame({"x": [1]})
        outer = RSplit(
            Split(data=data, in_id=np.array([0]), out_id=np.array([], dtype=int), id="Boot01"),
            rsplit_class="boot_split",
            split_args={"kind": "boot_split"},
        )
        with pytest.warns(UserWarning, match="Cannot create calibration split"):
            inner = internal_calibration_split(outer, seed=1)
        assert len(calibration(inner)) == 0
        assert analysis(inner)["x"].tolist() == [1]


class TestRefusals:
    def test_manual_rset_and_unstamped_split_have_no_method(self):
        data = widget_orders()
        one = make_splits({"analysis": [0, 1, 2], "assessment": [3]}, data)
        rset = manual_rset([one], ids=["Fold01"])
        with pytest.raises(TypeError, match="No method"):
            internal_calibration_split(rset)
        with pytest.raises(TypeError, match="No method"):
            internal_calibration_split(one)
        with pytest.raises(TypeError, match="manual_rset"):
            get_split_args(rset)

    def test_collection_is_not_a_split(self):
        folds = vfold_cv(widget_orders(), v=5, seed=1)
        with pytest.raises(TypeError, match="No method"):
            internal_calibration_split(folds)


def test_walk_forward_calibration_is_a_later_tail():
    cv = walk_forward_cv(widget_orders(), "date", rebalance=5, min_train=8)
    inner = internal_calibration_split(cv[0], get_split_args(cv))
    assert analysis(inner)["date"].max() < calibration(inner)["date"].min()
    assert set(_ids(cv[0].testing())).isdisjoint(_ids(inner.split.data))
    assert inner.classes[0] == "walk_forward_split_cal"
