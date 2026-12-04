"""rsample sliding_window / sliding_index / sliding_period.

Index expectations are 0-based. They match tidymodels/rsample
``tests/testthat/test-slide.R`` after subtracting 1 from every R index, plus
the irregular-date example on the rsample reference page. The panel fixture is
the parity golden case: ``date`` / ``symbol`` / ``y``, monthly groups,
``lookback=12``.
"""

import math

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import (
    SlidingResamples,
    audit_resamples,
    sliding_index,
    sliding_period,
    sliding_window,
)
from py_tune import fit_resamples
from py_workflows.workflow import workflow
from py_yardstick import metric_set, rmse


def _ends(split):
    return (split.split.in_id.tolist(), split.split.out_id.tolist())


def _days(days, column="index"):
    offsets = pd.to_timedelta(list(days), unit="D")
    return pd.DataFrame({column: pd.Timestamp("1970-01-01") + offsets})


def _numeric(values, column="x"):
    return pd.DataFrame({column: list(values)})


class TestSlidingWindow:
    def test_defaults(self):
        cv = sliding_window(_numeric(range(1, 4)))
        assert [_ends(s) for s in cv] == [([0], [1]), ([1], [2])]
        assert cv[0].split.id == "Slice1"

    def test_lookback_uses_complete_windows(self):
        cv = sliding_window(_numeric(range(1, 5)), lookback=1)
        assert [_ends(s) for s in cv] == [([0, 1], [2]), ([1, 2], [3])]

    def test_step(self):
        cv = sliding_window(_numeric(range(1, 7)), lookback=1, step=2)
        assert [_ends(s) for s in cv] == [([0, 1], [2]), ([2, 3], [4])]

    def test_assess_stop(self):
        cv = sliding_window(_numeric(range(1, 5)), assess_stop=2)
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0], [1, 2]), ([1], [2, 3])]

    def test_gap_between_analysis_and_assessment(self):
        cv = sliding_window(_numeric(range(1, 8)), lookback=1, assess_start=3, assess_stop=4)
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0, 1], [4, 5]), ([1, 2], [5, 6])]

    def test_expanding_window(self):
        cv = sliding_window(_numeric(range(1, 5)), lookback=math.inf)
        assert len(cv) == 3
        assert [_ends(s) for s in cv] == [([0], [1]), ([0, 1], [2]), ([0, 1, 2], [3])]

    def test_skip(self):
        cv = sliding_window(_numeric(range(1, 9)), lookback=1, skip=3)
        assert len(cv) == 3
        assert _ends(cv[0]) == ([3, 4], [5])

    def test_skip_is_applied_before_step(self):
        cv = sliding_window(_numeric(range(1, 9)), lookback=1, skip=3, step=2)
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([3, 4], [5]), ([5, 6], [7])]

    def test_incomplete_windows_at_the_start(self):
        cv = sliding_window(_numeric(range(1, 6)), lookback=2, complete=False)
        assert len(cv) == 4
        assert [_ends(s) for s in cv] == [
            ([0], [1]),
            ([0, 1], [2]),
            ([0, 1, 2], [3]),
            ([1, 2, 3], [4]),
        ]

    def test_validation(self):
        with pytest.raises(ValueError, match="DataFrame"):
            sliding_window(1)
        frame = _numeric([1])
        with pytest.raises(ValueError, match="lookback"):
            sliding_window(frame, lookback=-1)
        with pytest.raises(ValueError, match="lookback"):
            sliding_window(frame, lookback="a")
        with pytest.raises(ValueError, match="lookback"):
            sliding_window(frame, lookback=[1, 2])
        with pytest.raises(ValueError, match="assess_start"):
            sliding_window(frame, assess_start=-1)
        with pytest.raises(ValueError, match="assess_stop"):
            sliding_window(frame, assess_stop=-1)
        with pytest.raises(ValueError, match="assess_start"):
            sliding_window(frame, assess_start=2, assess_stop=1)

    def test_too_short_series_is_an_empty_rset(self):
        cv = sliding_window(_numeric([1]))
        assert isinstance(cv, SlidingResamples)
        assert len(cv) == 0


class TestSlidingIndex:
    def test_defaults(self):
        cv = sliding_index(_numeric(range(1, 4)), "x")
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0], [1]), ([1], [2])]

    def test_irregular_lookback(self):
        cv = sliding_index(_numeric([1, 3, 4, 5]), "x", lookback=1)
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([1], [2]), ([1, 2], [3])]

    def test_irregular_assessment(self):
        cv = sliding_index(_numeric([1, 3, 4, 5, 7, 8]), "x", lookback=1, assess_stop=2)
        assert len(cv) == 3
        assert [_ends(s) for s in cv] == [([1], [2, 3]), ([1, 2], [3]), ([2, 3], [4])]

    def test_empty_assessment_set_inside_the_index_range(self):
        cv = sliding_index(_numeric([1, 3, 4, 5, 8, 9]), "x", lookback=1, assess_stop=2)
        assert len(cv) == 3
        assert _ends(cv[2]) == ([2, 3], [])

    def test_gap(self):
        cv = sliding_index(
            _numeric([1, 3, 4, 5, 7, 8]),
            "x",
            lookback=2,
            assess_start=2,
            assess_stop=3,
        )
        assert len(cv) == 3
        assert [_ends(s) for s in cv] == [
            ([0, 1], [3]),
            ([1, 2], [4]),
            ([1, 2, 3], [4, 5]),
        ]

    def test_step(self):
        cv = sliding_index(_numeric([1, 3, 4, 6, 7, 10]), "x", lookback=2, assess_stop=2, step=2)
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0, 1], [2]), ([2, 3], [4])]

    def test_skip(self):
        cv = sliding_index(_numeric([1, 3, 4, 6, 7, 10]), "x", lookback=1, skip=2)
        assert len(cv) == 2
        assert _ends(cv[0]) == ([3], [4])

    def test_skip_before_step(self):
        cv = sliding_index(
            _numeric([1, 3, 4, 6, 7, 9, 11, 13, 14]),
            "x",
            lookback=1,
            skip=3,
            step=2,
            assess_stop=2,
        )
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([3, 4], [5]), ([6], [7])]

    def test_incomplete_windows(self):
        cv = sliding_index(
            _numeric([1, 3, 4, 5, 7]), "x", lookback=2, complete=False, assess_stop=2
        )
        assert len(cv) == 4
        assert [_ends(s) for s in cv] == [
            ([0], [1]),
            ([0, 1], [2, 3]),
            ([1, 2], [3]),
            ([1, 2, 3], [4]),
        ]

    def test_missing_index_column(self):
        with pytest.raises(ValueError, match="index"):
            sliding_index(_numeric([1, 2]), "y")

    def test_duplicate_anchors_stay_together_and_repeat(self):
        frame = _numeric([1, 1, 2, 4])
        cv = sliding_index(frame, "x", lookback=0, assess_stop=1)
        # Both rows at index 1 are the same anchor, so rsample emits two
        # identical slices and neither slice splits that value.
        assert _ends(cv[0]) == _ends(cv[1])
        train_x = set(cv[0].training()["x"])
        test_x = set(cv[0].testing()["x"])
        assert train_x.isdisjoint(test_x)
        assert train_x == {1}
        assert test_x == {2}


class TestSlidingPeriod:
    def test_group_by_month(self):
        cv = sliding_period(_days([-1, 0, 1, 31]), "index", "month")
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0], [1, 2]), ([1, 2], [3])]

    def test_group_by_year(self):
        cv = sliding_period(_days([-1, 0, 1, 31]), "index", "year")
        assert len(cv) == 1
        assert _ends(cv[0]) == ([0], [1, 2, 3])

    def test_lookback_keeps_only_complete_periods(self):
        cv = sliding_period(_days([-32, -1, 0, 1, 31]), "index", "month", lookback=1)
        assert len(cv) == 2
        assert _ends(cv[0]) == ([0, 1], [2, 3])

    def test_assess_over_multiple_periods(self):
        cv = sliding_period(_days([-32, -1, 0, 1, 31]), "index", "month", assess_stop=2)
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0], [1, 2, 3]), ([1], [2, 3, 4])]

    def test_step(self):
        cv = sliding_period(
            _days([1, 3, 4, 6, 7, 10]), "index", "day", lookback=2, assess_stop=2, step=2
        )
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0, 1], [2]), ([2, 3], [4])]

    def test_skip(self):
        cv = sliding_period(_days([-32, -1, 0, 1, 31, 59]), "index", "month", lookback=1, skip=2)
        assert len(cv) == 1
        assert _ends(cv[0]) == ([2, 3, 4], [5])

    def test_expanding_skip(self):
        cv = sliding_period(
            _days([-32, -1, 0, 1, 31, 59]), "index", "month", lookback=math.inf, skip=2
        )
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0, 1, 2, 3], [4]), ([0, 1, 2, 3, 4], [5])]

    def test_skip_before_step(self):
        cv = sliding_period(
            _days([-32, -1, 0, 1, 31, 59, 90]),
            "index",
            "month",
            lookback=math.inf,
            skip=2,
            step=2,
        )
        assert len(cv) == 2
        assert [_ends(s) for s in cv] == [([0, 1, 2, 3], [4]), ([0, 1, 2, 3, 4, 5], [6])]

    def test_incomplete_windows_and_a_missing_month(self):
        cv = sliding_period(
            _days([-32, -1, 0, 1, 59, 90]), "index", "month", lookback=2, complete=False
        )
        assert len(cv) == 4
        assert [_ends(s) for s in cv] == [
            ([0], [1]),
            ([0, 1], [2, 3]),
            ([0, 1, 2, 3], []),
            ([2, 3, 4], [5]),
        ]

    def test_week_groups_start_on_the_1970_01_01_thursday(self):
        days = list(range(0, 9))
        cv = sliding_period(_days(days), "index", "week", lookback=0)
        assert len(cv) == 1
        train = cv[0].training()["index"]
        test = cv[0].testing()["index"]
        assert train.min() == pd.Timestamp("1970-01-01")
        assert train.max() == pd.Timestamp("1970-01-07")
        assert test.min() == pd.Timestamp("1970-01-08")
        assert test.max() == pd.Timestamp("1970-01-09")

    def test_every_and_origin_shift_day_groups(self):
        frame = _days(range(-4, 5))
        default = sliding_period(frame, "index", "day", every=2, lookback=0)
        shifted = sliding_period(
            frame, "index", "day", every=2, lookback=0, origin=pd.Timestamp("1970-01-02")
        )
        assert _ends(default[0]) == ([0, 1], [2, 3])
        assert _ends(shifted[0]) != _ends(default[0])

    def test_hour_period(self):
        stamps = pd.date_range("1970-01-01", periods=6, freq="h")
        cv = sliding_period(pd.DataFrame({"index": stamps}), "index", "hour", lookback=1)
        assert len(cv) == 4
        assert _ends(cv[0]) == ([0, 1], [2])

    def test_bad_period_and_unsorted_index(self):
        frame = _days([0, 1])
        with pytest.raises(ValueError, match="period"):
            sliding_period(frame, "index", "fortnight")
        backwards = frame.iloc[::-1].reset_index(drop=True)
        with pytest.raises(ValueError, match="increasing"):
            sliding_period(backwards, "index", "day")


class TestPublishedExample:
    def test_irregular_dates_from_the_rsample_reference(self):
        # vctrs::new_date(c(1, 3, 4, 7, 8, 9, 13, 15, 16, 17))
        frame = _days([1, 3, 4, 7, 8, 9, 13, 15, 16, 17])
        frame.insert(0, "x", range(1, 11))
        window = sliding_window(frame, lookback=2, assess_stop=2)
        assert len(window) == 6
        assert [s.analysis()["x"].tolist() for s in window][0] == [1, 2, 3]
        stepped = sliding_window(frame, lookback=2, assess_stop=2, step=3)
        assert [s.analysis()["x"].tolist() for s in stepped] == [[1, 2, 3], [4, 5, 6]]

        indexed = sliding_index(frame, "index", lookback=2, assess_stop=2)
        assert len(indexed) == 7
        assert [_ends(s) for s in indexed] == [
            ([0, 1], [2]),
            ([1, 2], []),
            ([3], [4, 5]),
            ([3, 4], [5]),
            ([3, 4, 5], []),
            ([6], [7]),
            ([6, 7], [8, 9]),
        ]


def _golden_panel():
    """Daily panel, two symbols, 2018-01-01 through 2019-06-30 (18 months)."""
    dates = pd.date_range("2018-01-01", "2019-06-30", freq="D")
    rows = []
    for symbol in ("AAA", "BBB"):
        for i, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "y": float(i + 1),
                    "x": float(i) * 0.25 + (0.1 if symbol == "BBB" else 0.0),
                }
            )
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def _row_gap(split):
    inn = np.asarray(split.split.in_id)
    out = np.asarray(split.split.out_id)
    return int(out.min()) - int(inn.max()) - 1


class TestGoldenPanel:
    def test_monthly_lookback_keeps_dates_together_and_audits_clean(self):
        panel = _golden_panel()
        cv = sliding_period(panel, "date", "month", lookback=12)
        assert isinstance(cv, SlidingResamples)
        assert len(cv) == 5
        assert cv[0].split.id == "Slice1"

        for fold in cv:
            train = fold.training()
            test = fold.testing()
            train_dates = set(train["date"])
            test_dates = set(test["date"])
            assert train_dates.isdisjoint(test_dates)
            assert train["date"].max() < test["date"].min()
            assert set(train["symbol"]) == {"AAA", "BBB"}
            assert set(test["symbol"]) == {"AAA", "BBB"}
            for date in train_dates | test_dates:
                in_panel = int((panel["date"] == date).sum())
                in_fold = int((train["date"] == date).sum() + (test["date"] == date).sum())
                assert in_fold == in_panel
            train_months = train["date"].dt.to_period("M").nunique()
            test_months = test["date"].dt.to_period("M").nunique()
            assert train_months == 13
            assert test_months == 1
            assert _row_gap(fold) == 0

        audit = audit_resamples(cv, date_column="date", target_horizon=0)
        assert audit.scheme == "forward"
        assert audit.ok
        assert audit.findings == []

        # assess_start=2 holds out the month between analysis and assessment.
        # The stated horizon is that month's row count; the audit is clean
        # there and warns one row beyond it.
        gapped = sliding_period(panel, "date", "month", lookback=12, assess_start=2, assess_stop=2)
        assert len(gapped) == 4
        horizon = min(_row_gap(fold) for fold in gapped)
        assert horizon > 0
        for fold in gapped:
            train = fold.training()
            test = fold.testing()
            assert train["date"].max() < test["date"].min()
            assert set(train["date"]).isdisjoint(set(test["date"]))
            gap_start = train["date"].max() + np.timedelta64(1, "D")
            gap_end = test["date"].min() - np.timedelta64(1, "D")
            held = panel[(panel["date"] >= gap_start) & (panel["date"] <= gap_end)]
            assert len(held) == _row_gap(fold)
            assert set(held["symbol"]) == {"AAA", "BBB"}

        clean = audit_resamples(gapped, date_column="date", target_horizon=horizon)
        assert clean.ok
        assert "insufficient_gap" not in {f.code for f in clean.findings}
        warned = audit_resamples(gapped, date_column="date", target_horizon=horizon + 1)
        assert "insufficient_gap" in {f.code for f in warned.findings}

    def test_sliding_window_can_cut_through_a_panel_date(self):
        panel = _golden_panel()
        cv = sliding_window(panel, lookback=0, assess_stop=1)
        shared = set(cv[0].training()["date"]) & set(cv[0].testing()["date"])
        assert shared

    def test_fit_resamples_consumes_the_slices(self):
        panel = _golden_panel()
        cv = sliding_period(panel, "date", "month", lookback=12, step=2)
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        results = fit_resamples(wf, cv, metrics=metric_set(rmse))
        metrics = results.collect_metrics()
        assert not metrics.empty
        assert "rmse" in set(metrics["metric"])
        assert metrics.loc[metrics["metric"] == "rmse", "value"].notna().all()
