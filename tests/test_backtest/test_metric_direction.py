"""Metric direction is inferred (or overridden) in BacktestResults and BacktestResultsGrouped."""

import numpy as np
import pandas as pd
import pytest

from py_backtest.backtest_results import BacktestResults
from py_backtest.backtest_results_grouped import BacktestResultsGrouped

VINTAGES = pd.date_range("2023-01-01", periods=6, freq="MS")


def _fold(metric, value, vintage):
    return {
        "metrics": pd.DataFrame({"metric": [metric], "value": [value]}),
        "vintage_info": {
            "vintage_date": vintage,
            "n_test_obs": 10,
            "forecast_horizon": pd.Timedelta(days=30),
        },
    }


def _grouped(metric, values):
    res = {
        wf: {
            "groups": {g: {"folds": [_fold(metric, v, d) for d in VINTAGES]} for g, v in bg.items()}
        }
        for wf, bg in values.items()
    }
    return BacktestResultsGrouped(res, group_col="group", groups=["A", "B"])


def _ungrouped(metric, series):
    return BacktestResults(
        {
            wf: {"folds": [_fold(metric, v, d) for v, d in zip(vals, VINTAGES)]}
            for wf, vals in series.items()
        }
    )


R2 = {"good": {"A": 0.9, "B": 0.8}, "bad": {"A": -1.0, "B": -0.5}}
# rmse: low is good. Group A is easier (lower error) than B.
RMSE = {"good": {"A": 1.0, "B": 2.0}, "bad": {"A": 5.0, "B": 8.0}}


@pytest.fixture
def g_r2():
    return _grouped("r_squared", R2)


@pytest.fixture
def g_rmse():
    return _grouped("rmse", RMSE)


class TestGroupedMaximize:
    def test_rank_by_group_and_overall(self, g_r2):
        by_group = g_r2.rank_results("r_squared", by_group=True)
        assert (by_group[by_group["rank"] == 1]["wflow_id"] == "good").all()
        assert g_r2.rank_results("r_squared").iloc[0]["wflow_id"] == "good"

    def test_compare_groups(self, g_r2):
        cmp = g_r2.compare_groups("r_squared")
        assert (cmp["best_workflow"] == "good").all()
        assert (cmp["worst_workflow"] == "bad").all()
        # group means across workflows: A = -0.05, B = 0.15, so B has the highest mean
        assert cmp.iloc[0]["group"] == "B"
        assert list(cmp["rank"]) == [1, 2]

    def test_problem_groups(self, g_r2):
        prob = g_r2.identify_problem_groups("r_squared", threshold_percentile=75).set_index("group")
        # the lowest-mean group (A) is the problem group; the best (B) is not
        assert prob.loc["A", "is_problem"] and not prob.loc["B", "is_problem"]
        assert prob.loc["B", "gap_from_best"] == 0
        assert prob.loc["A", "gap_from_best"] == pytest.approx(0.2)
        assert (prob["gap_from_best_pct"] >= 0).all()

    def test_stability(self, g_r2):
        stab = g_r2.analyze_group_stability("r_squared").set_index("wflow_id")
        assert stab.loc["good", "mean_rank"] == 1.0
        assert stab.loc["bad", "mean_rank"] == 2.0

    def test_output_columns_unchanged(self, g_r2):
        cmp = g_r2.compare_groups("r_squared")
        assert {"group", "mean_r_squared", "best_workflow", "worst_workflow", "rank"} <= set(
            cmp.columns
        )
        prob = g_r2.identify_problem_groups("r_squared")
        assert {"percentile", "is_problem", "gap_from_best", "gap_from_best_pct"} <= set(
            prob.columns
        )


class TestGroupedMinimizeUnchanged:
    def test_rmse(self, g_rmse):
        assert g_rmse.rank_results("rmse").iloc[0]["wflow_id"] == "good"
        by_group = g_rmse.rank_results("rmse", by_group=True)
        assert (by_group[by_group["rank"] == 1]["wflow_id"] == "good").all()
        cmp = g_rmse.compare_groups("rmse")
        assert (cmp["best_workflow"] == "good").all()
        assert cmp.iloc[0]["group"] == "A"
        prob = g_rmse.identify_problem_groups("rmse", 75).set_index("group")
        assert prob.loc["B", "is_problem"] and not prob.loc["A", "is_problem"]
        assert prob.loc["A", "gap_from_best"] == 0 and prob.loc["B", "gap_from_best"] == 2.0
        stab = g_rmse.analyze_group_stability("rmse").set_index("wflow_id")
        assert stab.loc["good", "mean_rank"] == 1.0


class TestGroupedExplicitOverride:
    def test_rank_results(self, g_r2):
        assert g_r2.rank_results("r_squared", maximize=False).iloc[0]["wflow_id"] == "bad"
        by_group = g_r2.rank_results("r_squared", by_group=True, maximize=False)
        assert (by_group[by_group["rank"] == 1]["wflow_id"] == "bad").all()

    def test_compare_groups(self, g_r2):
        cmp = g_r2.compare_groups("r_squared", maximize=False)
        assert (cmp["best_workflow"] == "bad").all()
        assert cmp.iloc[0]["group"] == "A"  # lowest mean r_squared ranks first

    def test_identify_problem_groups(self, g_r2):
        prob = g_r2.identify_problem_groups("r_squared", 75, maximize=False).set_index("group")
        assert prob.loc["B", "is_problem"] and not prob.loc["A", "is_problem"]

    def test_stability(self, g_r2):
        stab = g_r2.analyze_group_stability("r_squared", maximize=False).set_index("wflow_id")
        assert stab.loc["bad", "mean_rank"] == 1.0

    def test_maximize_true_on_rmse(self, g_rmse):
        assert g_rmse.rank_results("rmse", maximize=True).iloc[0]["wflow_id"] == "bad"


class TestUngrouped:
    def test_infers_maximize(self):
        r = _ungrouped("r_squared", {"good": [0.9] * 6, "bad": [-1.0] * 6})
        assert r.extract_best_workflow("r_squared")[0] == "good"
        assert r.rank_results("r_squared").iloc[0]["wflow_id"] == "good"
        assert r.rank_results("r_squared", by_vintage=True, n=1)["wflow_id"].eq("good").all()
        assert r.extract_best_workflow("r_squared", by_vintage=True)["wflow_id"].eq("good").all()

    def test_explicit_wins(self):
        r = _ungrouped("r_squared", {"good": [0.9] * 6, "bad": [-1.0] * 6})
        assert r.rank_results("r_squared", maximize=False).iloc[0]["wflow_id"] == "bad"
        assert r.extract_best_workflow("r_squared", maximize=False)[0] == "bad"

    def test_rmse_unchanged(self):
        r = _ungrouped("rmse", {"good": [1.0] * 6, "bad": [5.0] * 6})
        assert r.rank_results("rmse").iloc[0]["wflow_id"] == "good"
        assert r.extract_best_workflow("rmse")[0] == "good"
        assert r.rank_results("rmse", maximize=True).iloc[0]["wflow_id"] == "bad"


class TestDegradation:
    def test_falling_r_squared_is_degradation(self):
        r = _ungrouped("r_squared", {"wf": [0.9, 0.9, 0.9, 0.3, 0.3, 0.3]})
        mon = r.detect_performance_degradation("r_squared", threshold_pct=10, window=3)
        assert mon["has_degradation"] and mon["affected_workflows"] == ["wf"]
        assert mon["degradation_pct"] == pytest.approx(66.67, abs=0.01)
        assert mon["trend"] == "degrading"

    def test_rising_r_squared_is_not_degradation(self):
        r = _ungrouped("r_squared", {"wf": [0.3, 0.3, 0.3, 0.9, 0.9, 0.9]})
        mon = r.detect_performance_degradation("r_squared", threshold_pct=10, window=3)
        assert not mon["has_degradation"]
        assert mon["degradation_pct"] < 0
        assert mon["trend"] == "improving"

    def test_negative_baseline_fall(self):
        r = _ungrouped("r_squared", {"wf": [-0.5, -0.5, -0.5, -1.5, -1.5, -1.5]})
        mon = r.detect_performance_degradation("r_squared", threshold_pct=10, window=3)
        assert mon["has_degradation"] and mon["degradation_pct"] == pytest.approx(200.0)

    def test_zero_baseline_fall_is_infinite(self):
        r = _ungrouped("r_squared", {"wf": [0.0, 0.0, 0.0, -0.2, -0.2, -0.2]})
        mon = r.detect_performance_degradation("r_squared", threshold_pct=10, window=3)
        assert mon["has_degradation"]
        assert np.isinf(mon["details"][0]["degradation_pct"]) or mon["details"][0]["is_degraded"]

    def test_rmse_rise_unchanged(self):
        r = _ungrouped("rmse", {"wf": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]})
        mon = r.detect_performance_degradation("rmse", threshold_pct=10, window=3)
        assert mon["has_degradation"] and mon["degradation_pct"] == pytest.approx(100.0)
        assert mon["trend"] == "degrading"

    def test_explicit_override(self):
        r = _ungrouped("r_squared", {"wf": [0.9, 0.9, 0.9, 0.3, 0.3, 0.3]})
        mon = r.detect_performance_degradation(
            "r_squared", threshold_pct=10, window=3, maximize=False
        )
        assert not mon["has_degradation"]
