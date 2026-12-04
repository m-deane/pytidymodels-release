"""
Tests for py_backtest review fixes: 8 high/medium priority test gaps.

Covers:
1. Period parser monthly data rounding fix (BUG-1)
2. Exact forecast_horizon/lead_time values with different lag settings
3. forecast_horizon != test window span (critical missing test)
4. Calendar-month-based horizon bucketing
5. Horizon metrics math correctness
6. rank_results maximize parameter
7. compare_vintage_vs_final validation warnings
8. Lag propagation end-to-end integration
"""

import pytest
import pandas as pd
import numpy as np
import warnings
from datetime import timedelta

from py_rsample.period_parser import parse_period
from py_backtest import VintageCV, BacktestResults, create_vintage_data

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def monthly_date_df():
    """DataFrame with monthly dates for period parser tests."""
    dates = pd.date_range("2020-01-01", periods=48, freq="MS")
    return pd.DataFrame({"date": dates, "value": range(len(dates))})


@pytest.fixture
def quarterly_date_df():
    """DataFrame with quarterly dates for period parser tests."""
    dates = pd.date_range("2020-01-01", periods=20, freq="QS")
    return pd.DataFrame({"date": dates, "value": range(len(dates))})


@pytest.fixture
def daily_vintage_data():
    """Vintage data with daily frequency for VintageCV tests."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=365, freq="D")
    final_data = pd.DataFrame(
        {
            "date": dates,
            "value": np.random.randn(len(dates)).cumsum() + 100,
            "feature": np.random.randn(len(dates)),
        }
    )
    return create_vintage_data(
        final_data,
        date_col="date",
        n_revisions=3,
        revision_std=0.03,
        revision_lag="14 days",
    )


@pytest.fixture
def monthly_vintage_data():
    """Vintage data with monthly frequency for VintageCV tests."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=48, freq="MS")
    final_data = pd.DataFrame(
        {
            "date": dates,
            "value": np.random.randn(len(dates)).cumsum() + 100,
            "feature": np.random.randn(len(dates)),
        }
    )
    return create_vintage_data(
        final_data,
        date_col="date",
        n_revisions=3,
        revision_std=0.03,
        revision_lag="1 month",
    )


def _make_backtest_results(workflow_metrics_dict):
    """
    Build a BacktestResults from a convenient dict specification.

    Args:
        workflow_metrics_dict: Dict of form
            {wflow_id: [
                {
                    "vintage_date": Timestamp,
                    "metrics": DataFrame with 'metric' and 'value' cols,
                    "n_test_obs": int,
                    "predictions": DataFrame (optional),
                },
                ...  # one dict per fold
            ]}

    Returns:
        BacktestResults
    """
    results = {}
    for wflow_id, folds_spec in workflow_metrics_dict.items():
        folds = []
        for fold_spec in folds_spec:
            vintage_info = {
                "vintage_date": fold_spec["vintage_date"],
                "training_start": fold_spec.get(
                    "training_start",
                    fold_spec["vintage_date"] - pd.Timedelta(days=365),
                ),
                "training_end": fold_spec.get("training_end", fold_spec["vintage_date"]),
                "test_start": fold_spec.get(
                    "test_start",
                    fold_spec["vintage_date"] + pd.Timedelta(days=1),
                ),
                "test_end": fold_spec.get(
                    "test_end",
                    fold_spec["vintage_date"] + pd.Timedelta(days=90),
                ),
                "n_train_obs": fold_spec.get("n_train_obs", 100),
                "n_test_obs": fold_spec.get("n_test_obs", 30),
                "forecast_horizon": fold_spec.get("forecast_horizon", pd.Timedelta(days=1)),
                "lead_time": fold_spec.get("lead_time", pd.Timedelta(days=1)),
                "test_window_span": fold_spec.get("test_window_span", pd.Timedelta(days=90)),
            }
            fold = {
                "metrics": fold_spec["metrics"],
                "vintage_info": vintage_info,
            }
            if "predictions" in fold_spec:
                fold["predictions"] = fold_spec["predictions"]
            folds.append(fold)
        results[wflow_id] = {"folds": folds}
    return BacktestResults(results)


# ===========================================================================
# Test 1: TestPeriodParserMonthlyData
# ===========================================================================


class TestPeriodParserMonthlyData:
    """
    Test that string periods parse correctly with monthly data.

    Guards against BUG-1 where int() truncation caused '4 months' on monthly
    data to resolve to 3 rows instead of 4.  The fix changed int() to round().
    """

    def test_4_months_on_monthly_data(self, monthly_date_df):
        """'4 months' on monthly data should yield exactly 4 unique dates."""
        result = parse_period("4 months", monthly_date_df, "date")
        assert result == 4, f"Expected 4, got {result}"

    def test_2_years_on_monthly_data(self, monthly_date_df):
        """'2 years' on monthly data should yield 24 unique dates."""
        result = parse_period("2 years", monthly_date_df, "date")
        assert result == 24, f"Expected 24, got {result}"

    def test_3_months_on_monthly_data(self, monthly_date_df):
        """'3 months' on monthly data should yield exactly 3 unique dates."""
        result = parse_period("3 months", monthly_date_df, "date")
        assert result == 3, f"Expected 3, got {result}"

    def test_6_months_on_quarterly_data(self, quarterly_date_df):
        """'6 months' on quarterly data should yield 2 unique dates."""
        result = parse_period("6 months", quarterly_date_df, "date")
        assert result == 2, f"Expected 2, got {result}"

    @pytest.mark.parametrize(
        "period_str,expected",
        [
            ("1 month", 1),
            ("12 months", 12),
            ("1 year", 12),
        ],
    )
    def test_parametric_monthly(self, monthly_date_df, period_str, expected):
        """Parametric check: various periods on monthly data."""
        result = parse_period(period_str, monthly_date_df, "date")
        assert result == expected, f"parse_period('{period_str}') = {result}, expected {expected}"


# ===========================================================================
# Test 2: TestForecastHorizonExactValues
# ===========================================================================


class TestForecastHorizonExactValues:
    """
    Test exact forecast_horizon / lead_time values with different lag settings.

    Verifies that get_vintage_info() returns correct lead_time, that
    forecast_horizon == lead_time (backward compat), and that
    test_window_span differs from lead_time.
    """

    def test_lag0_daily_lead_time(self, daily_vintage_data):
        """With lag=0 and daily data, lead_time should be 1 day (one step)."""
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="60 days",
            assess="10 days",
            lag=0,
        )
        info = cv[0].get_vintage_info()
        assert info["lead_time"] == pd.Timedelta(
            "1 day"
        ), f"Expected 1 day, got {info['lead_time']}"

    def test_lag0_monthly_lead_time(self, monthly_vintage_data):
        """With lag=0 and monthly data, lead_time ~28-31 days (one month step)."""
        cv = VintageCV(
            data=monthly_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial=12,
            assess=4,
            lag=0,
        )
        info = cv[0].get_vintage_info()
        lt_days = info["lead_time"].days
        assert (
            28 <= lt_days <= 31
        ), f"Expected lead_time between 28-31 days for monthly data, got {lt_days}"

    def test_lag_3days_daily_lead_time(self, daily_vintage_data):
        """With lag='3 days' on daily data, lead_time should be ~3-4 days."""
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="60 days",
            assess="10 days",
            lag="3 days",
        )
        info = cv[0].get_vintage_info()
        lt_days = info["lead_time"].days
        # lag=3 days means 3 dates are skipped; test_start is 4th date after
        # training_end, so lead_time = test_start - training_end ~ 4 days
        assert 3 <= lt_days <= 5, f"Expected lead_time 3-5 days with lag='3 days', got {lt_days}"

    def test_forecast_horizon_equals_lead_time(self, daily_vintage_data):
        """forecast_horizon should equal lead_time (backward compat alias)."""
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="60 days",
            assess="10 days",
            lag="5 days",
        )
        info = cv[0].get_vintage_info()
        assert info["forecast_horizon"] == info["lead_time"]

    def test_test_window_span_differs_from_lead_time(self, daily_vintage_data):
        """test_window_span should differ from lead_time for assess > 1."""
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="60 days",
            assess="30 days",
            lag="5 days",
        )
        info = cv[0].get_vintage_info()
        assert info["test_window_span"] != info["lead_time"], (
            f"test_window_span ({info['test_window_span']}) should differ "
            f"from lead_time ({info['lead_time']})"
        )


# ===========================================================================
# Test 3: TestForecastHorizonNotAssess
# ===========================================================================


class TestForecastHorizonNotAssess:
    """
    Explicitly verify that forecast_horizon != test window span.

    This is THE critical test that was missing: forecast_horizon should reflect
    the lag/lead_time (gap between training_end and test_start), NOT the
    assess window span.
    """

    def test_monthly_assess_4_horizon_is_not_120_days(self, monthly_vintage_data):
        """
        VintageCV(assess=4) on monthly data: forecast_horizon should be
        ~30 days (one step ahead), NOT ~120 days (4 months).
        """
        cv = VintageCV(
            data=monthly_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial=12,
            assess=4,
            lag=0,
        )
        info = cv[0].get_vintage_info()

        # forecast_horizon = lead_time = test_start - training_end
        fh_days = info["forecast_horizon"].days
        tws_days = info["test_window_span"].days

        # forecast_horizon should be approximately one month (~28-31 days)
        assert fh_days <= 35, (
            f"forecast_horizon should be ~1 month (~30 days), got {fh_days} days. "
            f"This suggests it is incorrectly set to the assess window."
        )

        # test_window_span should be approximately 3 months (~89-92 days)
        assert (
            tws_days >= 80
        ), f"test_window_span should be ~3 months (~90 days), got {tws_days} days."

        # They should clearly be different
        assert fh_days != tws_days, (
            f"forecast_horizon ({fh_days}d) should differ from " f"test_window_span ({tws_days}d)"
        )

    def test_daily_assess_30_horizon_is_1_day(self, daily_vintage_data):
        """
        VintageCV(assess='30 days', lag=0) on daily data: forecast_horizon
        should be 1 day, not 30 days.
        """
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="60 days",
            assess="30 days",
            lag=0,
        )
        info = cv[0].get_vintage_info()
        assert info["forecast_horizon"].days == 1
        assert info["test_window_span"].days >= 29


# ===========================================================================
# Test 4: TestCalendarMonthHorizonBucketing
# ===========================================================================


class TestCalendarMonthHorizonBucketing:
    """
    Test calendar-month-based horizon labeling in collect_predictions_by_horizon.

    Guards against the old days/30.44 bucketing which mislabeled 31-day months
    (e.g., Jan 1 -> Feb 1 = 31 days was '2M ahead' instead of '1M ahead').
    """

    def _make_results_with_predictions(self, vintage_date, pred_dates):
        """Helper to build BacktestResults with known prediction dates."""
        preds = pd.DataFrame(
            {
                "date": pred_dates,
                "actual": [100.0] * len(pred_dates),
                ".pred": [99.0] * len(pred_dates),
                "residual": [1.0] * len(pred_dates),
            }
        )
        metrics = pd.DataFrame(
            {
                "metric": ["rmse"],
                "value": [1.0],
            }
        )
        return _make_backtest_results(
            {
                "wf_1": [
                    {
                        "vintage_date": vintage_date,
                        "metrics": metrics,
                        "predictions": preds,
                    }
                ]
            }
        )

    def test_jan1_to_feb1_is_1m(self):
        """Jan 1 -> Feb 1 = 31 days should be labeled '1M ahead', not '2M ahead'."""
        vdate = pd.Timestamp("2023-01-01")
        results = self._make_results_with_predictions(vdate, [pd.Timestamp("2023-02-01")])
        preds = results.collect_predictions_by_horizon()
        label = preds["relative_horizon"].iloc[0]
        assert label == "1M ahead", f"Expected '1M ahead', got '{label}'"

    def test_jan1_to_mar1_is_2m(self):
        """Jan 1 -> Mar 1 should be labeled '2M ahead'."""
        vdate = pd.Timestamp("2023-01-01")
        results = self._make_results_with_predictions(vdate, [pd.Timestamp("2023-03-01")])
        preds = results.collect_predictions_by_horizon()
        assert preds["relative_horizon"].iloc[0] == "2M ahead"

    def test_same_month_clamps_to_1m(self):
        """Jan 1 -> Jan 15 = 0 calendar months, should clamp to '1M ahead'."""
        vdate = pd.Timestamp("2023-01-01")
        results = self._make_results_with_predictions(vdate, [pd.Timestamp("2023-01-15")])
        preds = results.collect_predictions_by_horizon()
        assert preds["relative_horizon"].iloc[0] == "1M ahead"

    def test_year_boundary(self):
        """Dec 1 -> Jan 1 next year should be '1M ahead'."""
        vdate = pd.Timestamp("2023-12-01")
        results = self._make_results_with_predictions(vdate, [pd.Timestamp("2024-01-01")])
        preds = results.collect_predictions_by_horizon()
        assert preds["relative_horizon"].iloc[0] == "1M ahead"

    def test_multiple_horizons_sorted(self):
        """Check several horizons in one call."""
        vdate = pd.Timestamp("2023-01-01")
        pred_dates = [
            pd.Timestamp("2023-02-01"),
            pd.Timestamp("2023-03-01"),
            pd.Timestamp("2023-04-01"),
        ]
        results = self._make_results_with_predictions(vdate, pred_dates)
        preds = results.collect_predictions_by_horizon()
        labels = preds["relative_horizon"].tolist()
        assert labels == ["1M ahead", "2M ahead", "3M ahead"]


# ===========================================================================
# Test 5: TestComputeHorizonMetricsMathCorrectness
# ===========================================================================


class TestComputeHorizonMetricsMathCorrectness:
    """
    Verify that compute_horizon_metrics produces mathematically correct values.

    Uses hand-calculated RMSE/MAE on known data to ensure the pipeline
    does not silently drop or misalign rows.
    """

    def test_rmse_matches_hand_calculation(self):
        """
        Actuals [10, 20, 30], preds [12, 18, 33]:
        errors = [-2, 2, -3]
        RMSE = sqrt((4 + 4 + 9) / 3) = sqrt(17/3) ~ 2.3805
        MAE  = (2 + 2 + 3) / 3 = 2.3333
        """
        from py_yardstick import rmse, mae

        vdate = pd.Timestamp("2023-01-01")
        preds = pd.DataFrame(
            {
                "date": pd.date_range("2023-02-01", periods=3, freq="MS"),
                "actual": [10.0, 20.0, 30.0],
                ".pred": [12.0, 18.0, 33.0],
                "residual": [-2.0, 2.0, -3.0],
            }
        )
        metrics_df = pd.DataFrame(
            {
                "metric": ["rmse", "mae"],
                "value": [2.38, 2.33],
            }
        )
        bt = _make_backtest_results(
            {
                "wf_1": [
                    {
                        "vintage_date": vdate,
                        "metrics": metrics_df,
                        "predictions": preds,
                    }
                ]
            }
        )

        horizon_metrics = bt.compute_horizon_metrics(metrics_list=[rmse, mae])

        expected_rmse = np.sqrt(np.mean([4.0, 4.0, 9.0]))  # 2.38048...
        expected_mae = np.mean([2.0, 2.0, 3.0])  # 2.33333...

        # All predictions are "1M ahead" through "3M ahead"; each horizon
        # bucket has only one observation, which is too few (< 2) for the
        # groupby inside compute_horizon_metrics.  So we need enough per bucket.
        # Alternative: put all predictions in the same month-ahead bucket.

        # Since each prediction date is a different month-ahead, and
        # compute_horizon_metrics skips groups with < 2 obs, we need a
        # different setup: multiple predictions per horizon.
        vdate2 = pd.Timestamp("2023-01-01")
        vdate3 = pd.Timestamp("2023-04-01")
        preds1 = pd.DataFrame(
            {
                "date": pd.date_range("2023-02-01", periods=3, freq="MS"),
                "actual": [10.0, 20.0, 30.0],
                ".pred": [12.0, 18.0, 33.0],
                "residual": [-2.0, 2.0, -3.0],
            }
        )
        preds2 = pd.DataFrame(
            {
                "date": pd.date_range("2023-05-01", periods=3, freq="MS"),
                "actual": [10.0, 20.0, 30.0],
                ".pred": [12.0, 18.0, 33.0],
                "residual": [-2.0, 2.0, -3.0],
            }
        )
        bt2 = _make_backtest_results(
            {
                "wf_1": [
                    {
                        "vintage_date": vdate2,
                        "metrics": metrics_df,
                        "predictions": preds1,
                    },
                    {
                        "vintage_date": vdate3,
                        "metrics": metrics_df,
                        "predictions": preds2,
                    },
                ]
            }
        )

        horizon_metrics2 = bt2.compute_horizon_metrics(metrics_list=[rmse, mae])

        # Now "1M ahead" has 2 observations: actual [10, 10], pred [12, 12]
        # errors = [-2, -2], RMSE = 2.0, MAE = 2.0
        rmse_1m = horizon_metrics2[
            (horizon_metrics2["relative_horizon"] == "1M ahead")
            & (horizon_metrics2["metric"] == "rmse")
        ]["value"].values
        mae_1m = horizon_metrics2[
            (horizon_metrics2["relative_horizon"] == "1M ahead")
            & (horizon_metrics2["metric"] == "mae")
        ]["value"].values

        assert len(rmse_1m) > 0, "No RMSE found for '1M ahead'"
        assert rmse_1m[0] == pytest.approx(2.0, abs=0.01)
        assert mae_1m[0] == pytest.approx(2.0, abs=0.01)

    def test_horizon_metrics_structure(self):
        """Verify returned DataFrame has expected columns."""
        from py_yardstick import rmse

        vdate = pd.Timestamp("2023-01-01")
        vdate2 = pd.Timestamp("2023-03-01")
        preds1 = pd.DataFrame(
            {
                "date": [pd.Timestamp("2023-02-01"), pd.Timestamp("2023-03-01")],
                "actual": [10.0, 20.0],
                ".pred": [12.0, 18.0],
                "residual": [-2.0, 2.0],
            }
        )
        preds2 = pd.DataFrame(
            {
                "date": [pd.Timestamp("2023-04-01"), pd.Timestamp("2023-05-01")],
                "actual": [10.0, 20.0],
                ".pred": [12.0, 18.0],
                "residual": [-2.0, 2.0],
            }
        )
        metrics_df = pd.DataFrame({"metric": ["rmse"], "value": [2.0]})
        bt = _make_backtest_results(
            {
                "wf_1": [
                    {"vintage_date": vdate, "metrics": metrics_df, "predictions": preds1},
                    {"vintage_date": vdate2, "metrics": metrics_df, "predictions": preds2},
                ]
            }
        )
        hm = bt.compute_horizon_metrics(metrics_list=[rmse])
        assert "wflow_id" in hm.columns
        assert "relative_horizon" in hm.columns
        assert "metric" in hm.columns
        assert "value" in hm.columns


# ===========================================================================
# Test 6: TestRankResultsMaximize
# ===========================================================================


class TestRankResultsMaximize:
    """
    Test the new `maximize` parameter on rank_results().

    Guards against regressions where a higher-is-better metric like R-squared
    is incorrectly sorted ascending (treating it as an error metric).
    """

    @pytest.fixture
    def two_workflow_results(self):
        """Two workflows: A is better (lower RMSE, higher R-squared)."""
        folds_a = []
        folds_b = []
        for i, vd in enumerate(pd.date_range("2023-01-01", periods=4, freq="QS")):
            folds_a.append(
                {
                    "vintage_date": vd,
                    "metrics": pd.DataFrame(
                        {
                            "metric": ["rmse", "r_squared"],
                            "value": [3.0 + i * 0.1, 0.90 - i * 0.01],
                        }
                    ),
                }
            )
            folds_b.append(
                {
                    "vintage_date": vd,
                    "metrics": pd.DataFrame(
                        {
                            "metric": ["rmse", "r_squared"],
                            "value": [5.0 + i * 0.1, 0.70 - i * 0.01],
                        }
                    ),
                }
            )
        return _make_backtest_results({"wf_A": folds_a, "wf_B": folds_b})

    def test_rank_rmse_ascending(self, two_workflow_results):
        """Lower RMSE is better (default ascending); wf_A should rank first."""
        ranked = two_workflow_results.rank_results("rmse", n=2)
        assert ranked.iloc[0]["wflow_id"] == "wf_A"

    def test_rank_r_squared_maximize(self, two_workflow_results):
        """Higher R-squared is better; with maximize=True, wf_A first."""
        ranked = two_workflow_results.rank_results("r_squared", maximize=True, n=2)
        assert ranked.iloc[0]["wflow_id"] == "wf_A"

    def test_rank_r_squared_maximize_false(self, two_workflow_results):
        """maximize=False treats R-squared as lower-is-better; wf_B first."""
        ranked = two_workflow_results.rank_results("r_squared", maximize=False, n=2)
        assert ranked.iloc[0]["wflow_id"] == "wf_B"

    def test_rank_by_vintage_respects_maximize(self, two_workflow_results):
        """Per-vintage ranking should also respect maximize."""
        ranked = two_workflow_results.rank_results("r_squared", maximize=True, by_vintage=True, n=2)
        # For every vintage, wf_A should rank first
        for vd in ranked["vintage_date"].unique():
            v_ranked = ranked[ranked["vintage_date"] == vd]
            assert v_ranked.iloc[0]["wflow_id"] == "wf_A"

    def test_rank_summary_std_and_n_vintages_across_vintages(self, two_workflow_results):
        """Regression: by_vintage=False must summarise per-vintage values.

        Previously the metrics were averaged before grouping again, so
        std_rmse was always NaN and n_vintages always 1.
        """
        ranked = two_workflow_results.rank_results("rmse", n=2)
        assert list(ranked.columns) == ["rank", "wflow_id", "mean_rmse", "std_rmse", "n_vintages"]
        assert list(ranked["wflow_id"]) == ["wf_A", "wf_B"]
        row_a = ranked[ranked["wflow_id"] == "wf_A"].iloc[0]
        vals_a = [3.0, 3.1, 3.2, 3.3]
        assert row_a["n_vintages"] == 4
        assert row_a["mean_rmse"] == pytest.approx(np.mean(vals_a))
        assert row_a["std_rmse"] == pytest.approx(np.std(vals_a, ddof=1))
        assert not ranked["std_rmse"].isna().any()


# ===========================================================================
# Test 7: TestCompareVintageVsFinalValidation
# ===========================================================================


class TestCompareVintageVsFinalValidation:
    """
    Test the new validation warnings in compare_vintage_vs_final().

    Guards against silent mismatches between vintage and final results
    that could produce misleading revision-impact analyses.
    """

    def _make_simple_results(self, wflow_ids, n_folds=3):
        """Helper: create BacktestResults for given workflow IDs."""
        spec = {}
        for wf_id in wflow_ids:
            folds = []
            for i in range(n_folds):
                folds.append(
                    {
                        "vintage_date": pd.Timestamp("2023-01-01") + pd.DateOffset(months=i),
                        "metrics": pd.DataFrame(
                            {
                                "metric": ["rmse"],
                                "value": [5.0 + i],
                            }
                        ),
                    }
                )
            spec[wf_id] = folds
        return _make_backtest_results(spec)

    def test_warns_on_workflow_id_mismatch(self):
        """Mismatched workflow IDs between vintage and final should warn."""
        vintage_res = self._make_simple_results(["wf_A", "wf_B"])
        final_res = self._make_simple_results(["wf_A", "wf_C"])

        with pytest.warns(UserWarning, match="Workflow ID mismatch"):
            vintage_res.compare_vintage_vs_final("rmse", final_results=final_res)

    def test_warns_on_fold_count_mismatch(self):
        """Different fold counts for same workflow should warn."""
        vintage_res = self._make_simple_results(["wf_A"], n_folds=3)
        final_res = self._make_simple_results(["wf_A"], n_folds=5)

        with pytest.warns(UserWarning, match="Fold count mismatch"):
            vintage_res.compare_vintage_vs_final("rmse", final_results=final_res)

    def test_no_warn_on_matching_results(self):
        """Matching workflows and fold counts should not warn."""
        vintage_res = self._make_simple_results(["wf_A", "wf_B"], n_folds=3)
        final_res = self._make_simple_results(["wf_A", "wf_B"], n_folds=3)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = vintage_res.compare_vintage_vs_final("rmse", final_results=final_res)
        # Should return comparison DataFrame without raising
        assert "revision_impact" in result.columns

    def test_warns_when_no_final_results(self):
        """Calling without final_results should warn."""
        vintage_res = self._make_simple_results(["wf_A"])
        with pytest.warns(UserWarning, match="requires final_results"):
            vintage_res.compare_vintage_vs_final("rmse")


# ===========================================================================
# Test 8: TestLagPropagationEndToEnd
# ===========================================================================


class TestLagPropagationEndToEnd:
    """
    Integration test with lag > 0.

    Verifies that VintageCV correctly propagates a non-zero lag so that
    get_vintage_info().lead_time reflects the gap and test_start is
    sufficiently far from training_end.
    """

    def test_lag_2months_monthly_data(self, monthly_vintage_data):
        """
        With lag='2 months' on monthly data, lead_time should be ~60 days
        and test_start > training_end + 1 month.
        """
        cv = VintageCV(
            data=monthly_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial=12,
            assess=3,
            lag=2,  # 2 unique dates = 2 months on monthly data
        )
        for split in cv:
            info = split.get_vintage_info()
            lt_days = info["lead_time"].days
            # 2 monthly steps => ~59-62 days
            assert lt_days >= 55, f"lead_time should be >= 55 days for 2-month lag, got {lt_days}"
            # test_start must be more than 1 month after training_end
            gap = info["test_start"] - info["training_end"]
            assert (
                gap.days > 31
            ), f"test_start should be > 31 days after training_end, gap={gap.days}"

    def test_lag_propagation_daily(self, daily_vintage_data):
        """
        With lag=14 on daily data, lead_time should be 15 days
        (14 skipped + 1 step to reach test_start).
        """
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial=60,
            assess=10,
            lag=14,
        )
        info = cv[0].get_vintage_info()
        lt_days = info["lead_time"].days
        # lag=14 dates on daily data => test_start is 15 dates after training_end
        assert lt_days == 15, f"Expected lead_time=15 days with lag=14 on daily data, got {lt_days}"

    def test_lag0_gives_1step_lead(self, daily_vintage_data):
        """
        With lag=0 on daily data, test_start is the very next date after
        training_end, so lead_time = 1 day.
        """
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial=60,
            assess=10,
            lag=0,
        )
        info = cv[0].get_vintage_info()
        assert info["lead_time"].days == 1

    def test_all_folds_consistent_lag(self, daily_vintage_data):
        """All folds should have the same lead_time when lag is constant."""
        cv = VintageCV(
            data=daily_vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial=60,
            assess=10,
            lag=7,
        )
        lead_times = [s.get_vintage_info()["lead_time"] for s in cv]
        # All should be the same
        for lt in lead_times:
            assert lt == lead_times[0], f"Inconsistent lead_times across folds: {lead_times}"
