"""
Tests for enhanced backtesting functionality.

Tests new methods on BacktestResults, BacktestResultsGrouped class,
and new visualization functions.
"""

import pytest
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta

from py_backtest import (
    BacktestResults,
    BacktestResultsGrouped,
    plot_residual_diagnostics,
    plot_forecast_vs_actual,
    plot_model_comparison_matrix,
    plot_confidence_intervals,
)

# ============================================================================
# Test fixtures
# ============================================================================


@pytest.fixture
def backtest_results():
    """Create mock backtest results for testing."""
    vintage_dates = [
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2023-02-01"),
        pd.Timestamp("2023-03-01"),
    ]

    results = {}

    for wf_id in ["wf1", "wf2"]:
        folds = []
        np.random.seed(42 if wf_id == "wf1" else 43)

        for i, vintage_date in enumerate(vintage_dates):
            # Generate predictions with residuals
            n_obs = 30
            actual = np.random.randn(n_obs) * 10 + 50
            pred = actual + np.random.randn(n_obs) * (2 if wf_id == "wf1" else 3)
            residuals = actual - pred

            predictions = pd.DataFrame(
                {
                    "date": pd.date_range(vintage_date, periods=n_obs, freq="D"),
                    ".pred": pred,
                    "actual": actual,
                    ".resid": residuals,
                }
            )

            # Create metrics
            rmse = np.sqrt(np.mean(residuals**2))
            mae = np.mean(np.abs(residuals))
            metrics = pd.DataFrame(
                {"metric": ["rmse", "mae"], "value": [rmse + i * 0.1, mae + i * 0.08]}
            )

            vintage_info = {
                "vintage_date": vintage_date,
                "training_start": vintage_date - timedelta(days=60),
                "training_end": vintage_date,
                "test_start": vintage_date + timedelta(days=1),
                "test_end": vintage_date + timedelta(days=n_obs),
                "n_train_obs": 60,
                "n_test_obs": n_obs,
                "forecast_horizon": timedelta(days=1),
            }

            folds.append(
                {
                    "fold_idx": i,
                    "vintage_info": vintage_info,
                    "predictions": predictions,
                    "metrics": metrics,
                }
            )

        results[wf_id] = {"wflow_id": wf_id, "folds": folds}

    return BacktestResults(results)


@pytest.fixture
def backtest_results_with_conformal():
    """Create mock backtest results with conformal intervals."""
    vintage_dates = [
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2023-02-01"),
    ]

    results = {}

    for wf_id in ["wf1"]:
        folds = []
        np.random.seed(42)

        for i, vintage_date in enumerate(vintage_dates):
            n_obs = 30
            actual = np.random.randn(n_obs) * 10 + 50
            pred = actual + np.random.randn(n_obs) * 2
            residuals = actual - pred

            # Add conformal interval columns
            predictions = pd.DataFrame(
                {
                    "date": pd.date_range(vintage_date, periods=n_obs, freq="D"),
                    ".pred": pred,
                    "actual": actual,
                    ".resid": residuals,
                    ".pred_lower": pred - 4,  # 95% CI
                    ".pred_upper": pred + 4,
                }
            )

            # Calculate coverage
            in_interval = (actual >= predictions[".pred_lower"]) & (
                actual <= predictions[".pred_upper"]
            )
            coverage = in_interval.mean()

            metrics = pd.DataFrame(
                {
                    "metric": ["rmse", "mae", "coverage"],
                    "value": [np.sqrt(np.mean(residuals**2)), np.mean(np.abs(residuals)), coverage],
                }
            )

            vintage_info = {
                "vintage_date": vintage_date,
                "training_start": vintage_date - timedelta(days=60),
                "training_end": vintage_date,
                "test_start": vintage_date + timedelta(days=1),
                "test_end": vintage_date + timedelta(days=n_obs),
                "n_train_obs": 60,
                "n_test_obs": n_obs,
                "forecast_horizon": timedelta(days=1),
            }

            folds.append(
                {
                    "fold_idx": i,
                    "vintage_info": vintage_info,
                    "predictions": predictions,
                    "metrics": metrics,
                }
            )

        results[wf_id] = {"wflow_id": wf_id, "folds": folds}

    return BacktestResults(results)


@pytest.fixture
def grouped_backtest_results():
    """Create mock grouped backtest results."""
    groups = ["North", "South", "East"]
    vintage_dates = [
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2023-02-01"),
    ]

    results = {}

    for wf_id in ["wf1", "wf2"]:
        wf_results = {"groups": {}}

        for group in groups:
            folds = []
            np.random.seed(hash(f"{wf_id}_{group}") % 2**32)

            # Different base error per group
            base_error = {"North": 5.0, "South": 7.0, "East": 6.0}[group]
            model_bonus = 0 if wf_id == "wf1" else 1.0

            for i, vintage_date in enumerate(vintage_dates):
                n_obs = 20
                actual = np.random.randn(n_obs) * 10 + 50
                pred = actual + np.random.randn(n_obs) * (base_error + model_bonus)
                residuals = actual - pred

                predictions = pd.DataFrame(
                    {
                        "date": pd.date_range(vintage_date, periods=n_obs, freq="D"),
                        ".pred": pred,
                        "actual": actual,
                        ".resid": residuals,
                    }
                )

                rmse = np.sqrt(np.mean(residuals**2))
                mae = np.mean(np.abs(residuals))
                metrics = pd.DataFrame({"metric": ["rmse", "mae"], "value": [rmse, mae]})

                vintage_info = {
                    "vintage_date": vintage_date,
                    "training_start": vintage_date - timedelta(days=30),
                    "training_end": vintage_date,
                    "test_start": vintage_date + timedelta(days=1),
                    "test_end": vintage_date + timedelta(days=n_obs),
                    "n_train_obs": 30,
                    "n_test_obs": n_obs,
                    "forecast_horizon": timedelta(days=1),
                }

                folds.append(
                    {
                        "fold_idx": i,
                        "vintage_info": vintage_info,
                        "predictions": predictions,
                        "metrics": metrics,
                    }
                )

            wf_results["groups"][group] = {"folds": folds, "metrics": pd.DataFrame()}

        results[wf_id] = wf_results

    return BacktestResultsGrouped(results, group_col="region", groups=groups)


# ============================================================================
# Tests for BacktestResults enhanced methods
# ============================================================================


class TestCompareVintageVsFinal:
    """Tests for compare_vintage_vs_final with final_results parameter."""

    def test_compare_with_final_results(self, backtest_results):
        """Test comparison when final_results provided."""
        # Create mock final BacktestResults with slightly better metrics
        vintage_dates = [
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-02-01"),
            pd.Timestamp("2023-03-01"),
        ]

        final_results_dict = {}
        for wf_id in ["wf1", "wf2"]:
            folds = []
            np.random.seed(44 if wf_id == "wf1" else 45)

            for i, vintage_date in enumerate(vintage_dates):
                n_obs = 30
                actual = np.random.randn(n_obs) * 10 + 50
                # Final data has slightly better predictions
                pred = actual + np.random.randn(n_obs) * (1.5 if wf_id == "wf1" else 2.5)
                residuals = actual - pred

                rmse = np.sqrt(np.mean(residuals**2))
                mae = np.mean(np.abs(residuals))
                metrics = pd.DataFrame({"metric": ["rmse", "mae"], "value": [rmse, mae]})

                vintage_info = {
                    "vintage_date": vintage_date,
                    "training_start": vintage_date - timedelta(days=60),
                    "training_end": vintage_date,
                    "test_start": vintage_date + timedelta(days=1),
                    "test_end": vintage_date + timedelta(days=n_obs),
                    "n_train_obs": 60,
                    "n_test_obs": n_obs,
                    "forecast_horizon": timedelta(days=1),
                }

                folds.append({"fold_idx": i, "vintage_info": vintage_info, "metrics": metrics})

            final_results_dict[wf_id] = {"wflow_id": wf_id, "folds": folds}

        final_results = BacktestResults(final_results_dict)
        comparison = backtest_results.compare_vintage_vs_final("rmse", final_results)

        assert "vintage_rmse" in comparison.columns
        assert "final_rmse" in comparison.columns
        assert "revision_impact" in comparison.columns
        assert "revision_impact_pct" in comparison.columns
        assert len(comparison) == 2

    def test_compare_without_final_results(self, backtest_results):
        """Test comparison without final_results (placeholder)."""
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            comparison = backtest_results.compare_vintage_vs_final("rmse")

            # Should have warning
            assert len(w) >= 1
            assert "final" in str(w[0].message).lower()

        # Should have NaN values
        assert comparison["final_rmse"].isna().all()


class TestAnalyzeRevisionMagnitude:
    """Tests for analyze_revision_magnitude method."""

    def test_analyze_revision_magnitude(self, backtest_results):
        """Test revision magnitude analysis."""
        # Create mock vintage data with revisions
        np.random.seed(42)
        vintage_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2023-01-01", "2023-01-15", "2023-02-01"] * 10),
                "date": pd.to_datetime(["2023-01-01"] * 30),
                "value": np.random.randn(30) * 10 + 100,
            }
        )

        result = backtest_results.analyze_revision_magnitude(
            vintage_data, as_of_col="as_of_date", date_col="date", value_cols=["value"]
        )

        assert isinstance(result, pd.DataFrame)
        assert "column" in result.columns
        assert "revision" in result.columns
        assert "revision_std" in result.columns
        assert "n_revisions" in result.columns


class TestDetectRevisionOutliers:
    """Tests for detect_revision_outliers method."""

    def test_detect_outliers_zscore(self, backtest_results):
        """Test outlier detection with z-score method."""
        np.random.seed(42)
        n = 100
        # Create data with some outliers
        vintage_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2023-01-01"] * n + ["2023-02-01"] * n),
                "date": pd.to_datetime(["2023-01-01"] * n + ["2023-01-01"] * n),
                "value": np.concatenate(
                    [
                        np.random.randn(n) * 10 + 100,
                        np.random.randn(n) * 10
                        + 100
                        + np.random.choice([0, 50], n, p=[0.95, 0.05]),
                    ]
                ),
            }
        )

        result = backtest_results.detect_revision_outliers(
            vintage_data, threshold=2.0, method="zscore"
        )

        assert isinstance(result, pd.DataFrame)
        assert "is_outlier" in result.columns
        assert "revision" in result.columns

    def test_detect_outliers_iqr(self, backtest_results):
        """Test outlier detection with IQR method."""
        np.random.seed(42)
        n = 100
        vintage_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2023-01-01"] * n + ["2023-02-01"] * n),
                "date": pd.to_datetime(["2023-01-01"] * n + ["2023-01-01"] * n),
                "value": np.concatenate(
                    [np.random.randn(n) * 10 + 100, np.random.randn(n) * 10 + 100]
                ),
            }
        )

        result = backtest_results.detect_revision_outliers(
            vintage_data, threshold=1.5, method="iqr"
        )

        assert isinstance(result, pd.DataFrame)
        assert "is_outlier" in result.columns


class TestModelSignificance:
    """Tests for test_model_significance (Diebold-Mariano test)."""

    def test_dm_test_basic(self, backtest_results):
        """Test basic Diebold-Mariano test."""
        result = backtest_results.test_model_significance(
            model_a="wf1", model_b="wf2", metric="rmse", alpha=0.05
        )

        assert isinstance(result, dict)
        assert "dm_statistic" in result
        assert "p_value" in result
        assert "is_significant" in result
        assert "interpretation" in result
        assert "winner" in result

    def test_dm_test_two_sided(self, backtest_results):
        """Test two-sided DM test."""
        result = backtest_results.test_model_significance(
            model_a="wf1", model_b="wf2", metric="rmse", alternative="two-sided"
        )

        assert "p_value" in result
        assert result["is_significant"] in (True, False)

    def test_dm_test_less(self, backtest_results):
        """Test one-sided DM test (less)."""
        result = backtest_results.test_model_significance(
            model_a="wf1", model_b="wf2", metric="rmse", alternative="less"
        )

        assert "p_value" in result

    def test_dm_test_invalid_model(self, backtest_results):
        """Test error on invalid model."""
        with pytest.raises(ValueError, match="not found"):
            backtest_results.test_model_significance(
                model_a="invalid_model", model_b="wf2", metric="rmse"
            )


class TestComputeConfidenceIntervals:
    """Tests for compute_confidence_intervals method."""

    def test_ci_t_distribution(self, backtest_results):
        """Test t-distribution confidence intervals."""
        result = backtest_results.compute_confidence_intervals(
            metric="rmse", confidence=0.95, method="t"
        )

        assert isinstance(result, pd.DataFrame)
        assert "wflow_id" in result.columns
        assert "mean" in result.columns
        assert "ci_lower" in result.columns
        assert "ci_upper" in result.columns
        assert len(result) == 2  # Two workflows

    def test_ci_normal(self, backtest_results):
        """Test normal distribution confidence intervals."""
        result = backtest_results.compute_confidence_intervals(
            metric="rmse", confidence=0.90, method="normal"
        )

        assert isinstance(result, pd.DataFrame)
        assert "ci_lower" in result.columns
        assert "ci_upper" in result.columns

    def test_ci_invalid_metric(self, backtest_results):
        """Test error on invalid metric."""
        with pytest.raises(ValueError, match="not found"):
            backtest_results.compute_confidence_intervals(metric="invalid", confidence=0.95)


class TestDetectPerformanceDegradation:
    """Tests for detect_performance_degradation method."""

    def test_detect_degradation(self, backtest_results):
        """Test degradation detection."""
        result = backtest_results.detect_performance_degradation(
            metric="rmse", threshold_pct=5.0, window=2
        )

        assert isinstance(result, dict)
        assert "has_degradation" in result
        assert "degradation_pct" in result
        assert "affected_workflows" in result
        assert "trend" in result
        assert "details" in result

    def test_detect_degradation_with_alerts(self, backtest_results):
        """Test degradation detection returns alerts."""
        result = backtest_results.detect_performance_degradation(
            metric="rmse", threshold_pct=1.0, window=1  # Low threshold to trigger alerts
        )

        # Should have boolean flag
        assert "has_degradation" in result
        assert isinstance(result["has_degradation"], bool)
        # Should have list of affected workflows
        assert isinstance(result["affected_workflows"], list)

    def test_detect_degradation_zero_historical_average_not_masked(self):
        """A historical average of exactly 0 must not hide real degradation.

        Regression test: the zero-division guard used to hard-code
        degradation_pct=0 (and therefore is_degraded/has_degradation=False)
        whenever hist_avg == 0, no matter how large recent_avg became. With
        window=3 and values [0, 0, 0, 50, 60, 70], the historical window is
        [0, 0, 0] (avg 0) and the recent window is [50, 60, 70] (avg 60) --
        a severe, obvious degradation that must be flagged.
        """
        vintage_dates = pd.date_range("2023-01-01", periods=6, freq="MS")
        values = [0.0, 0.0, 0.0, 50.0, 60.0, 70.0]
        folds = [
            {
                "metrics": pd.DataFrame({"metric": ["rmse"], "value": [v]}),
                "vintage_info": {
                    "vintage_date": vd,
                    "n_test_obs": 10,
                    "forecast_horizon": pd.Timedelta(days=1),
                },
            }
            for vd, v in zip(vintage_dates, values)
        ]
        results = BacktestResults(results={"wf1": {"folds": folds}})

        monitor = results.detect_performance_degradation("rmse", threshold_pct=10.0, window=3)

        assert monitor["historical_avg"] == 0.0
        assert monitor["recent_avg"] == 60.0
        assert monitor["degradation_pct"] == float("inf")
        assert monitor["has_degradation"] is True
        assert "wf1" in monitor["affected_workflows"]

        detail = monitor["details"][0]
        assert detail["historical_avg"] == 0.0
        assert detail["recent_avg"] == 60.0
        assert detail["degradation_pct"] == float("inf")
        assert detail["is_degraded"] is True

    def test_detect_degradation_zero_historical_and_recent_average_no_degradation(self):
        """hist_avg == 0 and recent_avg == 0 is genuinely no change, not degradation."""
        vintage_dates = pd.date_range("2023-01-01", periods=6, freq="MS")
        values = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        folds = [
            {
                "metrics": pd.DataFrame({"metric": ["rmse"], "value": [v]}),
                "vintage_info": {
                    "vintage_date": vd,
                    "n_test_obs": 10,
                    "forecast_horizon": pd.Timedelta(days=1),
                },
            }
            for vd, v in zip(vintage_dates, values)
        ]
        results = BacktestResults(results={"wf1": {"folds": folds}})

        monitor = results.detect_performance_degradation("rmse", threshold_pct=10.0, window=3)

        assert monitor["degradation_pct"] == 0.0
        assert monitor["has_degradation"] is False


class TestAnalyzeCoverage:
    """Tests for analyze_coverage method."""

    def test_analyze_coverage(self, backtest_results_with_conformal):
        """Test coverage analysis."""
        result = backtest_results_with_conformal.analyze_coverage(alpha=0.05)

        assert isinstance(result, pd.DataFrame)
        assert "wflow_id" in result.columns
        assert "expected_coverage" in result.columns
        assert "actual_coverage" in result.columns
        assert "coverage_gap" in result.columns

    def test_analyze_coverage_no_intervals(self, backtest_results):
        """Test coverage analysis when no intervals available."""
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = backtest_results.analyze_coverage(alpha=0.05)

            # Should warn about missing intervals
            assert len(w) >= 1


# ============================================================================
# Tests for BacktestResultsGrouped class
# ============================================================================


class TestBacktestResultsGrouped:
    """Tests for BacktestResultsGrouped class."""

    def test_initialization(self, grouped_backtest_results):
        """Test initialization."""
        assert len(grouped_backtest_results.workflow_ids) == 2
        assert len(grouped_backtest_results.groups) == 3
        assert grouped_backtest_results.group_col == "region"

    def test_collect_metrics_by_group(self, grouped_backtest_results):
        """Test collecting metrics by group."""
        metrics = grouped_backtest_results.collect_metrics(by_vintage=True, by_group=True)

        assert isinstance(metrics, pd.DataFrame)
        assert "wflow_id" in metrics.columns
        assert "region" in metrics.columns
        assert "metric" in metrics.columns
        assert "value" in metrics.columns

    def test_collect_metrics_averaged(self, grouped_backtest_results):
        """Test collecting averaged metrics."""
        metrics = grouped_backtest_results.collect_metrics(by_vintage=False, by_group=True)

        assert isinstance(metrics, pd.DataFrame)
        assert "region" in metrics.columns

    def test_rank_results_overall(self, grouped_backtest_results):
        """Test overall ranking."""
        ranked = grouped_backtest_results.rank_results(metric="rmse", by_group=False, n=5)

        assert isinstance(ranked, pd.DataFrame)
        assert "rank" in ranked.columns
        assert "wflow_id" in ranked.columns
        assert len(ranked) <= 2  # At most 2 workflows

    def test_rank_results_by_group(self, grouped_backtest_results):
        """Test ranking by group."""
        ranked = grouped_backtest_results.rank_results(metric="rmse", by_group=True, n=2)

        assert isinstance(ranked, pd.DataFrame)
        assert "rank" in ranked.columns
        assert "region" in ranked.columns

    def test_compare_groups(self, grouped_backtest_results):
        """Test group comparison."""
        comparison = grouped_backtest_results.compare_groups(metric="rmse")

        assert isinstance(comparison, pd.DataFrame)
        assert "region" in comparison.columns
        assert "mean_rmse" in comparison.columns
        assert "best_workflow" in comparison.columns
        assert "rank" in comparison.columns
        assert len(comparison) == 3  # Three groups

    def test_identify_problem_groups(self, grouped_backtest_results):
        """Test identifying problem groups."""
        problems = grouped_backtest_results.identify_problem_groups(
            metric="rmse", threshold_percentile=75
        )

        assert isinstance(problems, pd.DataFrame)
        assert "is_problem" in problems.columns
        assert "gap_from_best" in problems.columns
        assert "percentile" in problems.columns

    def test_analyze_group_stability(self, grouped_backtest_results):
        """Test group stability analysis."""
        stability = grouped_backtest_results.analyze_group_stability(metric="rmse")

        assert isinstance(stability, pd.DataFrame)
        assert "wflow_id" in stability.columns
        assert "mean_rank" in stability.columns
        assert "std_rank" in stability.columns
        assert "rank_consistency" in stability.columns

    def test_get_group_results(self, grouped_backtest_results):
        """Test getting results for specific group."""
        north_results = grouped_backtest_results.get_group_results("North")

        assert isinstance(north_results, BacktestResults)
        assert len(north_results.workflow_ids) == 2

    def test_get_group_results_invalid(self, grouped_backtest_results):
        """Test error on invalid group."""
        with pytest.raises(ValueError, match="not found"):
            grouped_backtest_results.get_group_results("Invalid")

    def test_test_group_differences(self, grouped_backtest_results):
        """Test statistical test for group differences."""
        result = grouped_backtest_results.test_group_differences(
            workflow="wf1", metric="rmse", alpha=0.05
        )

        assert isinstance(result, dict)
        assert "h_statistic" in result
        assert "p_value" in result
        assert "is_significant" in result
        assert "group_medians" in result

    def test_repr(self, grouped_backtest_results):
        """Test string representation."""
        repr_str = repr(grouped_backtest_results)
        assert "BacktestResultsGrouped" in repr_str
        assert "2 workflows" in repr_str
        assert "3 groups" in repr_str


# ============================================================================
# Tests for new visualization functions
# ============================================================================


class TestPlotResidualDiagnostics:
    """Tests for plot_residual_diagnostics function."""

    def test_basic_plot(self, backtest_results):
        """Test basic residual diagnostics plot."""
        fig = plot_residual_diagnostics(backtest_results, workflow="wf1")

        assert isinstance(fig, go.Figure)
        # Should have 4 subplots
        assert len(fig.data) >= 4

    def test_with_vintage_date(self, backtest_results):
        """Test plot with specific vintage date."""
        fig = plot_residual_diagnostics(
            backtest_results, workflow="wf1", vintage_date=pd.Timestamp("2023-01-01")
        )

        assert isinstance(fig, go.Figure)

    def test_invalid_workflow(self, backtest_results):
        """Test error on invalid workflow."""
        with pytest.raises(ValueError, match="found"):
            plot_residual_diagnostics(backtest_results, workflow="invalid")


class TestPlotForecastVsActual:
    """Tests for plot_forecast_vs_actual function."""

    def test_basic_plot(self, backtest_results):
        """Test basic forecast vs actual plot."""
        fig = plot_forecast_vs_actual(backtest_results, workflow="wf1")

        assert isinstance(fig, go.Figure)
        # Should have at least 2 traces (actual and predicted)
        assert len(fig.data) >= 2

    def test_with_vintage_date(self, backtest_results):
        """Test plot with specific vintage date."""
        fig = plot_forecast_vs_actual(
            backtest_results,
            workflow="wf1",
            vintage_date=pd.Timestamp("2023-01-01"),
            date_col="date",
        )

        assert isinstance(fig, go.Figure)

    def test_invalid_workflow(self, backtest_results):
        """Test error on invalid workflow."""
        with pytest.raises(ValueError, match="found"):
            plot_forecast_vs_actual(backtest_results, workflow="invalid")


class TestPlotModelComparisonMatrix:
    """Tests for plot_model_comparison_matrix function."""

    def test_basic_plot(self, backtest_results):
        """Test basic model comparison matrix."""
        fig = plot_model_comparison_matrix(backtest_results, metric="rmse")

        assert isinstance(fig, go.Figure)

    def test_with_specific_workflows(self, backtest_results):
        """Test plot with specific workflows."""
        fig = plot_model_comparison_matrix(
            backtest_results, metric="rmse", workflows=["wf1", "wf2"]
        )

        assert isinstance(fig, go.Figure)

    def test_invalid_metric(self, backtest_results):
        """Test error on invalid metric."""
        with pytest.raises(ValueError, match="not found"):
            plot_model_comparison_matrix(backtest_results, metric="invalid")


class TestPlotConfidenceIntervals:
    """Tests for plot_confidence_intervals function."""

    def test_basic_plot(self, backtest_results):
        """Test basic confidence intervals plot."""
        fig = plot_confidence_intervals(backtest_results, metric="rmse")

        assert isinstance(fig, go.Figure)

    def test_with_confidence_level(self, backtest_results):
        """Test plot with custom confidence level."""
        fig = plot_confidence_intervals(backtest_results, metric="rmse", confidence=0.90)

        assert isinstance(fig, go.Figure)

    def test_with_specific_workflows(self, backtest_results):
        """Test plot with specific workflows."""
        fig = plot_confidence_intervals(backtest_results, metric="rmse", workflows=["wf1"])

        assert isinstance(fig, go.Figure)


# ============================================================================
# Integration tests
# ============================================================================


class TestBacktestEnhancementsIntegration:
    """Integration tests for enhanced backtesting functionality."""

    def test_full_backtest_analysis_workflow(self, backtest_results):
        """Test complete backtest analysis workflow."""
        # 1. Rank results
        ranked = backtest_results.rank_results("rmse", n=5)
        assert len(ranked) > 0

        # 2. Analyze vintage drift
        drift = backtest_results.analyze_vintage_drift("rmse")
        assert "drift_from_start" in drift.columns

        # 3. Compare models statistically
        dm_result = backtest_results.test_model_significance("wf1", "wf2", "rmse")
        assert "p_value" in dm_result

        # 4. Compute confidence intervals
        ci = backtest_results.compute_confidence_intervals("rmse")
        assert "ci_lower" in ci.columns

        # 5. Detect degradation
        degradation = backtest_results.detect_performance_degradation("rmse")
        assert "has_degradation" in degradation

    def test_grouped_analysis_workflow(self, grouped_backtest_results):
        """Test complete grouped backtest analysis workflow."""
        # 1. Compare groups
        comparison = grouped_backtest_results.compare_groups("rmse")
        assert len(comparison) == 3

        # 2. Find problem groups
        problems = grouped_backtest_results.identify_problem_groups("rmse")
        assert "is_problem" in problems.columns

        # 3. Analyze stability
        stability = grouped_backtest_results.analyze_group_stability("rmse")
        assert "rank_consistency" in stability.columns

        # 4. Test group differences
        diff_test = grouped_backtest_results.test_group_differences("wf1", "rmse")
        assert "p_value" in diff_test

        # 5. Get specific group results
        north = grouped_backtest_results.get_group_results("North")
        assert isinstance(north, BacktestResults)

    def test_visualization_workflow(self, backtest_results):
        """Test visualization creation workflow."""
        # 1. Residual diagnostics
        fig1 = plot_residual_diagnostics(backtest_results, workflow="wf1")
        assert isinstance(fig1, go.Figure)

        # 2. Forecast vs actual
        fig2 = plot_forecast_vs_actual(backtest_results, workflow="wf1")
        assert isinstance(fig2, go.Figure)

        # 3. Model comparison
        fig3 = plot_model_comparison_matrix(backtest_results, metric="rmse")
        assert isinstance(fig3, go.Figure)

        # 4. Confidence intervals
        fig4 = plot_confidence_intervals(backtest_results, metric="rmse")
        assert isinstance(fig4, go.Figure)
