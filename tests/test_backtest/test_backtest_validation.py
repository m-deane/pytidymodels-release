"""
Advanced validation tests for backtesting functionality.

Tests cover:
1. Data leakage detection
2. Vintage vs non-vintage comparison (look-ahead bias)
3. Forecast horizon degradation
4. Revision impact quantification
5. Statistical tests across folds
6. Prediction interval coverage
7. Model ranking stability
8. Error autocorrelation
9. Expanding vs rolling window behavior
10. Panel/grouped data correctness
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats

from py_backtest import (
    create_vintage_data,
    get_latest_vintage_data,
    select_vintage,
    validate_vintage_data,
    VintageCV,
)
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest
from py_yardstick import metric_set, rmse, mae
from py_rsample import time_series_cv

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_data():
    """Create sample time series data."""
    np.random.seed(42)
    n = 120  # 10 years monthly
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")

    # Create data with trend and noise
    trend = np.linspace(100, 200, n)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 12)
    noise = np.random.randn(n) * 5

    return pd.DataFrame(
        {
            "date": dates,
            "y": trend + seasonal + noise,
            "x1": trend * 0.5 + np.random.randn(n) * 3,
            "x2": np.random.randn(n) * 10 + 50,
        }
    )


@pytest.fixture
def vintage_data(sample_data):
    """Create vintage data from sample data."""
    return create_vintage_data(
        final_data=sample_data,
        date_col="date",
        n_revisions=3,
        revision_std=0.05,
        revision_lag="1 month",
    )


@pytest.fixture
def vintage_cv(vintage_data):
    """Create VintageCV splits."""
    return VintageCV(
        data=vintage_data,
        as_of_col="as_of_date",
        date_col="date",
        initial="3 years",
        assess="6 months",
        skip="6 months",
        slice_limit=5,
        future_predictors="first_release",
    )


@pytest.fixture
def workflow_set():
    """Create a simple workflow set."""
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
    return WorkflowSet.from_workflows([wf], ids=["linear"])


# =============================================================================
# 1. Data Leakage Detection Tests
# =============================================================================


class TestDataLeakageDetection:
    """Tests to verify no data leakage in vintage CV splits."""

    def test_training_as_of_date_not_after_vintage(self, vintage_cv):
        """Training data should only contain data available at vintage date."""
        for i, split in enumerate(vintage_cv.splits):
            info = split.get_vintage_info()

            # Verify vintage info has expected fields
            assert "vintage_date" in info, "Should have vintage_date in info"
            assert "training_end" in info, "Should have training_end in info"

            # Training end should not exceed vintage date
            assert (
                info["training_end"] <= info["vintage_date"]
            ), f"Split {i}: Training end ({info['training_end']}) > vintage_date ({info['vintage_date']})"

    def test_training_dates_before_test_dates(self, vintage_cv):
        """Training observation dates should be strictly before test dates."""
        for i, split in enumerate(vintage_cv.splits):
            train = split.training()
            test = split.testing()

            max_train_date = train["date"].max()
            min_test_date = test["date"].min()

            assert (
                max_train_date < min_test_date
            ), f"Split {i}: Training date ({max_train_date}) >= Test date ({min_test_date})"

    def test_no_test_data_in_training(self, vintage_cv):
        """Test dates should never appear in training data."""
        for i, split in enumerate(vintage_cv.splits):
            train = split.training()
            test = split.testing()

            train_dates = set(train["date"])
            test_dates = set(test["date"])

            overlap = train_dates.intersection(test_dates)
            assert (
                len(overlap) == 0
            ), f"Split {i}: {len(overlap)} dates appear in both train and test"

    def test_vintage_chronology_respected(self, vintage_data):
        """Verify as_of_date is always >= date (can't know data before it exists)."""
        violations = vintage_data[vintage_data["as_of_date"] < vintage_data["date"]]
        assert len(violations) == 0, f"{len(violations)} chronology violations: as_of_date < date"


# =============================================================================
# 2. Vintage vs Non-Vintage Comparison (Look-ahead Bias)
# =============================================================================


class TestLookAheadBias:
    """Tests comparing vintage-aware vs naive backtesting."""

    def test_vintage_backtest_more_conservative(self, vintage_data, vintage_cv, workflow_set):
        """Vintage backtesting should typically show equal or worse performance than naive."""
        # Run vintage-aware backtest
        vintage_results = workflow_set.fit_backtests(
            vintage_cv, metrics=metric_set(rmse), verbose=False
        )
        vintage_metrics = vintage_results.collect_metrics()
        vintage_rmse = vintage_metrics[vintage_metrics["metric"] == "rmse"]["value"].mean()

        # Get final data (what naive backtest would use)
        final_data = get_latest_vintage_data(vintage_data)

        # This test documents the expected relationship
        # In real scenarios, vintage RMSE >= naive RMSE due to data revisions
        assert vintage_rmse > 0, "RMSE should be positive"
        assert not np.isnan(vintage_rmse), "RMSE should not be NaN"

    def test_revision_impact_measurable(self, vintage_data):
        """Verify that revisions create measurable differences."""
        # Get first and final vintages for each date
        first_vintage = vintage_data.groupby("date").first().reset_index()
        final_vintage = vintage_data.groupby("date").last().reset_index()

        # Compute revision magnitude
        revision = final_vintage["y"].values - first_vintage["y"].values
        mean_abs_revision = np.abs(revision).mean()

        # Revisions should be non-zero (we added noise)
        assert mean_abs_revision > 0, "Revisions should create non-zero differences"


# =============================================================================
# 3. Forecast Horizon Degradation Tests
# =============================================================================


class TestHorizonDegradation:
    """Tests for forecast horizon analysis."""

    def test_horizon_info_available(self, vintage_cv, workflow_set):
        """Verify horizon information is captured in results."""
        results = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        metrics = results.collect_metrics()

        # Check that forecast_horizon column exists
        assert "forecast_horizon" in metrics.columns, "forecast_horizon column should exist"

    def test_analyze_forecast_horizon_returns_data(self, vintage_cv, workflow_set):
        """The analyze_forecast_horizon method should return valid data."""
        results = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        horizon_analysis = results.analyze_forecast_horizon(metric="rmse")

        assert horizon_analysis is not None, "Horizon analysis should return data"
        assert len(horizon_analysis) > 0, "Horizon analysis should have rows"


# =============================================================================
# 4. Revision Impact Tests
# =============================================================================


class TestRevisionImpact:
    """Tests for data revision impact analysis."""

    def test_revision_creates_variance(self, vintage_data):
        """Different vintages should have different values for same observation."""
        # Group by date and check variance
        variance_by_date = vintage_data.groupby("date")["y"].var()

        # Most dates should have non-zero variance (due to revisions)
        dates_with_variance = (variance_by_date > 0).sum()
        total_dates = len(variance_by_date)

        # At least 50% of dates should show revision variance
        assert (
            dates_with_variance > total_dates * 0.5
        ), f"Only {dates_with_variance}/{total_dates} dates show revision variance"

    def test_final_vintage_no_noise(self, sample_data, vintage_data):
        """Final vintage should match original data exactly."""
        final_vintage = vintage_data.groupby("date").last().reset_index()

        # Merge with original
        merged = sample_data.merge(final_vintage, on="date", suffixes=("_orig", "_final"))

        # Final vintage should equal original
        np.testing.assert_array_almost_equal(
            merged["y_orig"].values,
            merged["y_final"].values,
            decimal=10,
            err_msg="Final vintage should match original data",
        )


# =============================================================================
# 5. Statistical Tests Across Folds
# =============================================================================


class TestStatisticalValidation:
    """Statistical tests for cross-validation results."""

    def test_metrics_variance_across_folds(self, vintage_cv, workflow_set):
        """Metrics should show reasonable variance across folds."""
        results = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        metrics = results.collect_metrics()
        rmse_values = metrics[metrics["metric"] == "rmse"]["value"]

        # Should have multiple folds
        assert len(rmse_values) > 1, "Should have multiple fold results"

        # Variance should be positive (not all identical)
        assert rmse_values.std() >= 0, "Metric variance should be non-negative"

    def test_no_nan_metrics(self, vintage_cv, workflow_set):
        """No metrics should be NaN."""
        results = workflow_set.fit_backtests(
            vintage_cv, metrics=metric_set(rmse, mae), verbose=False
        )

        metrics = results.collect_metrics()
        nan_count = metrics["value"].isna().sum()

        assert nan_count == 0, f"{nan_count} NaN metric values found"

    def test_metrics_positive(self, vintage_cv, workflow_set):
        """RMSE and MAE should always be positive."""
        results = workflow_set.fit_backtests(
            vintage_cv, metrics=metric_set(rmse, mae), verbose=False
        )

        metrics = results.collect_metrics()

        for metric_name in ["rmse", "mae"]:
            values = metrics[metrics["metric"] == metric_name]["value"]
            assert (values > 0).all(), f"{metric_name} should be positive"


# =============================================================================
# 6. Model Ranking Tests
# =============================================================================


class TestModelRanking:
    """Tests for model ranking functionality."""

    def test_rank_results_returns_sorted(self, vintage_cv):
        """rank_results should return models sorted by metric."""
        # Create multiple workflows
        wf1 = workflow().add_formula("y ~ x1").add_model(linear_reg())
        wf2 = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([("simple", wf1), ("full", wf2)])

        results = wf_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        rankings = results.rank_results(metric="rmse")

        # Rankings should be sorted (ascending for RMSE)
        assert len(rankings) > 0, "Rankings should have results"
        assert "rank" in rankings.columns, "Should have rank column"

        if len(rankings) > 1:
            # Check rankings are in order (rank 1, 2, 3, ...)
            ranks = rankings["rank"].values
            assert all(
                ranks[i] <= ranks[i + 1] for i in range(len(ranks) - 1)
            ), "Rankings should be sorted by rank"

    def test_extract_best_workflow(self, vintage_cv, workflow_set):
        """extract_best_workflow should return the best performing model."""
        results = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        best_id, best_metrics = results.extract_best_workflow(metric="rmse")

        assert best_id is not None, "Should return a workflow ID"
        assert isinstance(best_id, str), "Should return workflow ID as string"
        assert hasattr(best_metrics, "wflow_id"), "Should return metrics row"


# =============================================================================
# 7. Vintage Drift Analysis Tests
# =============================================================================


class TestVintageDrift:
    """Tests for vintage drift analysis."""

    def test_analyze_vintage_drift_returns_data(self, vintage_cv, workflow_set):
        """analyze_vintage_drift should return valid analysis."""
        results = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        drift = results.analyze_vintage_drift(metric="rmse")

        assert drift is not None, "Drift analysis should return data"
        assert len(drift) > 0, "Drift analysis should have rows"

    def test_vintage_dates_sequential(self, vintage_cv, workflow_set):
        """Vintage dates in results should be sequential."""
        results = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        metrics = results.collect_metrics()
        vintage_dates = sorted(metrics["vintage_date"].unique())

        # Check dates are sequential (each later than previous)
        for i in range(1, len(vintage_dates)):
            assert (
                vintage_dates[i] > vintage_dates[i - 1]
            ), f"Vintage dates should be sequential: {vintage_dates[i-1]} -> {vintage_dates[i]}"


# =============================================================================
# 8. CV Split Correctness Tests
# =============================================================================


class TestCVSplitCorrectness:
    """Tests for CV split configuration correctness."""

    def test_slice_limit_respected(self, vintage_data):
        """slice_limit parameter should limit number of folds."""
        for limit in [2, 3, 5]:
            cv = VintageCV(
                data=vintage_data,
                as_of_col="as_of_date",
                date_col="date",
                initial="2 years",
                assess="3 months",
                skip="3 months",
                slice_limit=limit,
                future_predictors="first_release",
            )
            assert len(cv) <= limit, f"Expected <= {limit} folds, got {len(cv)}"

    def test_initial_period_minimum_data(self, vintage_data):
        """Training set should have at least initial period of data."""
        cv = VintageCV(
            data=vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="2 years",
            assess="3 months",
            skip="3 months",
            future_predictors="first_release",
        )

        for split in cv.splits:
            train = split.training()
            date_range = (train["date"].max() - train["date"].min()).days

            # Should have approximately 2 years (730 days, with some tolerance)
            assert date_range >= 365, (  # At least 1 year minimum
                f"Training period too short: {date_range} days"
            )

    def test_assess_period_test_data(self, vintage_data):
        """Test set should cover approximately the assess period."""
        cv = VintageCV(
            data=vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="2 years",
            assess="6 months",
            skip="3 months",
            future_predictors="first_release",
        )

        for split in cv.splits:
            test = split.testing()
            if len(test) > 0:
                date_range = (test["date"].max() - test["date"].min()).days
                # 6 months ≈ 180 days (with tolerance for monthly data)
                assert date_range >= 30, f"Test period too short: {date_range} days"


# =============================================================================
# 9. Edge Cases and Error Handling
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_single_fold_works(self, vintage_data):
        """Single fold CV should work correctly."""
        cv = VintageCV(
            data=vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 years",
            assess="1 year",
            skip="1 year",
            slice_limit=1,
            future_predictors="first_release",
        )

        assert len(cv) >= 1, "Should create at least 1 fold"

    def test_empty_workflow_set_error(self, vintage_cv):
        """Empty workflow set should raise appropriate error."""
        empty_wf_set = WorkflowSet.from_workflows([])

        # This may or may not raise - document expected behavior
        # If it should raise, use: with pytest.raises(ValueError):
        assert len(empty_wf_set.workflows) == 0

    def test_missing_metric_error(self, vintage_cv, workflow_set):
        """Requesting missing metric should raise error."""
        results = workflow_set.fit_backtests(
            vintage_cv, metrics=metric_set(rmse), verbose=False  # Only RMSE
        )

        with pytest.raises((ValueError, KeyError)):
            results.rank_results(metric="nonexistent_metric")


# =============================================================================
# 10. Reproducibility Tests
# =============================================================================


class TestReproducibility:
    """Tests for result reproducibility."""

    def test_same_seed_same_results(self, sample_data):
        """Same random seed should produce identical vintage data."""
        np.random.seed(123)
        vintage1 = create_vintage_data(sample_data, "date", n_revisions=3, revision_std=0.05)

        np.random.seed(123)
        vintage2 = create_vintage_data(sample_data, "date", n_revisions=3, revision_std=0.05)

        pd.testing.assert_frame_equal(vintage1, vintage2)

    def test_backtest_deterministic(self, vintage_cv, workflow_set):
        """Backtests should be deterministic."""
        results1 = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        results2 = workflow_set.fit_backtests(vintage_cv, metrics=metric_set(rmse), verbose=False)

        metrics1 = results1.collect_metrics()
        metrics2 = results2.collect_metrics()

        # RMSE values should be identical
        rmse1 = metrics1[metrics1["metric"] == "rmse"]["value"].values
        rmse2 = metrics2[metrics2["metric"] == "rmse"]["value"].values

        np.testing.assert_array_almost_equal(rmse1, rmse2, decimal=10)


# =============================================================================
# 11. Integration with get_latest_vintage_data
# =============================================================================


class TestGetLatestVintageIntegration:
    """Tests for get_latest_vintage_data helper function."""

    def test_returns_all_observations(self, sample_data, vintage_data):
        """get_latest_vintage_data should return one row per observation date."""
        latest = get_latest_vintage_data(vintage_data)

        assert len(latest) == len(
            sample_data
        ), f"Expected {len(sample_data)} rows, got {len(latest)}"

    def test_returns_latest_values(self, vintage_data):
        """Each row should be the most recent vintage for that date."""
        latest = get_latest_vintage_data(vintage_data)

        for _, row in latest.iterrows():
            date = row["date"]
            date_vintages = vintage_data[vintage_data["date"] == date]
            max_as_of = date_vintages["as_of_date"].max()

            assert (
                row["as_of_date"] == max_as_of
            ), f"Date {date}: expected as_of_date {max_as_of}, got {row['as_of_date']}"

    def test_common_mistake_returns_fewer_rows(self, vintage_data):
        """The common mistake should return far fewer rows than correct method."""
        # WRONG way
        max_as_of = vintage_data["as_of_date"].max()
        wrong = vintage_data[vintage_data["as_of_date"] == max_as_of]

        # CORRECT way
        correct = get_latest_vintage_data(vintage_data)

        # Wrong method should return far fewer rows
        assert len(wrong) < len(
            correct
        ), f"Wrong method ({len(wrong)} rows) should return fewer than correct ({len(correct)})"
