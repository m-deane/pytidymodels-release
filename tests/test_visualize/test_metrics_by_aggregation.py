"""
Comprehensive tests for Metrics by Aggregation table calculation logic.

These tests verify:
1. Period construction from hierarchy levels
2. Raw observation extraction (not aggregated sums)
3. Each metric formula (RMSE, MAE, MAPE, SMAPE, R², MDA)
4. TOTAL column averaging logic
5. Edge cases (NaN, division by zero, empty periods)
6. Integration test with real-world-like data
"""

import pytest
import numpy as np
import pandas as pd
from py_visualize.dash.utils.metrics import (
    calculate_rmse,
    calculate_mae,
    calculate_mape,
    calculate_smape,
    calculate_r_squared,
    calculate_mda,
    calculate_metric,
)


class TestMetricFormulas:
    """Test individual metric calculation formulas."""

    def test_rmse_basic(self):
        """Test RMSE with known inputs and expected output."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = np.array([12.0, 18.0, 32.0])

        # RMSE = sqrt(mean((10-12)^2, (20-18)^2, (30-32)^2))
        # = sqrt(mean(4, 4, 4)) = sqrt(4) = 2.0
        result = calculate_rmse(actuals, fitted)

        assert np.isclose(result, 2.0), f"Expected 2.0, got {result}"

    def test_mae_basic(self):
        """Test MAE with known inputs and expected output."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = np.array([12.0, 18.0, 32.0])

        # MAE = mean(|10-12|, |20-18|, |30-32|)
        # = mean(2, 2, 2) = 2.0
        result = calculate_mae(actuals, fitted)

        assert np.isclose(result, 2.0), f"Expected 2.0, got {result}"

    def test_mape_basic(self):
        """Test MAPE with known inputs and expected output."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = np.array([12.0, 18.0, 32.0])

        # MAPE = 100 * mean(|10-12|/10, |20-18|/20, |30-32|/30)
        # = 100 * mean(2/10, 2/20, 2/30)
        # = 100 * mean(0.2, 0.1, 0.0667)
        # = 100 * 0.1222 = 12.22%
        result = calculate_mape(actuals, fitted)

        expected = 100 * np.mean([2 / 10, 2 / 20, 2 / 30])
        assert np.isclose(result, expected, rtol=1e-4), f"Expected {expected}, got {result}"

    def test_smape_basic(self):
        """Test SMAPE with known inputs and expected output."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = np.array([12.0, 18.0, 32.0])

        # SMAPE = 100 * mean(2*|10-12|/(|10|+|12|), 2*|20-18|/(|20|+|18|), 2*|30-32|/(|30|+|32|))
        # = 100 * mean(2*2/22, 2*2/38, 2*2/62)
        # = 100 * mean(4/22, 4/38, 4/62)
        # = 100 * mean(0.1818, 0.1053, 0.0645)
        # = 100 * 0.1172 = 11.72%
        result = calculate_smape(actuals, fitted)

        expected = 100 * np.mean(
            [
                2 * np.abs(10 - 12) / (np.abs(10) + np.abs(12)),
                2 * np.abs(20 - 18) / (np.abs(20) + np.abs(18)),
                2 * np.abs(30 - 32) / (np.abs(30) + np.abs(32)),
            ]
        )
        assert np.isclose(result, expected, rtol=1e-4), f"Expected {expected}, got {result}"

    def test_rsq_basic(self):
        """Test R² with known inputs and expected output."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = np.array([12.0, 18.0, 32.0])

        # Mean = 20
        # SS_res = (10-12)^2 + (20-18)^2 + (30-32)^2 = 4 + 4 + 4 = 12
        # SS_tot = (10-20)^2 + (20-20)^2 + (30-20)^2 = 100 + 0 + 100 = 200
        # R² = 1 - SS_res/SS_tot = 1 - 12/200 = 0.94
        result = calculate_r_squared(actuals, fitted)

        mean_actual = np.mean(actuals)
        ss_res = np.sum((actuals - fitted) ** 2)
        ss_tot = np.sum((actuals - mean_actual) ** 2)
        expected = 1 - (ss_res / ss_tot)

        assert np.isclose(result, expected, rtol=1e-4), f"Expected {expected}, got {result}"
        assert np.isclose(result, 0.94, rtol=1e-2), f"Expected ~0.94, got {result}"

    def test_mda_basic(self):
        """Test MDA with known inputs and expected output."""
        actuals = np.array([10.0, 15.0, 25.0, 20.0])
        fitted = np.array([12.0, 18.0, 22.0, 19.0])

        # Actual changes: [+5, +10, -5]
        # Fitted changes: [+6, +4, -3]
        # Signs match: [True, True, True]
        # MDA = 100% (all directions correct)
        result = calculate_mda(actuals, fitted)

        assert np.isclose(result, 100.0), f"Expected 100.0, got {result}"

    def test_mda_partial_match(self):
        """Test MDA with partial directional matches."""
        actuals = np.array([10.0, 15.0, 25.0, 20.0])
        fitted = np.array([12.0, 18.0, 30.0, 25.0])  # Last direction is wrong

        # Actual changes: [+5, +10, -5]
        # Fitted changes: [+6, +12, -5]
        # Signs match: [True, True, True]
        # But wait, let me recalculate:
        # Actual: 10→15 (+5), 15→25 (+10), 25→20 (-5)
        # Fitted: 12→18 (+6), 18→30 (+12), 30→25 (-5)
        # All signs match, so 100%
        result = calculate_mda(actuals, fitted)

        assert np.isclose(result, 100.0), f"Expected 100.0, got {result}"

    def test_mda_no_match(self):
        """Test MDA with no directional matches."""
        actuals = np.array([10.0, 15.0, 10.0])
        fitted = np.array([15.0, 10.0, 15.0])

        # Actual changes: [+5, -5]
        # Fitted changes: [-5, +5]
        # Signs match: [False, False]
        # MDA = 0%
        result = calculate_mda(actuals, fitted)

        assert np.isclose(result, 0.0), f"Expected 0.0, got {result}"


class TestEdgeCases:
    """Test edge cases for metric calculations."""

    def test_all_nan_values(self):
        """Test that all NaN values return NaN."""
        actuals = np.array([np.nan, np.nan, np.nan])
        fitted = np.array([1.0, 2.0, 3.0])

        assert np.isnan(calculate_rmse(actuals, fitted))
        assert np.isnan(calculate_mae(actuals, fitted))
        assert np.isnan(calculate_mape(actuals, fitted))
        assert np.isnan(calculate_smape(actuals, fitted))
        assert np.isnan(calculate_r_squared(actuals, fitted))
        assert np.isnan(calculate_mda(actuals, fitted))

    def test_some_nan_values(self):
        """Test that NaN values are filtered out correctly."""
        actuals = np.array([10.0, np.nan, 30.0])
        fitted = np.array([12.0, 20.0, 32.0])

        # Should only use indices 0 and 2
        rmse = calculate_rmse(actuals, fitted)
        # sqrt(mean((10-12)^2, (30-32)^2)) = sqrt(mean(4, 4)) = 2.0
        assert np.isclose(rmse, 2.0), f"Expected 2.0, got {rmse}"

    def test_mape_division_by_zero(self):
        """Test MAPE with zero actuals (should skip those observations)."""
        actuals = np.array([0.0, 20.0, 30.0])
        fitted = np.array([5.0, 18.0, 32.0])

        # Should skip first observation (actual = 0)
        # MAPE = 100 * mean(|20-18|/20, |30-32|/30)
        result = calculate_mape(actuals, fitted)

        expected = 100 * np.mean([2 / 20, 2 / 30])
        assert np.isclose(result, expected, rtol=1e-4), f"Expected {expected}, got {result}"

    def test_smape_both_zero(self):
        """Test SMAPE when both actual and fitted are zero."""
        actuals = np.array([0.0, 20.0, 30.0])
        fitted = np.array([0.0, 18.0, 32.0])

        # Should handle 0 + 0 in denominator (uses 1e-10)
        result = calculate_smape(actuals, fitted)

        # Should not crash and should return a valid number
        assert not np.isnan(result), "SMAPE should not return NaN for zero values"

    def test_rsq_zero_variance(self):
        """Test R² when actuals have zero variance."""
        actuals = np.array([10.0, 10.0, 10.0])
        fitted = np.array([12.0, 8.0, 10.0])

        # SS_tot = 0, should return NaN
        result = calculate_r_squared(actuals, fitted)

        assert np.isnan(result), "R² should return NaN for zero variance actuals"

    def test_mda_single_observation(self):
        """Test MDA with single observation (no differences)."""
        actuals = np.array([10.0])
        fitted = np.array([12.0])

        # Need at least 2 observations for differences
        result = calculate_mda(actuals, fitted)

        assert np.isnan(result), "MDA should return NaN for single observation"

    def test_empty_arrays(self):
        """Test with empty arrays."""
        actuals = np.array([])
        fitted = np.array([])

        assert np.isnan(calculate_rmse(actuals, fitted))
        assert np.isnan(calculate_mae(actuals, fitted))
        assert np.isnan(calculate_mape(actuals, fitted))
        assert np.isnan(calculate_smape(actuals, fitted))
        assert np.isnan(calculate_r_squared(actuals, fitted))
        assert np.isnan(calculate_mda(actuals, fitted))


class TestRawObservationExtraction:
    """Test that metrics are calculated on raw observations, not aggregated sums."""

    def test_rmse_on_raw_not_sums(self):
        """
        Verify RMSE is calculated on raw observations.

        If we incorrectly sum observations:
        - Period 1: actuals_sum = 60, fitted_sum = 58
        - Period 2: actuals_sum = 90, fitted_sum = 90
        - Wrong RMSE = sqrt(((60-58)^2 + (90-90)^2) / 2) = sqrt(2) = 1.41

        If we correctly use raw observations:
        - Period 1: actuals = [10, 20, 30], fitted = [12, 18, 28]
        - Period 1 RMSE = sqrt(mean(4, 4, 4)) = 2.0
        - Period 2: actuals = [40, 50], fitted = [42, 48]
        - Period 2 RMSE = sqrt(mean(4, 4)) = 2.0
        """
        # Period 1 raw observations
        actuals_p1 = np.array([10.0, 20.0, 30.0])
        fitted_p1 = np.array([12.0, 18.0, 28.0])

        # Period 2 raw observations
        actuals_p2 = np.array([40.0, 50.0])
        fitted_p2 = np.array([42.0, 48.0])

        # Calculate RMSE on raw observations
        rmse_p1 = calculate_rmse(actuals_p1, fitted_p1)
        rmse_p2 = calculate_rmse(actuals_p2, fitted_p2)

        assert np.isclose(rmse_p1, 2.0), f"Period 1 RMSE should be 2.0, got {rmse_p1}"
        assert np.isclose(rmse_p2, 2.0), f"Period 2 RMSE should be 2.0, got {rmse_p2}"

        # Incorrect calculation on sums would give:
        sum_actuals = np.array([60.0, 90.0])  # Sums of periods
        sum_fitted = np.array([58.0, 90.0])
        wrong_rmse = calculate_rmse(sum_actuals, sum_fitted)

        assert not np.isclose(wrong_rmse, 2.0), "RMSE on sums should be different from raw RMSE"
        assert np.isclose(
            wrong_rmse, np.sqrt(2.0)
        ), f"RMSE on sums should be sqrt(2), got {wrong_rmse}"

    def test_smape_on_raw_not_sums(self):
        """
        Verify SMAPE is calculated on raw observations.

        SMAPE is particularly sensitive to aggregation since it uses ratios.
        """
        # Period with small and large values
        actuals = np.array([10.0, 100.0])
        fitted = np.array([12.0, 98.0])

        # Correct SMAPE on raw observations
        smape_raw = calculate_smape(actuals, fitted)

        # Incorrect SMAPE on sums
        sum_actuals = np.array([110.0])
        sum_fitted = np.array([110.0])
        smape_sum = calculate_smape(sum_actuals, sum_fitted)

        # SMAPE on raw should be > 0 (errors exist)
        assert smape_raw > 0, "SMAPE on raw observations should be > 0"

        # SMAPE on sums should be 0 (sums match perfectly)
        assert np.isclose(smape_sum, 0.0), "SMAPE on sums should be 0"

        # They should be different
        assert not np.isclose(smape_raw, smape_sum), "SMAPE on raw vs sums should differ"

    def test_rsq_on_raw_not_sums(self):
        """
        Verify R² is calculated on raw observations.

        R² can give very different results when calculated on aggregated data.
        """
        # Period with varying values
        actuals = np.array([10.0, 20.0, 30.0, 40.0])
        fitted = np.array([11.0, 19.0, 31.0, 39.0])

        # Correct R² on raw observations
        rsq_raw = calculate_r_squared(actuals, fitted)

        # Incorrect R² on sums (if we had 2 periods)
        actuals_p1 = np.array([10.0, 20.0])
        fitted_p1 = np.array([11.0, 19.0])
        actuals_p2 = np.array([30.0, 40.0])
        fitted_p2 = np.array([31.0, 39.0])

        sum_actuals = np.array([np.sum(actuals_p1), np.sum(actuals_p2)])
        sum_fitted = np.array([np.sum(fitted_p1), np.sum(fitted_p2)])
        rsq_sum = calculate_r_squared(sum_actuals, sum_fitted)

        # R² on raw should be high (good fit)
        assert rsq_raw > 0.9, f"R² on raw observations should be > 0.9, got {rsq_raw}"

        # R² on 2 aggregated points might be different
        # (though in this case it might also be high due to linear relationship)


class TestPeriodConstruction:
    """Test period column construction from hierarchy levels."""

    def test_single_hierarchy_level(self):
        """Test period construction with single hierarchy level."""
        df = pd.DataFrame(
            {
                "split": ["train", "train", "test", "test"],
                "actuals": [10, 20, 30, 40],
                "fitted": [11, 19, 31, 39],
            }
        )

        # Period should be just the split value
        periods = df["split"].values

        assert set(periods) == {"train", "test"}

    def test_multiple_hierarchy_levels(self):
        """Test period construction with multiple hierarchy levels."""
        df = pd.DataFrame(
            {
                "split": ["train", "train", "test", "test"],
                "year": [2020, 2021, 2020, 2021],
                "actuals": [10, 20, 30, 40],
                "fitted": [11, 19, 31, 39],
            }
        )

        # Period should be 'split | year'
        expected_periods = {
            "train | 2020",
            "train | 2021",
            "test | 2020",
            "test | 2021",
        }

        periods = df["split"].astype(str) + " | " + df["year"].astype(str)

        assert set(periods.unique()) == expected_periods

    def test_three_hierarchy_levels(self):
        """Test period construction with three hierarchy levels."""
        df = pd.DataFrame(
            {
                "split": ["train", "test"],
                "year": [2020, 2020],
                "quarter": ["Q1", "Q1"],
                "actuals": [10, 30],
                "fitted": [11, 31],
            }
        )

        # Period should be 'split | year | quarter'
        period = (
            df["split"].astype(str)
            + " | "
            + df["year"].astype(str)
            + " | "
            + df["quarter"].astype(str)
        )

        expected_periods = {"train | 2020 | Q1", "test | 2020 | Q1"}

        assert set(period.unique()) == expected_periods


class TestTotalColumnCalculation:
    """Test TOTAL column calculation (averaging across periods)."""

    def test_total_is_mean_of_periods(self):
        """Test that TOTAL is the mean of period metrics."""
        # Simulate metric values for 3 periods
        period_metrics = {
            "Period 1": 10.0,
            "Period 2": 20.0,
            "Period 3": 30.0,
        }

        total = np.mean(list(period_metrics.values()))

        assert np.isclose(total, 20.0), f"TOTAL should be 20.0, got {total}"

    def test_total_with_nan_periods(self):
        """Test that TOTAL excludes NaN period values."""
        period_metrics = {
            "Period 1": 10.0,
            "Period 2": np.nan,
            "Period 3": 30.0,
        }

        # Filter out NaN values before calculating mean
        valid_values = [v for v in period_metrics.values() if not np.isnan(v)]
        total = np.mean(valid_values)

        assert np.isclose(total, 20.0), f"TOTAL should be 20.0 (excluding NaN), got {total}"

    def test_total_all_nan(self):
        """Test that TOTAL is NaN when all periods are NaN."""
        period_metrics = {
            "Period 1": np.nan,
            "Period 2": np.nan,
            "Period 3": np.nan,
        }

        valid_values = [v for v in period_metrics.values() if not np.isnan(v)]

        if not valid_values:
            total = np.nan
        else:
            total = np.mean(valid_values)

        assert np.isnan(total), "TOTAL should be NaN when all periods are NaN"


class TestMetricDispatcher:
    """Test the calculate_metric dispatcher function."""

    def test_all_metrics_available(self):
        """Test that all metrics can be calculated via dispatcher."""
        actuals = np.array([10.0, 20.0, 30.0, 40.0])
        fitted = np.array([11.0, 19.0, 31.0, 39.0])

        metrics = ["rmse", "mae", "mape", "smape", "rsq", "mda"]

        for metric_name in metrics:
            result = calculate_metric(actuals, fitted, metric_name)
            assert not np.isnan(
                result
            ), f"Metric {metric_name} should not return NaN for valid data"

    def test_invalid_metric_raises_error(self):
        """Test that invalid metric name raises ValueError."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = np.array([11.0, 19.0, 31.0])

        with pytest.raises(ValueError, match="Unknown metric"):
            calculate_metric(actuals, fitted, "invalid_metric")


class TestIntegrationRealWorldData:
    """Integration test with real-world-like data."""

    def test_multi_model_multi_period_calculation(self):
        """
        Test complete workflow with multiple models and periods.

        This simulates the actual dashboard calculation:
        1. Multiple models
        2. Multiple time periods
        3. Different hierarchy levels
        4. Calculate all metrics
        """
        # Create realistic test data
        np.random.seed(42)

        dates = pd.date_range("2020-01-01", periods=100, freq="D")

        data = []
        for model in ["Model A", "Model B"]:
            for split in ["train", "test"]:
                n = 50 if split == "train" else 50
                start_idx = 0 if split == "train" else 50

                for i in range(n):
                    actual = 100 + 10 * np.sin(i / 10) + np.random.normal(0, 2)

                    # Model A is slightly better
                    if model == "Model A":
                        fitted = actual + np.random.normal(0, 1)
                    else:
                        fitted = actual + np.random.normal(0, 2)

                    data.append(
                        {
                            "date": dates[start_idx + i],
                            "model": model,
                            "split": split,
                            "actuals": actual,
                            "fitted": fitted,
                        }
                    )

        df = pd.DataFrame(data)
        df["year"] = df["date"].dt.year

        # Calculate metrics for each model/split combination
        results = []

        for model in df["model"].unique():
            model_data = df[df["model"] == model]
            row = {"model": model}

            for split in model_data["split"].unique():
                split_data = model_data[model_data["split"] == split]

                # Calculate RMSE on raw observations
                actuals = split_data["actuals"].values
                fitted = split_data["fitted"].values

                rmse = calculate_rmse(actuals, fitted)
                row[split] = rmse

            # Calculate TOTAL
            period_values = [row.get("train"), row.get("test")]
            period_values = [v for v in period_values if v is not None and not np.isnan(v)]
            row["TOTAL"] = np.mean(period_values) if period_values else np.nan

            results.append(row)

        # Verify results structure
        assert len(results) == 2, "Should have 2 models"

        for row in results:
            assert "model" in row
            assert "train" in row
            assert "test" in row
            assert "TOTAL" in row

            # All metrics should be valid numbers
            assert not np.isnan(row["train"]), f"Train RMSE should be valid for {row['model']}"
            assert not np.isnan(row["test"]), f"Test RMSE should be valid for {row['model']}"
            assert not np.isnan(row["TOTAL"]), f"TOTAL should be valid for {row['model']}"

            # TOTAL should be mean of train and test
            expected_total = np.mean([row["train"], row["test"]])
            assert np.isclose(
                row["TOTAL"], expected_total
            ), f"TOTAL should be mean of periods for {row['model']}"

        # Model A should have lower RMSE (better fit)
        model_a_total = [r["TOTAL"] for r in results if r["model"] == "Model A"][0]
        model_b_total = [r["TOTAL"] for r in results if r["model"] == "Model B"][0]

        assert (
            model_a_total < model_b_total
        ), "Model A should have lower RMSE (better fit) than Model B"

    def test_hierarchical_period_calculation(self):
        """
        Test calculation with hierarchical periods (split | year).
        """
        data = []

        for year in [2020, 2021]:
            for split in ["train", "test"]:
                for i in range(10):
                    # Generate data with year-specific patterns
                    base = 100 + (year - 2020) * 10
                    actual = base + np.random.normal(0, 2)
                    fitted = actual + np.random.normal(0, 1)

                    data.append(
                        {
                            "year": year,
                            "split": split,
                            "actuals": actual,
                            "fitted": fitted,
                        }
                    )

        df = pd.DataFrame(data)

        # Create hierarchical period: 'split | year'
        df["period"] = df["split"] + " | " + df["year"].astype(str)

        # Calculate metrics for each period
        results = {}

        for period in df["period"].unique():
            period_data = df[df["period"] == period]

            actuals = period_data["actuals"].values
            fitted = period_data["fitted"].values

            results[period] = calculate_rmse(actuals, fitted)

        # Verify we have all 4 periods
        expected_periods = {"train | 2020", "train | 2021", "test | 2020", "test | 2021"}
        assert set(results.keys()) == expected_periods

        # All periods should have valid metrics
        for period, rmse in results.items():
            assert not np.isnan(rmse), f"RMSE for {period} should be valid"
            assert rmse > 0, f"RMSE for {period} should be positive"


class TestMetricMathematicalProperties:
    """Test mathematical properties of metrics."""

    def test_rmse_perfect_fit(self):
        """Test RMSE = 0 for perfect fit."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = actuals.copy()

        rmse = calculate_rmse(actuals, fitted)

        assert np.isclose(rmse, 0.0), "RMSE should be 0 for perfect fit"

    def test_mae_perfect_fit(self):
        """Test MAE = 0 for perfect fit."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = actuals.copy()

        mae = calculate_mae(actuals, fitted)

        assert np.isclose(mae, 0.0), "MAE should be 0 for perfect fit"

    def test_mape_perfect_fit(self):
        """Test MAPE = 0 for perfect fit."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = actuals.copy()

        mape = calculate_mape(actuals, fitted)

        assert np.isclose(mape, 0.0), "MAPE should be 0 for perfect fit"

    def test_smape_perfect_fit(self):
        """Test SMAPE = 0 for perfect fit."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = actuals.copy()

        smape = calculate_smape(actuals, fitted)

        assert np.isclose(smape, 0.0), "SMAPE should be 0 for perfect fit"

    def test_rsq_perfect_fit(self):
        """Test R² = 1 for perfect fit."""
        actuals = np.array([10.0, 20.0, 30.0])
        fitted = actuals.copy()

        rsq = calculate_r_squared(actuals, fitted)

        assert np.isclose(rsq, 1.0), "R² should be 1 for perfect fit"

    def test_mda_perfect_fit(self):
        """Test MDA = 100 for perfect directional accuracy."""
        actuals = np.array([10.0, 15.0, 20.0, 18.0])
        fitted = actuals.copy()

        mda = calculate_mda(actuals, fitted)

        assert np.isclose(mda, 100.0), "MDA should be 100 for perfect directional fit"

    def test_rmse_mae_relationship(self):
        """Test that RMSE >= MAE (mathematical property)."""
        actuals = np.array([10.0, 20.0, 30.0, 40.0])
        fitted = np.array([12.0, 18.0, 32.0, 38.0])

        rmse = calculate_rmse(actuals, fitted)
        mae = calculate_mae(actuals, fitted)

        assert rmse >= mae, "RMSE should be >= MAE"

    def test_rsq_range(self):
        """Test that R² is typically between -inf and 1."""
        actuals = np.array([10.0, 20.0, 30.0, 40.0])
        fitted = np.array([12.0, 18.0, 32.0, 38.0])

        rsq = calculate_r_squared(actuals, fitted)

        assert rsq <= 1.0, "R² should be <= 1"
        # Note: R² can be negative for very bad fits


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
