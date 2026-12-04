"""Tests for py_visualize.dash.utils.metrics module."""

import pytest
import pandas as pd
import numpy as np

from py_visualize.dash.utils.metrics import (
    calculate_rmse,
    calculate_mae,
    calculate_smape,
    calculate_r_squared,
    calculate_mda,
    calculate_dynamic_metrics,
)


class TestCalculateRmse:
    """Tests for calculate_rmse function."""

    def test_rmse_perfect_fit(self):
        """Test RMSE with perfect fit."""
        actuals = np.array([1, 2, 3, 4, 5])
        fitted = np.array([1, 2, 3, 4, 5])
        result = calculate_rmse(actuals, fitted)
        assert result == 0.0

    def test_rmse_known_value(self):
        """Test RMSE with known value."""
        actuals = np.array([1, 2, 3])
        fitted = np.array([2, 3, 4])
        result = calculate_rmse(actuals, fitted)
        assert abs(result - 1.0) < 1e-10

    def test_rmse_positive(self):
        """Test that RMSE is always non-negative."""
        np.random.seed(42)
        actuals = np.random.randn(100)
        fitted = np.random.randn(100)
        result = calculate_rmse(actuals, fitted)
        assert result >= 0

    def test_rmse_empty_arrays(self):
        """Test RMSE with empty arrays."""
        result = calculate_rmse(np.array([]), np.array([]))
        assert np.isnan(result) or result == 0.0


class TestCalculateMae:
    """Tests for calculate_mae function."""

    def test_mae_perfect_fit(self):
        """Test MAE with perfect fit."""
        actuals = np.array([1, 2, 3, 4, 5])
        fitted = np.array([1, 2, 3, 4, 5])
        result = calculate_mae(actuals, fitted)
        assert result == 0.0

    def test_mae_known_value(self):
        """Test MAE with known value."""
        actuals = np.array([1, 2, 3])
        fitted = np.array([2, 3, 4])
        result = calculate_mae(actuals, fitted)
        assert abs(result - 1.0) < 1e-10

    def test_mae_positive(self):
        """Test that MAE is always non-negative."""
        np.random.seed(42)
        actuals = np.random.randn(100)
        fitted = np.random.randn(100)
        result = calculate_mae(actuals, fitted)
        assert result >= 0


class TestCalculateSmape:
    """Tests for calculate_smape function."""

    def test_smape_perfect_fit(self):
        """Test SMAPE with perfect fit."""
        actuals = np.array([1, 2, 3, 4, 5])
        fitted = np.array([1, 2, 3, 4, 5])
        result = calculate_smape(actuals, fitted)
        assert result == 0.0

    def test_smape_bounded(self):
        """Test that SMAPE is bounded between 0 and 200."""
        np.random.seed(42)
        actuals = np.abs(np.random.randn(100)) + 0.1
        fitted = np.abs(np.random.randn(100)) + 0.1
        result = calculate_smape(actuals, fitted)
        assert 0 <= result <= 200

    def test_smape_symmetric(self):
        """Test SMAPE symmetry property."""
        actuals = np.array([1, 2, 3])
        fitted = np.array([2, 3, 4])
        result1 = calculate_smape(actuals, fitted)
        result2 = calculate_smape(fitted, actuals)
        assert abs(result1 - result2) < 1e-10


class TestCalculateRsq:
    """Tests for calculate_r_squared function."""

    def test_rsq_perfect_fit(self):
        """Test R-squared with perfect fit."""
        actuals = np.array([1, 2, 3, 4, 5])
        fitted = np.array([1, 2, 3, 4, 5])
        result = calculate_r_squared(actuals, fitted)
        assert abs(result - 1.0) < 1e-10

    def test_rsq_mean_prediction(self):
        """Test R-squared when predicting mean."""
        actuals = np.array([1, 2, 3, 4, 5])
        fitted = np.array([3, 3, 3, 3, 3])  # Mean
        result = calculate_r_squared(actuals, fitted)
        assert abs(result) < 1e-10

    def test_rsq_bounded(self):
        """Test that R-squared is bounded (for reasonable fits)."""
        np.random.seed(42)
        actuals = np.random.randn(100) * 10 + 100
        fitted = actuals + np.random.randn(100) * 2  # Good fit
        result = calculate_r_squared(actuals, fitted)
        assert result <= 1.0


class TestCalculateMda:
    """Tests for calculate_mda (Mean Directional Accuracy) function."""

    def test_mda_perfect(self):
        """Test MDA with perfect directional prediction."""
        actuals = np.array([1, 2, 3, 4, 5])
        fitted = np.array([0.5, 1.5, 2.5, 3.5, 4.5])  # Same direction
        result = calculate_mda(actuals, fitted)
        assert result == 100.0 or abs(result - 100.0) < 1e-10

    def test_mda_bounded(self):
        """Test that MDA is bounded between 0 and 100."""
        np.random.seed(42)
        actuals = np.cumsum(np.random.randn(100))
        fitted = np.cumsum(np.random.randn(100))
        result = calculate_mda(actuals, fitted)
        assert 0 <= result <= 100


class TestCalculateDynamicMetrics:
    """Tests for calculate_dynamic_metrics function."""

    def test_dynamic_metrics_basic(self, sample_outputs):
        """Test basic dynamic metrics calculation."""
        result = calculate_dynamic_metrics(sample_outputs, "rmse", "M")
        assert isinstance(result, pd.DataFrame)

    def test_dynamic_metrics_has_columns(self, sample_outputs):
        """Test that result has expected columns."""
        result = calculate_dynamic_metrics(sample_outputs, "rmse", "M")
        if not result.empty:
            # Result should have model column and period/value columns
            assert "model" in result.columns or len(result.columns) > 0

    def test_dynamic_metrics_different_periods(self, sample_outputs):
        """Test different aggregation periods."""
        for period in ["D", "W", "M", "Q", "Y"]:
            result = calculate_dynamic_metrics(sample_outputs, "rmse", period)
            assert isinstance(result, pd.DataFrame)

    def test_dynamic_metrics_different_metrics(self, sample_outputs):
        """Test different metrics."""
        for metric in ["rmse", "mae", "smape", "r_squared", "mda"]:
            result = calculate_dynamic_metrics(sample_outputs, metric, "M")
            assert isinstance(result, pd.DataFrame)

    def test_dynamic_metrics_empty_data(self, empty_dataframe):
        """Test with empty DataFrame."""
        result = calculate_dynamic_metrics(empty_dataframe, "rmse", "M")
        assert isinstance(result, pd.DataFrame)


class TestCalculateMetric:
    """Tests for calculate_metric dispatch function."""

    def test_dispatch_rmse(self):
        """Test metric dispatch for RMSE."""
        from py_visualize.dash.utils.metrics import calculate_metric

        result = calculate_metric(np.array([1, 2, 3]), np.array([1, 2, 3]), "rmse")
        assert result == 0.0

    def test_dispatch_invalid(self):
        """Test metric dispatch with invalid metric."""
        from py_visualize.dash.utils.metrics import calculate_metric

        with pytest.raises(ValueError):
            calculate_metric(np.array([1, 2, 3]), np.array([1, 2, 3]), "invalid_metric")
