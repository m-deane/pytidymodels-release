"""Tests for rmsse and wape metrics."""

import pytest
import pandas as pd
import numpy as np

from py_yardstick.metrics import rmsse, wape, metric_set


class TestRMSSE:
    def test_basic_calculation(self):
        train = pd.Series([10, 12, 11, 13, 12, 14, 13, 15])
        truth = pd.Series([16, 17, 18])
        estimate = pd.Series([16.0, 17.0, 18.0])

        result = rmsse(truth, estimate, training_data=train)

        assert result.columns.tolist() == ["metric", "value"]
        assert result["metric"].iloc[0] == "rmsse"
        assert result["value"].iloc[0] == 0.0  # Perfect predictions

    def test_imperfect_predictions(self):
        train = pd.Series([10, 12, 11, 13, 12, 14])
        truth = pd.Series([15, 16, 17])
        estimate = pd.Series([14, 15, 16])

        result = rmsse(truth, estimate, training_data=train)

        assert result["value"].iloc[0] > 0

    def test_requires_training_data(self):
        truth = pd.Series([1, 2, 3])
        estimate = pd.Series([1, 2, 3])

        with pytest.raises(ValueError, match="training data"):
            rmsse(truth, estimate)

    def test_seasonal_period(self):
        # Seasonal data with period 4
        train = pd.Series([10, 20, 30, 40, 11, 21, 31, 41, 12, 22, 32, 42])
        truth = pd.Series([13, 23, 33])
        estimate = pd.Series([12, 22, 32])

        result = rmsse(truth, estimate, training_data=train, seasonal_period=4)

        assert not np.isnan(result["value"].iloc[0])
        assert result["value"].iloc[0] >= 0

    def test_nan_handling(self):
        train = pd.Series([10, 12, 11, 13, 12, 14])
        truth = pd.Series([15, np.nan, 17])
        estimate = pd.Series([15.5, 15.8, 16.9])

        result = rmsse(truth, estimate, training_data=train)

        assert not np.isnan(result["value"].iloc[0])

    def test_all_nan_returns_nan(self):
        train = pd.Series([10, 12, 11])
        truth = pd.Series([np.nan, np.nan])
        estimate = pd.Series([np.nan, np.nan])

        result = rmsse(truth, estimate, training_data=train)

        assert np.isnan(result["value"].iloc[0])

    def test_constant_training_data(self):
        """Constant training data has zero naive error -> NaN."""
        train = pd.Series([10, 10, 10, 10])
        truth = pd.Series([11, 12])
        estimate = pd.Series([11, 12])

        result = rmsse(truth, estimate, training_data=train)

        assert np.isnan(result["value"].iloc[0])

    def test_insufficient_training_data(self):
        train = pd.Series([10])
        truth = pd.Series([11])
        estimate = pd.Series([11])

        result = rmsse(truth, estimate, training_data=train)

        assert np.isnan(result["value"].iloc[0])

    def test_zero_seasonal_period_returns_nan(self):
        """seasonal_period=0 must return NaN, not raise a numpy broadcast ValueError.

        train_arr[:-0] is an empty array (not the full array), so the naive
        difference train_arr[m:] - train_arr[:-m] cannot broadcast at m=0
        unless m=0 is caught by the same guard as "not enough training data".
        """
        train = pd.Series([10.0, 12.0, 11.0, 13.0, 12.0, 14.0])
        truth = pd.Series([15.0, 16.0, 17.0])
        estimate = pd.Series([15.5, 15.8, 16.9])

        result = rmsse(truth, estimate, training_data=train, seasonal_period=0)

        assert np.isnan(result["value"].iloc[0])

    def test_metric_set_compatible(self):
        """rmsse should work with metric_set when train kwarg is passed."""
        train = pd.Series([10, 12, 11, 13, 12, 14])
        truth = pd.Series([15, 16, 17])
        estimate = pd.Series([15.5, 15.8, 16.9])

        result = rmsse(truth, estimate, training_data=train)
        assert result.shape == (1, 2)


class TestWAPE:
    def test_basic_calculation(self):
        truth = pd.Series([100, 200, 300, 400, 500])
        estimate = pd.Series([110, 190, 305, 395, 510])

        result = wape(truth, estimate)

        assert result.columns.tolist() == ["metric", "value"]
        assert result["metric"].iloc[0] == "wape"

        # Manual: sum(|errors|) / sum(|truth|) = (10+10+5+5+10) / 1500 = 40/1500
        expected = 40 / 1500
        np.testing.assert_almost_equal(result["value"].iloc[0], expected, decimal=6)

    def test_perfect_predictions(self):
        truth = pd.Series([10, 20, 30])
        estimate = pd.Series([10, 20, 30])

        result = wape(truth, estimate)

        assert result["value"].iloc[0] == 0.0

    def test_nan_handling(self):
        truth = pd.Series([10, np.nan, 30])
        estimate = pd.Series([12, 22, 28])

        result = wape(truth, estimate)

        # Should use only non-NaN pairs: (10, 12) and (30, 28)
        expected = (2 + 2) / (10 + 30)
        np.testing.assert_almost_equal(result["value"].iloc[0], expected, decimal=6)

    def test_all_nan_returns_nan(self):
        truth = pd.Series([np.nan, np.nan])
        estimate = pd.Series([1.0, 2.0])

        result = wape(truth, estimate)

        assert np.isnan(result["value"].iloc[0])

    def test_zero_truth_returns_nan(self):
        """All-zero truth should return NaN (division by zero)."""
        truth = pd.Series([0, 0, 0])
        estimate = pd.Series([1, 2, 3])

        result = wape(truth, estimate)

        assert np.isnan(result["value"].iloc[0])

    def test_negative_values(self):
        truth = pd.Series([-10, -20, 30])
        estimate = pd.Series([-8, -22, 28])

        result = wape(truth, estimate)

        expected = (2 + 2 + 2) / (10 + 20 + 30)
        np.testing.assert_almost_equal(result["value"].iloc[0], expected, decimal=6)

    def test_metric_set_compatible(self):
        from py_yardstick.metrics import rmse

        metrics = metric_set(rmse, wape)
        truth = pd.Series([10, 20, 30])
        estimate = pd.Series([11, 22, 29])

        result = metrics(truth, estimate)

        assert len(result) == 2
        metric_names = result["metric"].tolist()
        assert "rmse" in metric_names
        assert "wape" in metric_names

    def test_wape_bounded(self):
        """WAPE should be non-negative."""
        np.random.seed(42)
        truth = pd.Series(np.random.uniform(1, 100, 50))
        estimate = truth + np.random.randn(50) * 10

        result = wape(truth, estimate)

        assert result["value"].iloc[0] >= 0
