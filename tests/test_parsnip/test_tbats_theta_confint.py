"""
Tests for TBATS and Theta conf_int prediction intervals.

Verifies that type='conf_int' returns proper prediction intervals
with .pred, .pred_lower, and .pred_upper columns.
"""

import pytest
import pandas as pd
import numpy as np

pytest.importorskip("statsforecast")

from py_parsnip.models.tbats_reg import tbats_reg  # noqa: E402
from py_parsnip.models.theta_reg import theta_reg  # noqa: E402


@pytest.fixture
def ts_data():
    """Create simple time series data with weekly seasonality."""
    rng = np.random.default_rng(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(10, 20, n)
    seasonal = 3 * np.sin(2 * np.pi * np.arange(n) / 7)
    noise = rng.normal(0, 0.5, n)
    values = trend + seasonal + noise

    return pd.DataFrame({"date": dates, "sales": values})


@pytest.fixture
def forecast_data(ts_data):
    """Create future dates for forecasting."""
    last_date = ts_data["date"].iloc[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=10, freq="D")
    return pd.DataFrame({"date": future_dates})


class TestTBATSConfInt:
    """Tests for TBATS prediction intervals."""

    def test_conf_int_returns_three_columns(self, ts_data, forecast_data):
        """conf_int should return .pred, .pred_lower, .pred_upper."""
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="conf_int")

        assert ".pred" in result.columns
        assert ".pred_lower" in result.columns
        assert ".pred_upper" in result.columns
        assert len(result) == len(forecast_data)

    def test_conf_int_ordering(self, ts_data, forecast_data):
        """Lower bound should be below point forecast, upper above."""
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="conf_int")

        assert (
            result[".pred_lower"] <= result[".pred"]
        ).all(), "Lower bound should be <= point forecast"
        assert (
            result[".pred_upper"] >= result[".pred"]
        ).all(), "Upper bound should be >= point forecast"

    def test_numeric_still_works(self, ts_data, forecast_data):
        """type='numeric' should still return only .pred."""
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="numeric")

        assert ".pred" in result.columns
        assert ".pred_lower" not in result.columns
        assert ".pred_upper" not in result.columns
        assert len(result) == len(forecast_data)

    def test_conf_int_intervals_are_nondegenerate(self, ts_data, forecast_data):
        """Intervals should have positive width (not all collapsed to point)."""
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="conf_int")

        widths = result[".pred_upper"] - result[".pred_lower"]
        assert (widths > 0).any(), "At least some intervals should have positive width"


class TestThetaConfInt:
    """Tests for Theta prediction intervals."""

    def test_conf_int_returns_three_columns(self, ts_data, forecast_data):
        """conf_int should return .pred, .pred_lower, .pred_upper."""
        spec = theta_reg(seasonal_period=7)
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="conf_int")

        assert ".pred" in result.columns
        assert ".pred_lower" in result.columns
        assert ".pred_upper" in result.columns
        assert len(result) == len(forecast_data)

    def test_conf_int_ordering(self, ts_data, forecast_data):
        """Lower bound should be below point forecast, upper above."""
        spec = theta_reg(seasonal_period=7)
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="conf_int")

        assert (
            result[".pred_lower"] <= result[".pred"]
        ).all(), "Lower bound should be <= point forecast"
        assert (
            result[".pred_upper"] >= result[".pred"]
        ).all(), "Upper bound should be >= point forecast"

    def test_numeric_still_works(self, ts_data, forecast_data):
        """type='numeric' should still return only .pred."""
        spec = theta_reg(seasonal_period=7)
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="numeric")

        assert ".pred" in result.columns
        assert ".pred_lower" not in result.columns
        assert ".pred_upper" not in result.columns
        assert len(result) == len(forecast_data)

    def test_conf_int_intervals_are_nondegenerate(self, ts_data, forecast_data):
        """Intervals should have positive width (not all collapsed to point)."""
        spec = theta_reg(seasonal_period=7)
        fit = spec.fit(ts_data, formula="sales ~ date")
        result = fit.predict(forecast_data, type="conf_int")

        widths = result[".pred_upper"] - result[".pred_lower"]
        assert (widths > 0).any(), "At least some intervals should have positive width"
