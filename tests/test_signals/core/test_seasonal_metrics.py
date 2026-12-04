"""
Tests for DivergencePanel.seasonal_metrics() method.

Covers:
- freq='month' aggregation
- freq='quarter' aggregation
- freq='season' aggregation
- Invalid freq raises ConfigurationError
- Invalid value_col raises ConfigurationError
- Output shape and column names
"""

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.exceptions import ConfigurationError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_panel(
    n_dates: int = 120,
    horizons: list[int] | None = None,
    seed: int = 42,
) -> DivergencePanel:
    """Build a synthetic DivergencePanel spanning a full year of target periods."""
    if horizons is None:
        horizons = [1, 3, 6]
    np.random.seed(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = 50.0 + np.random.randn() * 3
            fw = fv + np.random.randn() * 1.5
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


@pytest.fixture
def panel() -> DivergencePanel:
    return _make_panel()


# ---------------------------------------------------------------------------
# seasonal_metrics tests
# ---------------------------------------------------------------------------


class TestSeasonalMetricsMonth:
    """Tests for freq='month'."""

    def test_returns_dataframe(self, panel):
        result = panel.seasonal_metrics(freq="month")
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, panel):
        result = panel.seasonal_metrics(freq="month")
        expected_cols = {"period", "mean", "std", "median", "min", "max", "count"}
        assert set(result.columns) == expected_cols

    def test_periods_are_integers_1_to_12(self, panel):
        result = panel.seasonal_metrics(freq="month")
        periods = result["period"].tolist()
        # All should be ints in [1, 12]
        for p in periods:
            assert 1 <= p <= 12

    def test_periods_are_sorted(self, panel):
        result = panel.seasonal_metrics(freq="month")
        periods = result["period"].tolist()
        assert periods == sorted(periods)

    def test_count_is_positive(self, panel):
        result = panel.seasonal_metrics(freq="month")
        assert (result["count"] > 0).all()

    def test_mean_between_min_and_max(self, panel):
        result = panel.seasonal_metrics(freq="month")
        assert (result["mean"] >= result["min"]).all()
        assert (result["mean"] <= result["max"]).all()

    def test_custom_value_col(self, panel):
        # Use fundamental_value as value_col
        result = panel.seasonal_metrics(freq="month", value_col="fundamental_value")
        assert "mean" in result.columns
        assert (result["count"] > 0).all()


class TestSeasonalMetricsQuarter:
    """Tests for freq='quarter'."""

    def test_returns_dataframe(self, panel):
        result = panel.seasonal_metrics(freq="quarter")
        assert isinstance(result, pd.DataFrame)

    def test_periods_are_quarters(self, panel):
        result = panel.seasonal_metrics(freq="quarter")
        periods = result["period"].tolist()
        for p in periods:
            assert p in [1, 2, 3, 4]

    def test_has_required_columns(self, panel):
        result = panel.seasonal_metrics(freq="quarter")
        expected_cols = {"period", "mean", "std", "median", "min", "max", "count"}
        assert set(result.columns) == expected_cols

    def test_periods_are_sorted(self, panel):
        result = panel.seasonal_metrics(freq="quarter")
        periods = result["period"].tolist()
        assert periods == sorted(periods)


class TestSeasonalMetricsSeason:
    """Tests for freq='season'."""

    def test_returns_dataframe(self, panel):
        result = panel.seasonal_metrics(freq="season")
        assert isinstance(result, pd.DataFrame)

    def test_periods_are_season_names(self, panel):
        result = panel.seasonal_metrics(freq="season")
        valid_seasons = {"Winter", "Spring", "Summer", "Fall"}
        for p in result["period"]:
            assert p in valid_seasons

    def test_season_order(self, panel):
        result = panel.seasonal_metrics(freq="season")
        # Seasons should be ordered: Winter, Spring, Summer, Fall
        periods = result["period"].tolist()
        season_order = ["Winter", "Spring", "Summer", "Fall"]
        # Filter to only seasons present
        expected = [s for s in season_order if s in periods]
        assert periods == expected

    def test_has_required_columns(self, panel):
        result = panel.seasonal_metrics(freq="season")
        expected_cols = {"period", "mean", "std", "median", "min", "max", "count"}
        assert set(result.columns) == expected_cols


class TestSeasonalMetricsErrors:
    """Tests for error conditions."""

    def test_invalid_freq_raises(self, panel):
        with pytest.raises(ConfigurationError, match="Invalid freq"):
            panel.seasonal_metrics(freq="week")

    def test_invalid_freq_raises_daily(self, panel):
        with pytest.raises(ConfigurationError, match="Invalid freq"):
            panel.seasonal_metrics(freq="daily")

    def test_invalid_value_col_raises(self, panel):
        with pytest.raises(ConfigurationError, match="not found in panel"):
            panel.seasonal_metrics(value_col="nonexistent_column")
