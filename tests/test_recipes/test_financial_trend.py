"""
Tests for financial trend recipe steps

Tests cover:
- Step specification creation
- ADX calculation
- Panel data support (grouped by ticker)
- NaN handling strategies
- Column validation
- Error handling
"""

import pytest
import pandas as pd
import numpy as np

from py_recipes.steps.financial_trend import StepTrend, PreparedStepTrend


class TestTrendSpec:
    """Test StepTrend specification"""

    def test_default_spec(self):
        """Test default trend specification"""
        step = StepTrend(date_col="date", close_col="close", high_col="high", low_col="low")

        assert step.date_col == "date"
        assert step.close_col == "close"
        assert step.high_col == "high"
        assert step.low_col == "low"
        assert step.group_col is None
        assert step.adx is True
        assert step.adx_periods == [14]
        assert step.handle_na == "keep"

    def test_spec_with_adx_single_period(self):
        """Test spec with single ADX period"""
        step = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", adx_periods=21
        )

        assert step.adx_periods == 21  # Will be converted to list in prep

    def test_spec_with_adx_multiple_periods(self):
        """Test spec with multiple ADX periods"""
        step = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            adx_periods=[7, 14, 21],
        )

        assert step.adx_periods == [7, 14, 21]

    def test_spec_with_grouping(self):
        """Test spec with panel data grouping"""
        step = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", group_col="ticker"
        )

        assert step.group_col == "ticker"

    def test_spec_with_handle_na(self):
        """Test spec with different NaN handling strategies"""
        step_drop = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", handle_na="drop"
        )
        assert step_drop.handle_na == "drop"

        step_fill = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            handle_na="fill_forward",
        )
        assert step_fill.handle_na == "fill_forward"


class TestTrendPrep:
    """Test StepTrend prep() validation"""

    @pytest.fixture
    def ohlc_data(self):
        """Create OHLC data"""
        dates = pd.date_range("2020-01-01", periods=50, freq="D")
        close = np.linspace(100, 150, 50)
        high = close + np.random.uniform(1, 5, 50)
        low = close - np.random.uniform(1, 5, 50)
        open_price = close + np.random.uniform(-2, 2, 50)

        return pd.DataFrame(
            {
                "date": dates,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
            }
        )

    def test_prep_basic(self, ohlc_data):
        """Test basic prep() validation"""
        step = StepTrend(date_col="date", close_col="close", high_col="high", low_col="low")
        prepped = step.prep(ohlc_data)

        assert isinstance(prepped, PreparedStepTrend)
        assert prepped.date_col == "date"
        assert prepped.close_col == "close"

    def test_prep_converts_single_period_to_list(self, ohlc_data):
        """Test that prep converts single ADX period to list"""
        step = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", adx_periods=21
        )
        prepped = step.prep(ohlc_data)

        assert prepped.adx_periods == [21]

    def test_prep_preserves_multiple_periods(self, ohlc_data):
        """Test that prep preserves multiple ADX periods"""
        step = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            adx_periods=[7, 14, 21],
        )
        prepped = step.prep(ohlc_data)

        assert prepped.adx_periods == [7, 14, 21]

    def test_prep_validates_required_columns(self, ohlc_data):
        """Test that prep validates required columns exist"""
        step = StepTrend(date_col="date", close_col="missing_col", high_col="high", low_col="low")

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(ohlc_data)

    def test_prep_validates_handle_na_parameter(self, ohlc_data):
        """Test that prep validates handle_na parameter"""
        step = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", handle_na="invalid"
        )

        with pytest.raises(ValueError, match="handle_na must be"):
            step.prep(ohlc_data)


class TestTrendBake:
    """Test StepTrend bake() transformation"""

    @pytest.fixture
    def ohlc_data(self):
        """Create OHLC data"""
        np.random.seed(123)
        dates = pd.date_range("2020-01-01", periods=100, freq="D")

        t = np.arange(100)
        close = 100 + 0.5 * t + np.random.normal(0, 2, 100)
        high = close + np.random.uniform(1, 3, 100)
        low = close - np.random.uniform(1, 3, 100)
        open_price = close + np.random.uniform(-1, 1, 100)

        return pd.DataFrame(
            {
                "date": dates,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
            }
        )

    @pytest.fixture
    def panel_data(self):
        """Create panel data with multiple tickers"""
        np.random.seed(456)
        dates = pd.date_range("2020-01-01", periods=50, freq="D")

        data_list = []
        for ticker in ["AAPL", "GOOGL", "MSFT"]:
            t = np.arange(50)
            close = 100 + 0.5 * t + np.random.normal(0, 2, 50)
            high = close + np.random.uniform(1, 3, 50)
            low = close - np.random.uniform(1, 3, 50)

            ticker_data = pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "high": high,
                    "low": low,
                    "close": close,
                }
            )
            data_list.append(ticker_data)

        return pd.concat(data_list, ignore_index=True)

    def test_bake_adx_default(self, ohlc_data):
        """Test baking with default ADX"""
        step = StepTrend(date_col="date", close_col="close", high_col="high", low_col="low")
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Should have ADX column (pytimetk naming convention)
        adx_cols = [col for col in result.columns if "adx" in col.lower()]
        assert len(adx_cols) > 0, f"No ADX columns found. Columns: {result.columns.tolist()}"
        assert len(result) == len(ohlc_data)

    def test_bake_adx_multiple_periods(self, ohlc_data):
        """Test baking with multiple ADX periods"""
        step = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            adx_periods=[7, 14, 21],
        )
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Should have ADX columns for each period
        adx_cols = [col for col in result.columns if "adx" in col.lower()]
        assert (
            len(adx_cols) >= 3
        ), f"Expected 3+ ADX columns, got {len(adx_cols)}. Columns: {adx_cols}"

    def test_bake_panel_data(self, panel_data):
        """Test baking with panel data (grouped)"""
        step = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", group_col="ticker"
        )
        prepped = step.prep(panel_data)
        result = prepped.bake(panel_data)

        # Should have ADX columns
        adx_cols = [col for col in result.columns if "adx" in col.lower()]
        assert len(adx_cols) > 0

        # Check that each ticker has its own indicators
        for ticker in ["AAPL", "GOOGL", "MSFT"]:
            ticker_data = result[result["ticker"] == ticker]
            assert len(ticker_data) == 50

    def test_bake_handle_na_keep(self, ohlc_data):
        """Test baking with NaN handling: keep"""
        step = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", handle_na="keep"
        )
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Should have NaN values in early rows (lookback)
        adx_cols = [col for col in result.columns if "adx" in col.lower()]
        if adx_cols:
            assert result[adx_cols[0]].isna().any()
        assert len(result) == len(ohlc_data)

    def test_bake_handle_na_drop(self, ohlc_data):
        """Test baking with NaN handling: drop"""
        step = StepTrend(
            date_col="date", close_col="close", high_col="high", low_col="low", handle_na="drop"
        )
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Should have no NaN values
        adx_cols = [col for col in result.columns if "adx" in col.lower()]
        if adx_cols:
            assert not result[adx_cols[0]].isna().any()
        # Should have fewer rows (dropped NaN rows)
        assert len(result) < len(ohlc_data)

    def test_bake_preserves_original_columns(self, ohlc_data):
        """Test that baking preserves original columns"""
        step = StepTrend(date_col="date", close_col="close", high_col="high", low_col="low")
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Original columns should be preserved
        assert "date" in result.columns
        assert "close" in result.columns
        assert "high" in result.columns
        assert "low" in result.columns


class TestTrendHandleNaScope:
    """Regression: handle_na must only act on columns this step adds (not the whole frame)"""

    def test_handle_na_drop_ignores_unrelated_nan(self):
        """A NaN in an unrelated pre-existing column must not cause its row to be dropped"""
        n = 50
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        close = np.linspace(100, 150, n)
        high = close + 2
        low = close - 2
        data = pd.DataFrame({"date": dates, "close": close, "high": high, "low": low})
        data["unrelated_feature"] = 1.0
        data.loc[45, "unrelated_feature"] = np.nan  # NaN totally unrelated to ADX

        step = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            adx_periods=[14],
            handle_na="drop",
        )
        prepped = step.prep(data)
        result = prepped.bake(data)

        # Row 45 is well past the 14-period ADX lookback, so it must survive
        assert 45 in result.index
        assert pd.isna(result.loc[45, "unrelated_feature"])

    def test_handle_na_fill_forward_ignores_unrelated_nan(self):
        """fill_forward must only fill columns this step added, not unrelated columns"""
        n = 50
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        close = np.linspace(100, 150, n)
        high = close + 2
        low = close - 2
        data = pd.DataFrame({"date": dates, "close": close, "high": high, "low": low})
        data["unrelated_feature"] = np.arange(n, dtype=float)
        data.loc[45, "unrelated_feature"] = np.nan

        step = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            adx_periods=[14],
            handle_na="fill_forward",
        )
        prepped = step.prep(data)
        result = prepped.bake(data)

        assert len(result) == len(data)
        assert pd.isna(result.loc[45, "unrelated_feature"])


class TestTrendErrors:
    """Test error handling"""

    def test_invalid_handle_na_during_prep(self):
        """Test invalid handle_na parameter"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame(
            {"date": dates, "close": range(30), "high": range(30), "low": range(30)}
        )

        step = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            handle_na="invalid_option",
        )

        with pytest.raises(ValueError, match="handle_na must be"):
            step.prep(data)

    def test_missing_required_column(self):
        """Test error when required column is missing"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame(
            {"date": dates, "close": range(30), "high": range(30), "low": range(30)}
        )

        step = StepTrend(
            date_col="date", close_col="nonexistent_col", high_col="high", low_col="low"
        )

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(data)

    def test_missing_group_column(self):
        """Test error when group column is missing"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame(
            {"date": dates, "close": range(30), "high": range(30), "low": range(30)}
        )

        step = StepTrend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            group_col="nonexistent",
        )

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(data)
