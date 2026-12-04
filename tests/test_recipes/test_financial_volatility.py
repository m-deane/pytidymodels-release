"""
Tests for financial volatility recipe steps

Tests cover:
- Step specification creation
- Bollinger Bands calculation
- ATR calculation (requires OHLC data)
- Panel data support (grouped by ticker)
- NaN handling strategies
- Column validation
- Error handling
"""

import pytest
import pandas as pd
import numpy as np

from py_recipes.steps.financial_volatility import StepVolatility, PreparedStepVolatility


class TestVolatilitySpec:
    """Test StepVolatility specification"""

    def test_default_spec(self):
        """Test default volatility specification"""
        step = StepVolatility(date_col="date", close_col="close")

        assert step.date_col == "date"
        assert step.close_col == "close"
        assert step.high_col is None
        assert step.low_col is None
        assert step.group_col is None
        assert step.atr is False
        assert step.atr_periods == [14]
        assert step.bbands is True
        assert step.bbands_period == 20
        assert step.bbands_std == 2.0
        assert step.handle_na == "keep"

    def test_spec_with_atr_single_period(self):
        """Test spec with single ATR period"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            atr=True,
            atr_periods=21,
        )

        assert step.atr is True
        assert step.atr_periods == 21  # Will be converted to list in prep

    def test_spec_with_atr_multiple_periods(self):
        """Test spec with multiple ATR periods"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            atr=True,
            atr_periods=[7, 14, 21],
        )

        assert step.atr_periods == [7, 14, 21]

    def test_spec_with_custom_bbands(self):
        """Test spec with custom Bollinger Bands parameters"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            bbands_period=30,
            bbands_std=2.5,
        )

        assert step.bbands_period == 30
        assert step.bbands_std == 2.5

    def test_spec_with_grouping(self):
        """Test spec with panel data grouping"""
        step = StepVolatility(date_col="date", close_col="close", group_col="ticker")

        assert step.group_col == "ticker"

    def test_spec_with_handle_na(self):
        """Test spec with different NaN handling strategies"""
        step_drop = StepVolatility(date_col="date", close_col="close", handle_na="drop")
        assert step_drop.handle_na == "drop"

        step_fill = StepVolatility(date_col="date", close_col="close", handle_na="fill_forward")
        assert step_fill.handle_na == "fill_forward"


class TestVolatilityPrep:
    """Test StepVolatility prep() validation"""

    @pytest.fixture
    def simple_data(self):
        """Create simple time series data"""
        dates = pd.date_range("2020-01-01", periods=50, freq="D")
        close = np.linspace(100, 150, 50) + np.random.normal(0, 2, 50)

        return pd.DataFrame({"date": dates, "close": close})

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

    def test_prep_basic(self, simple_data):
        """Test basic prep() validation"""
        step = StepVolatility(date_col="date", close_col="close")
        prepped = step.prep(simple_data)

        assert isinstance(prepped, PreparedStepVolatility)
        assert prepped.date_col == "date"
        assert prepped.close_col == "close"

    def test_prep_converts_single_period_to_list(self, ohlc_data):
        """Test that prep converts single ATR period to list"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            atr=True,
            atr_periods=21,
        )
        prepped = step.prep(ohlc_data)

        assert prepped.atr_periods == [21]

    def test_prep_preserves_multiple_periods(self, ohlc_data):
        """Test that prep preserves multiple ATR periods"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            atr=True,
            atr_periods=[7, 14, 21],
        )
        prepped = step.prep(ohlc_data)

        assert prepped.atr_periods == [7, 14, 21]

    def test_prep_validates_required_columns(self, simple_data):
        """Test that prep validates required columns exist"""
        step = StepVolatility(date_col="date", close_col="missing_col")

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(simple_data)

    def test_prep_validates_atr_columns(self, simple_data):
        """Test that prep validates ATR columns when enabled"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            atr=True,
            # Missing high_col and low_col
        )

        with pytest.raises(ValueError, match="ATR requires high_col and low_col"):
            step.prep(simple_data)

    def test_prep_validates_handle_na_parameter(self, simple_data):
        """Test that prep validates handle_na parameter"""
        step = StepVolatility(date_col="date", close_col="close", handle_na="invalid")

        with pytest.raises(ValueError, match="handle_na must be"):
            step.prep(simple_data)


class TestVolatilityBake:
    """Test StepVolatility bake() transformation"""

    @pytest.fixture
    def ts_data(self):
        """Create time series data for testing"""
        np.random.seed(42)
        dates = pd.date_range("2020-01-01", periods=100, freq="D")

        # Create trending price data
        t = np.arange(100)
        trend = 0.5 * t
        noise = np.random.normal(0, 2, 100)
        close = 100 + trend + noise

        return pd.DataFrame({"date": dates, "close": close})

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

            ticker_data = pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "close": close,
                }
            )
            data_list.append(ticker_data)

        return pd.concat(data_list, ignore_index=True)

    def test_bake_bbands_default(self, ts_data):
        """Test baking with default Bollinger Bands"""
        step = StepVolatility(date_col="date", close_col="close")
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have Bollinger Band columns (pytimetk naming convention)
        bbands_cols = [
            col for col in result.columns if "bbands" in col.lower() or "bband" in col.lower()
        ]
        assert (
            len(bbands_cols) > 0
        ), f"No Bollinger Band columns found. Columns: {result.columns.tolist()}"
        assert len(result) == len(ts_data)

    def test_bake_bbands_custom_params(self, ts_data):
        """Test baking with custom Bollinger Bands parameters"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            bbands_period=30,
            bbands_std=2.5,
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have Bollinger Band columns with custom parameters
        bbands_cols = [
            col for col in result.columns if "bbands" in col.lower() or "bband" in col.lower()
        ]
        assert len(bbands_cols) > 0

    def test_bake_atr(self, ohlc_data):
        """Test baking with ATR"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            atr=True,
            atr_periods=[14],
            bbands=False,
        )
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Should have ATR column
        atr_cols = [col for col in result.columns if "atr" in col.lower()]
        assert len(atr_cols) > 0, f"No ATR columns found. Columns: {result.columns.tolist()}"

    def test_bake_atr_multiple_periods(self, ohlc_data):
        """Test baking with multiple ATR periods"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            atr=True,
            atr_periods=[7, 14, 21],
            bbands=False,
        )
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Should have ATR columns for each period
        atr_cols = [col for col in result.columns if "atr" in col.lower()]
        assert (
            len(atr_cols) >= 3
        ), f"Expected 3+ ATR columns, got {len(atr_cols)}. Columns: {atr_cols}"

    def test_bake_all_indicators(self, ohlc_data):
        """Test baking with all indicators enabled"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            atr=True,
            atr_periods=[14],
            bbands=True,
        )
        prepped = step.prep(ohlc_data)
        result = prepped.bake(ohlc_data)

        # Should have both ATR and Bollinger Band columns
        atr_cols = [col for col in result.columns if "atr" in col.lower()]
        bbands_cols = [
            col for col in result.columns if "bbands" in col.lower() or "bband" in col.lower()
        ]

        assert len(atr_cols) > 0, "No ATR columns found"
        assert len(bbands_cols) > 0, "No Bollinger Band columns found"

    def test_bake_panel_data(self, panel_data):
        """Test baking with panel data (grouped)"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            group_col="ticker",
            bbands=True,
        )
        prepped = step.prep(panel_data)
        result = prepped.bake(panel_data)

        # Should have Bollinger Band columns
        bbands_cols = [
            col for col in result.columns if "bbands" in col.lower() or "bband" in col.lower()
        ]
        assert len(bbands_cols) > 0

        # Check that each ticker has its own indicators
        for ticker in ["AAPL", "GOOGL", "MSFT"]:
            ticker_data = result[result["ticker"] == ticker]
            assert len(ticker_data) == 50

    def test_bake_handle_na_keep(self, ts_data):
        """Test baking with NaN handling: keep"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            bbands=True,
            handle_na="keep",
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have NaN values in early rows (lookback)
        bbands_cols = [
            col for col in result.columns if "bbands" in col.lower() or "bband" in col.lower()
        ]
        if bbands_cols:
            assert result[bbands_cols[0]].isna().any()
        assert len(result) == len(ts_data)

    def test_bake_handle_na_drop(self, ts_data):
        """Test baking with NaN handling: drop"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            bbands=True,
            handle_na="drop",
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have no NaN values
        bbands_cols = [
            col for col in result.columns if "bbands" in col.lower() or "bband" in col.lower()
        ]
        if bbands_cols:
            assert not result[bbands_cols[0]].isna().any()
        # Should have fewer rows (dropped NaN rows)
        assert len(result) < len(ts_data)

    def test_bake_handle_na_fill_forward(self, ts_data):
        """Test baking with NaN handling: fill_forward"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            bbands=True,
            handle_na="fill_forward",
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should preserve row count
        assert len(result) == len(ts_data)

    def test_bake_preserves_original_columns(self, ts_data):
        """Test that baking preserves original columns"""
        step = StepVolatility(
            date_col="date",
            close_col="close",
            bbands=True,
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Original columns should be preserved
        assert "date" in result.columns
        assert "close" in result.columns


class TestVolatilityHandleNaScope:
    """Regression: handle_na must only act on columns this step adds (not the whole frame)"""

    def test_handle_na_drop_ignores_unrelated_nan(self):
        """A NaN in an unrelated pre-existing column must not cause its row to be dropped"""
        n = 30
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        close = np.linspace(100, 130, n)
        data = pd.DataFrame({"date": dates, "close": close})
        data["unrelated_feature"] = 1.0
        data.loc[25, "unrelated_feature"] = np.nan  # NaN totally unrelated to Bollinger Bands

        step = StepVolatility(
            date_col="date", close_col="close", bbands=True, bbands_period=5, handle_na="drop"
        )
        prepped = step.prep(data)
        result = prepped.bake(data)

        # Row 25 is well past the 5-period Bollinger Bands lookback, so it must survive
        assert 25 in result.index
        assert pd.isna(result.loc[25, "unrelated_feature"])

    def test_handle_na_fill_forward_ignores_unrelated_nan(self):
        """fill_forward must only fill columns this step added, not unrelated columns"""
        n = 30
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        close = np.linspace(100, 130, n)
        data = pd.DataFrame({"date": dates, "close": close})
        data["unrelated_feature"] = np.arange(n, dtype=float)
        data.loc[25, "unrelated_feature"] = np.nan

        step = StepVolatility(
            date_col="date",
            close_col="close",
            bbands=True,
            bbands_period=5,
            handle_na="fill_forward",
        )
        prepped = step.prep(data)
        result = prepped.bake(data)

        assert len(result) == len(data)
        assert pd.isna(result.loc[25, "unrelated_feature"])


class TestVolatilityErrors:
    """Test error handling"""

    def test_invalid_handle_na_during_prep(self):
        """Test invalid handle_na parameter"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepVolatility(date_col="date", close_col="close", handle_na="invalid_option")

        with pytest.raises(ValueError, match="handle_na must be"):
            step.prep(data)

    def test_missing_atr_columns(self):
        """Test error when ATR enabled but high/low missing"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepVolatility(
            date_col="date",
            close_col="close",
            atr=True,
            # Missing high_col and low_col parameters
        )

        with pytest.raises(ValueError, match="ATR requires"):
            step.prep(data)

    def test_missing_required_column(self):
        """Test error when required column is missing"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepVolatility(date_col="date", close_col="nonexistent_col")

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(data)

    def test_missing_group_column(self):
        """Test error when group column is missing"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepVolatility(date_col="date", close_col="close", group_col="nonexistent")

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(data)
