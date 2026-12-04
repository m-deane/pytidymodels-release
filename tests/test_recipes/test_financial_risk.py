"""
Tests for financial risk recipe steps

Tests cover:
- Step specification creation
- Drawdown calculation
- Hurst Exponent calculation
- Panel data support (grouped by ticker)
- NaN handling strategies
- Column validation
- Error handling
"""

import pytest
import pandas as pd
import numpy as np

from py_recipes.steps.financial_risk import StepRisk, PreparedStepRisk


class TestRiskSpec:
    """Test StepRisk specification"""

    def test_default_spec(self):
        """Test default risk specification"""
        step = StepRisk(date_col="date", close_col="close")

        assert step.date_col == "date"
        assert step.close_col == "close"
        assert step.group_col is None
        assert step.drawdown is True
        assert step.hurst is False
        assert step.hurst_window == 100
        assert step.handle_na == "keep"

    def test_spec_with_hurst(self):
        """Test spec with Hurst exponent enabled"""
        step = StepRisk(date_col="date", close_col="close", hurst=True, hurst_window=60)

        assert step.hurst is True
        assert step.hurst_window == 60

    def test_spec_with_grouping(self):
        """Test spec with panel data grouping"""
        step = StepRisk(date_col="date", close_col="close", group_col="ticker")

        assert step.group_col == "ticker"

    def test_spec_with_handle_na(self):
        """Test spec with different NaN handling strategies"""
        step_drop = StepRisk(date_col="date", close_col="close", handle_na="drop")
        assert step_drop.handle_na == "drop"

        step_fill = StepRisk(date_col="date", close_col="close", handle_na="fill_forward")
        assert step_fill.handle_na == "fill_forward"

    def test_spec_drawdown_only(self):
        """Test spec with only drawdown"""
        step = StepRisk(date_col="date", close_col="close", drawdown=True, hurst=False)

        assert step.drawdown is True
        assert step.hurst is False


class TestRiskPrep:
    """Test StepRisk prep() validation"""

    @pytest.fixture
    def simple_data(self):
        """Create simple time series data"""
        dates = pd.date_range("2020-01-01", periods=150, freq="D")
        close = np.linspace(100, 150, 150) + np.random.normal(0, 2, 150)

        return pd.DataFrame({"date": dates, "close": close})

    def test_prep_basic(self, simple_data):
        """Test basic prep() validation"""
        step = StepRisk(date_col="date", close_col="close")
        prepped = step.prep(simple_data)

        assert isinstance(prepped, PreparedStepRisk)
        assert prepped.date_col == "date"
        assert prepped.close_col == "close"

    def test_prep_validates_required_columns(self, simple_data):
        """Test that prep validates required columns exist"""
        step = StepRisk(date_col="date", close_col="missing_col")

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(simple_data)

    def test_prep_validates_handle_na_parameter(self, simple_data):
        """Test that prep validates handle_na parameter"""
        step = StepRisk(date_col="date", close_col="close", handle_na="invalid")

        with pytest.raises(ValueError, match="handle_na must be"):
            step.prep(simple_data)

    def test_prep_validates_hurst_window(self, simple_data):
        """Test that prep validates hurst_window parameter"""
        step = StepRisk(date_col="date", close_col="close", hurst=True, hurst_window=5)

        with pytest.raises(ValueError, match="hurst_window must be at least 10"):
            step.prep(simple_data)


class TestRiskBake:
    """Test StepRisk bake() transformation"""

    @pytest.fixture
    def ts_data(self):
        """Create time series data for testing"""
        np.random.seed(42)
        dates = pd.date_range("2020-01-01", periods=150, freq="D")

        # Create trending price data with some drawdowns
        t = np.arange(150)
        trend = 0.5 * t
        noise = np.random.normal(0, 2, 150)
        close = 100 + trend + noise

        # Add a drawdown period
        close[50:70] = close[50:70] - 20

        return pd.DataFrame({"date": dates, "close": close})

    @pytest.fixture
    def panel_data(self):
        """Create panel data with multiple tickers"""
        np.random.seed(456)
        dates = pd.date_range("2020-01-01", periods=100, freq="D")

        data_list = []
        for ticker in ["AAPL", "GOOGL", "MSFT"]:
            t = np.arange(100)
            close = 100 + 0.5 * t + np.random.normal(0, 2, 100)

            ticker_data = pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "close": close,
                }
            )
            data_list.append(ticker_data)

        return pd.concat(data_list, ignore_index=True)

    def test_bake_drawdown_default(self, ts_data):
        """Test baking with default drawdown"""
        step = StepRisk(date_col="date", close_col="close")
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have drawdown column (pytimetk naming convention)
        dd_cols = [
            col for col in result.columns if "drawdown" in col.lower() or "dd" in col.lower()
        ]
        assert len(dd_cols) > 0, f"No drawdown columns found. Columns: {result.columns.tolist()}"
        assert len(result) == len(ts_data)

    def test_bake_hurst(self, ts_data):
        """Test baking with Hurst exponent"""
        step = StepRisk(
            date_col="date", close_col="close", drawdown=False, hurst=True, hurst_window=50
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have Hurst column (pytimetk naming convention)
        hurst_cols = [col for col in result.columns if "hurst" in col.lower()]
        assert len(hurst_cols) > 0, f"No Hurst columns found. Columns: {result.columns.tolist()}"

    def test_bake_all_indicators(self, ts_data):
        """Test baking with all indicators enabled"""
        step = StepRisk(
            date_col="date", close_col="close", drawdown=True, hurst=True, hurst_window=50
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have both drawdown and Hurst columns
        dd_cols = [
            col for col in result.columns if "drawdown" in col.lower() or "dd" in col.lower()
        ]
        hurst_cols = [col for col in result.columns if "hurst" in col.lower()]

        assert len(dd_cols) > 0, "No drawdown columns found"
        assert len(hurst_cols) > 0, "No Hurst columns found"

    def test_bake_panel_data(self, panel_data):
        """Test baking with panel data (grouped)"""
        step = StepRisk(date_col="date", close_col="close", group_col="ticker", drawdown=True)
        prepped = step.prep(panel_data)
        result = prepped.bake(panel_data)

        # Should have drawdown columns
        dd_cols = [
            col for col in result.columns if "drawdown" in col.lower() or "dd" in col.lower()
        ]
        assert len(dd_cols) > 0

        # Check that each ticker has its own indicators
        for ticker in ["AAPL", "GOOGL", "MSFT"]:
            ticker_data = result[result["ticker"] == ticker]
            assert len(ticker_data) == 100

    def test_bake_handle_na_keep(self, ts_data):
        """Test baking with NaN handling: keep"""
        step = StepRisk(date_col="date", close_col="close", drawdown=True, handle_na="keep")
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should preserve row count
        assert len(result) == len(ts_data)

    def test_bake_handle_na_drop(self, ts_data):
        """Test baking with NaN handling: drop"""
        step = StepRisk(
            date_col="date", close_col="close", hurst=True, hurst_window=50, handle_na="drop"
        )
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Should have no NaN values
        hurst_cols = [col for col in result.columns if "hurst" in col.lower()]
        if hurst_cols:
            assert not result[hurst_cols[0]].isna().any()
        # May have fewer rows (dropped NaN rows)
        assert len(result) <= len(ts_data)

    def test_bake_preserves_original_columns(self, ts_data):
        """Test that baking preserves original columns"""
        step = StepRisk(date_col="date", close_col="close", drawdown=True)
        prepped = step.prep(ts_data)
        result = prepped.bake(ts_data)

        # Original columns should be preserved
        assert "date" in result.columns
        assert "close" in result.columns


class TestRiskHandleNaScope:
    """Regression: handle_na must only act on columns this step adds (not the whole frame)"""

    def test_handle_na_drop_ignores_unrelated_nan(self):
        """A NaN in an unrelated pre-existing column must not cause its row to be dropped"""
        n = 30
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        close = np.linspace(100, 130, n)
        data = pd.DataFrame({"date": dates, "close": close})
        data["unrelated_feature"] = 1.0
        data.loc[25, "unrelated_feature"] = np.nan  # NaN totally unrelated to drawdown

        step = StepRisk(date_col="date", close_col="close", drawdown=True, handle_na="drop")
        prepped = step.prep(data)
        result = prepped.bake(data)

        # Drawdown has no lookback window, so row 25 always has a valid value and must survive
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

        step = StepRisk(date_col="date", close_col="close", drawdown=True, handle_na="fill_forward")
        prepped = step.prep(data)
        result = prepped.bake(data)

        assert len(result) == len(data)
        assert pd.isna(result.loc[25, "unrelated_feature"])


class TestRiskErrors:
    """Test error handling"""

    def test_invalid_handle_na_during_prep(self):
        """Test invalid handle_na parameter"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepRisk(date_col="date", close_col="close", handle_na="invalid_option")

        with pytest.raises(ValueError, match="handle_na must be"):
            step.prep(data)

    def test_missing_required_column(self):
        """Test error when required column is missing"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepRisk(date_col="date", close_col="nonexistent_col")

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(data)

    def test_missing_group_column(self):
        """Test error when group column is missing"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepRisk(date_col="date", close_col="close", group_col="nonexistent")

        with pytest.raises(ValueError, match="Missing required columns"):
            step.prep(data)

    def test_invalid_hurst_window(self):
        """Test error when hurst_window is too small"""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        data = pd.DataFrame({"date": dates, "close": range(30)})

        step = StepRisk(date_col="date", close_col="close", hurst=True, hurst_window=5)

        with pytest.raises(ValueError, match="hurst_window must be at least 10"):
            step.prep(data)
