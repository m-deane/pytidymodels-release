"""
Tests for plot_forecast() with conformal prediction intervals.
"""

import pytest
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from py_visualize.forecast import plot_forecast, _detect_conformal_alphas


class TestDetectConformalAlphas:
    """Test the _detect_conformal_alphas helper function."""

    def test_detect_single_alpha(self):
        """Test detection of single alpha conformal columns."""
        data = pd.DataFrame(
            {
                ".pred": np.random.randn(10),
                ".pred_lower": np.random.randn(10),
                ".pred_upper": np.random.randn(10),
                ".conf_method": ["split"] * 10,
                ".conf_alpha": [0.05] * 10,
                ".conf_coverage": [0.95] * 10,
            }
        )

        result = _detect_conformal_alphas(data)

        assert len(result) == 1
        assert result[0]["lower_col"] == ".pred_lower"
        assert result[0]["upper_col"] == ".pred_upper"
        assert result[0]["coverage"] == 0.95
        assert result[0]["label"] == "95%"

    def test_detect_multiple_alphas(self):
        """Test detection of multiple alpha conformal columns."""
        data = pd.DataFrame(
            {
                ".pred": np.random.randn(10),
                ".pred_lower_95": np.random.randn(10),
                ".pred_upper_95": np.random.randn(10),
                ".pred_lower_90": np.random.randn(10),
                ".pred_upper_90": np.random.randn(10),
                ".pred_lower_80": np.random.randn(10),
                ".pred_upper_80": np.random.randn(10),
                ".conf_method": ["split"] * 10,
            }
        )

        result = _detect_conformal_alphas(data)

        assert len(result) == 3
        # Should be sorted by coverage (highest first)
        assert result[0]["coverage"] == 0.95
        assert result[1]["coverage"] == 0.90
        assert result[2]["coverage"] == 0.80
        assert result[0]["label"] == "95%"
        assert result[1]["label"] == "90%"
        assert result[2]["label"] == "80%"

    def test_detect_no_conformal(self):
        """Test when no conformal columns present."""
        data = pd.DataFrame(
            {
                ".pred": np.random.randn(10),
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
            }
        )

        result = _detect_conformal_alphas(data)

        assert len(result) == 0

    def test_detect_single_alpha_no_metadata(self):
        """Test single alpha without .conf_coverage or .conf_alpha."""
        data = pd.DataFrame(
            {
                ".pred": np.random.randn(10),
                ".pred_lower": np.random.randn(10),
                ".pred_upper": np.random.randn(10),
                ".conf_method": ["split"] * 10,
            }
        )

        result = _detect_conformal_alphas(data)

        assert len(result) == 1
        assert result[0]["coverage"] == 0.95  # Default
        assert result[0]["label"] == "95%"

    def test_detect_single_alpha_from_alpha(self):
        """Test coverage derived from .conf_alpha."""
        data = pd.DataFrame(
            {
                ".pred": np.random.randn(10),
                ".pred_lower": np.random.randn(10),
                ".pred_upper": np.random.randn(10),
                ".conf_method": ["split"] * 10,
                ".conf_alpha": [0.1] * 10,  # 90% coverage
            }
        )

        result = _detect_conformal_alphas(data)

        assert len(result) == 1
        assert result[0]["coverage"] == 0.9
        assert result[0]["label"] == "90%"


class TestPlotForecastConformal:
    """Test plot_forecast() with conformal intervals."""

    @pytest.fixture
    def mock_fit_single_alpha(self):
        """Create mock fitted model with single alpha conformal intervals."""

        class MockFit:
            def extract_outputs(self):
                dates = pd.date_range("2020-01-01", periods=20)
                outputs = pd.DataFrame(
                    {
                        "date": dates,
                        "model": ["linear_reg"] * 20,
                        "model_group_name": ["global"] * 20,
                        "group": ["global"] * 20,
                        "split": ["train"] * 15 + ["test"] * 5,
                        "actuals": np.random.randn(20),
                        "fitted": np.random.randn(20),
                        "residuals": np.random.randn(20),
                    }
                )
                # Add conformal intervals to test split only
                outputs.loc[outputs["split"] == "test", ".pred_lower"] = (
                    outputs.loc[outputs["split"] == "test", "fitted"] - 1.5
                )
                outputs.loc[outputs["split"] == "test", ".pred_upper"] = (
                    outputs.loc[outputs["split"] == "test", "fitted"] + 1.5
                )
                outputs.loc[outputs["split"] == "test", ".conf_method"] = "split"
                outputs.loc[outputs["split"] == "test", ".conf_coverage"] = 0.95

                return outputs, None, None

        return MockFit()

    @pytest.fixture
    def mock_fit_multiple_alphas(self):
        """Create mock fitted model with multiple alpha conformal intervals."""

        class MockFit:
            def extract_outputs(self):
                dates = pd.date_range("2020-01-01", periods=20)
                outputs = pd.DataFrame(
                    {
                        "date": dates,
                        "model": ["linear_reg"] * 20,
                        "model_group_name": ["global"] * 20,
                        "group": ["global"] * 20,
                        "split": ["train"] * 15 + ["test"] * 5,
                        "actuals": np.random.randn(20),
                        "fitted": np.random.randn(20),
                        "residuals": np.random.randn(20),
                    }
                )
                # Add multiple conformal intervals to test split
                for coverage in [95, 90, 80]:
                    width = (100 - coverage) / 10.0  # Wider for lower coverage
                    outputs.loc[outputs["split"] == "test", f".pred_lower_{coverage}"] = (
                        outputs.loc[outputs["split"] == "test", "fitted"] - width
                    )
                    outputs.loc[outputs["split"] == "test", f".pred_upper_{coverage}"] = (
                        outputs.loc[outputs["split"] == "test", "fitted"] + width
                    )
                outputs.loc[outputs["split"] == "test", ".conf_method"] = "split"

                return outputs, None, None

        return MockFit()

    @pytest.fixture
    def mock_fit_no_conformal(self):
        """Create mock fitted model without conformal intervals."""

        class MockFit:
            def extract_outputs(self):
                dates = pd.date_range("2020-01-01", periods=20)
                outputs = pd.DataFrame(
                    {
                        "date": dates,
                        "model": ["linear_reg"] * 20,
                        "model_group_name": ["global"] * 20,
                        "group": ["global"] * 20,
                        "split": ["train"] * 15 + ["test"] * 5,
                        "actuals": np.random.randn(20),
                        "fitted": np.random.randn(20),
                        "residuals": np.random.randn(20),
                    }
                )
                return outputs, None, None

        return MockFit()

    def test_plot_forecast_with_single_alpha_conformal(self, mock_fit_single_alpha):
        """Test that single alpha conformal intervals appear in plot."""
        fig = plot_forecast(mock_fit_single_alpha)

        # Assertions
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

        # Check for conformal interval traces
        trace_names = [trace.name for trace in fig.data if trace.name is not None]
        assert any("95% Conformal Interval" in name for name in trace_names)

        # Check for filled area (conformal interval should have fill)
        filled_traces = [trace for trace in fig.data if trace.fill == "tonexty"]
        assert len(filled_traces) > 0

        # Check color (blue for conformal)
        conformal_trace = [trace for trace in fig.data if "Conformal" in str(trace.name)]
        assert len(conformal_trace) > 0
        assert "rgba(100, 100, 255" in conformal_trace[0].fillcolor

    def test_plot_forecast_with_multiple_alphas_conformal(self, mock_fit_multiple_alphas):
        """Test that multiple alpha conformal intervals appear with different opacity."""
        fig = plot_forecast(mock_fit_multiple_alphas)

        # Assertions
        assert isinstance(fig, go.Figure)

        # Check for multiple conformal interval traces
        trace_names = [trace.name for trace in fig.data if trace.name is not None]
        conformal_traces = [name for name in trace_names if "Conformal" in name]
        assert len(conformal_traces) == 3  # 95%, 90%, 80%

        # Check for filled areas with different opacity
        filled_traces = [trace for trace in fig.data if trace.fill == "tonexty"]
        conformal_filled = [trace for trace in filled_traces if "Conformal" in str(trace.name)]
        assert len(conformal_filled) == 3

        # Check opacity decreases (95% > 90% > 80%)
        opacities = []
        for trace in conformal_filled:
            # Extract opacity from fillcolor (e.g., 'rgba(100, 100, 255, 0.25)')
            if trace.fillcolor:
                opacity_str = trace.fillcolor.split(",")[-1].strip().rstrip(")")
                opacities.append(float(opacity_str))

        # Should have different opacities
        assert len(set(opacities)) > 1

    def test_plot_forecast_backward_compatible_no_conformal(self, mock_fit_no_conformal):
        """Test backward compatibility - plot works without conformal columns."""
        fig = plot_forecast(mock_fit_no_conformal)

        # Assertions
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

        # Should have standard traces (actuals, fitted train, fitted test)
        trace_names = [trace.name for trace in fig.data]
        assert "Actuals" in trace_names
        assert "Fitted (Train)" in trace_names
        assert "Fitted (Test)" in trace_names

        # No conformal traces
        assert not any("Conformal" in name for name in trace_names)

    def test_plot_forecast_prediction_intervals_disabled(self, mock_fit_single_alpha):
        """Test that prediction_intervals=False hides conformal intervals."""
        fig = plot_forecast(mock_fit_single_alpha, prediction_intervals=False)

        # Assertions
        assert isinstance(fig, go.Figure)

        # No conformal interval traces
        trace_names = [trace.name for trace in fig.data]
        assert not any("Conformal" in name for name in trace_names)

        # No filled areas
        filled_traces = [trace for trace in fig.data if trace.fill == "tonexty"]
        assert len(filled_traces) == 0

    def test_plot_forecast_title_and_layout(self, mock_fit_single_alpha):
        """Test that plot title and layout are correct."""
        fig = plot_forecast(mock_fit_single_alpha, title="Test Forecast", height=600, width=800)

        # Assertions
        assert fig.layout.title.text == "Test Forecast"
        assert fig.layout.height == 600
        assert fig.layout.width == 800

    def test_plot_forecast_nested_with_conformal(self):
        """Test nested models with conformal intervals (multiple groups)."""

        class MockNestedFit:
            group_col = "country"

            def extract_outputs(self):
                dates = pd.date_range("2020-01-01", periods=40)
                outputs = pd.DataFrame(
                    {
                        "date": list(dates[:20]) + list(dates[:20]),
                        "country": ["USA"] * 20 + ["Canada"] * 20,
                        "model": ["linear_reg"] * 40,
                        "split": ["train"] * 15 + ["test"] * 5 + ["train"] * 15 + ["test"] * 5,
                        "actuals": np.random.randn(40),
                        "fitted": np.random.randn(40),
                        "residuals": np.random.randn(40),
                    }
                )
                # Add conformal intervals
                outputs.loc[outputs["split"] == "test", ".pred_lower"] = (
                    outputs.loc[outputs["split"] == "test", "fitted"] - 1.5
                )
                outputs.loc[outputs["split"] == "test", ".pred_upper"] = (
                    outputs.loc[outputs["split"] == "test", "fitted"] + 1.5
                )
                outputs.loc[outputs["split"] == "test", ".conf_method"] = "split"
                outputs.loc[outputs["split"] == "test", ".conf_coverage"] = 0.95

                return outputs, None, None

        mock_fit = MockNestedFit()
        fig = plot_forecast(mock_fit)

        # Assertions
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

        # Check for conformal intervals in subplots
        trace_names = [trace.name for trace in fig.data if trace.name is not None]
        conformal_traces = [name for name in trace_names if "Conformal" in name]
        # Should appear in legend (once for each group due to showlegend logic)
        assert len(conformal_traces) > 0


class TestPlotForecastEdgeCases:
    """Test edge cases for plot_forecast with conformal."""

    def test_plot_forecast_no_test_data(self):
        """Test plot when there's no test data (only train)."""

        class MockFit:
            def extract_outputs(self):
                dates = pd.date_range("2020-01-01", periods=20)
                outputs = pd.DataFrame(
                    {
                        "date": dates,
                        "model": ["linear_reg"] * 20,
                        "split": ["train"] * 20,  # All train
                        "actuals": np.random.randn(20),
                        "fitted": np.random.randn(20),
                        "residuals": np.random.randn(20),
                    }
                )
                return outputs, None, None

        mock_fit = MockFit()
        fig = plot_forecast(mock_fit)

        # Should work without errors
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

        # No conformal intervals (no test data)
        trace_names = [trace.name for trace in fig.data]
        assert not any("Conformal" in name for name in trace_names)

    def test_plot_forecast_conformal_with_na(self):
        """Test plot when conformal columns have NA values."""

        class MockFit:
            def extract_outputs(self):
                dates = pd.date_range("2020-01-01", periods=20)
                outputs = pd.DataFrame(
                    {
                        "date": dates,
                        "model": ["linear_reg"] * 20,
                        "split": ["train"] * 15 + ["test"] * 5,
                        "actuals": np.random.randn(20),
                        "fitted": np.random.randn(20),
                        "residuals": np.random.randn(20),
                    }
                )
                # Add conformal columns with some NA
                outputs[".pred_lower"] = pd.NA
                outputs[".pred_upper"] = pd.NA
                outputs.loc[outputs["split"] == "test", ".pred_lower"] = (
                    outputs.loc[outputs["split"] == "test", "fitted"] - 1.5
                )
                outputs.loc[outputs["split"] == "test", ".pred_upper"] = (
                    outputs.loc[outputs["split"] == "test", "fitted"] + 1.5
                )
                outputs[".conf_method"] = "split"

                return outputs, None, None

        mock_fit = MockFit()
        fig = plot_forecast(mock_fit)

        # Should work without errors
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
