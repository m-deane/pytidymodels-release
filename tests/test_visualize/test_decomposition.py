"""Tests for forecast decomposition visualizations."""

import pytest
import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

pytestmark = pytest.mark.skipif(not HAS_PLOTLY, reason="plotly not installed")


@pytest.fixture
def seasonal_ts():
    """Create time series with clear seasonal and trend components."""
    np.random.seed(42)
    n = 120  # 10 years monthly
    t = np.arange(n)
    trend = 0.5 * t
    seasonal = 10 * np.sin(2 * np.pi * t / 12)
    noise = np.random.randn(n) * 2
    return pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=n, freq="MS"),
            "sales": trend + seasonal + noise + 100,
        }
    )


def test_plot_decomposition_basic(seasonal_ts):
    """Test basic decomposition plot creation."""
    from py_visualize.decomposition import plot_decomposition

    fig = plot_decomposition(seasonal_ts, value_col="sales", date_col="date", period=12)

    assert isinstance(fig, go.Figure)
    # Should have 4 traces (observed, trend, seasonal, residual)
    assert len(fig.data) == 4


def test_plot_decomposition_stl(seasonal_ts):
    """Test STL decomposition method."""
    from py_visualize.decomposition import plot_decomposition

    fig = plot_decomposition(
        seasonal_ts, value_col="sales", date_col="date", period=12, method="stl"
    )

    assert isinstance(fig, go.Figure)
    assert "STL" in fig.layout.title.text


def test_plot_decomposition_classical(seasonal_ts):
    """Test classical decomposition method."""
    from py_visualize.decomposition import plot_decomposition

    fig = plot_decomposition(
        seasonal_ts, value_col="sales", date_col="date", period=12, method="classical"
    )

    assert isinstance(fig, go.Figure)
    assert "CLASSICAL" in fig.layout.title.text


def test_plot_decomposition_custom_title(seasonal_ts):
    """Test custom title."""
    from py_visualize.decomposition import plot_decomposition

    fig = plot_decomposition(
        seasonal_ts, value_col="sales", date_col="date", period=12, title="My Custom Title"
    )

    assert fig.layout.title.text == "My Custom Title"


def test_plot_decomposition_insufficient_data():
    """Test error with insufficient data for decomposition."""
    from py_visualize.decomposition import plot_decomposition

    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=10, freq="MS"),
            "value": np.random.randn(10),
        }
    )

    with pytest.raises(ValueError, match="Need at least"):
        plot_decomposition(data, value_col="value", date_col="date", period=12)


def test_plot_forecast_components_basic(seasonal_ts):
    """Test plot_forecast_components with a mock fit object."""
    from py_visualize.decomposition import plot_forecast_components

    # Create a mock fit object that has extract_outputs()
    class MockFit:
        def extract_outputs(self):
            outputs = pd.DataFrame(
                {
                    "date": seasonal_ts["date"],
                    "actual": seasonal_ts["sales"],
                    "fitted": seasonal_ts["sales"] + np.random.randn(len(seasonal_ts)) * 2,
                    "residual": np.random.randn(len(seasonal_ts)) * 2,
                }
            )
            return outputs, pd.DataFrame(), pd.DataFrame()

    fig = plot_forecast_components(MockFit())
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2  # At least actual + fitted


def test_plot_decomposition_themes(seasonal_ts):
    """Test different theme options."""
    from py_visualize.decomposition import plot_decomposition

    for theme in ["emerald_dark", "corporate", "academic"]:
        fig = plot_decomposition(
            seasonal_ts, value_col="sales", date_col="date", period=12, theme=theme
        )
        assert isinstance(fig, go.Figure)
