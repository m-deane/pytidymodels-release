"""
Tests for plot_seasonal_divergence() visualization function.

Covers:
- matplotlib backend with freq='month', 'quarter', 'season'
- plotly backend with freq='month', 'quarter', 'season'
- Custom title and figsize
- Empty panel raises ValueError
"""

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for testing
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.visualization import plot_seasonal_divergence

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
# Matplotlib backend tests
# ---------------------------------------------------------------------------


class TestSeasonalDivergenceMatplotlib:
    """Tests for plot_seasonal_divergence with matplotlib backend."""

    def teardown_method(self):
        plt.close("all")

    def test_basic_month(self, panel):
        fig = plot_seasonal_divergence(panel, freq="month", backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_basic_quarter(self, panel):
        fig = plot_seasonal_divergence(panel, freq="quarter", backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_basic_season(self, panel):
        fig = plot_seasonal_divergence(panel, freq="season", backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_custom_title(self, panel):
        fig = plot_seasonal_divergence(
            panel,
            freq="month",
            title="My Custom Seasonal Plot",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_custom_figsize(self, panel):
        fig = plot_seasonal_divergence(
            panel,
            freq="month",
            figsize=(14, 8),
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_empty_panel_raises(self, panel):
        empty_panel = panel.filter_dates(start="2099-01-01")
        with pytest.raises(ValueError, match="empty"):
            plot_seasonal_divergence(empty_panel, backend="matplotlib")


# ---------------------------------------------------------------------------
# Plotly backend tests
# ---------------------------------------------------------------------------


class TestSeasonalDivergencePlotly:
    """Tests for plot_seasonal_divergence with plotly backend."""

    def test_basic_month(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_seasonal_divergence(panel, freq="month", backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_basic_quarter(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_seasonal_divergence(panel, freq="quarter", backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_basic_season(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_seasonal_divergence(panel, freq="season", backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_custom_title_plotly(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_seasonal_divergence(
                panel,
                freq="month",
                title="Plotly Seasonal",
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_custom_figsize_plotly(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_seasonal_divergence(
                panel,
                freq="quarter",
                figsize=(12, 7),
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")
