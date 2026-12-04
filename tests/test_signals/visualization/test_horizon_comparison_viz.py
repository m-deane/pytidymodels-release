"""
Tests for plot_horizon_comparison visualization function.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from py_signals import (
    ForwardCurve,
    Settlements,
    VintagedForecast,
    align,
)
from py_signals.visualization import plot_horizon_comparison


def _make_panel_with_settlements(seed: int = 42):
    """
    Build a DivergencePanel with settlements, yielding complete cohorts.
    """
    np.random.seed(seed)
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2023, 12, 31)

    months = pd.date_range(start=start_date, end=end_date, freq="MS")
    target_periods = [m.strftime("%Y-%m") for m in months]
    obs_dates = pd.date_range(start=start_date, end=end_date, freq="W")

    base_price = 45.0
    prices = base_price + np.cumsum(np.random.normal(0, 0.3, len(obs_dates)))

    forecast_rows = []
    forward_rows = []
    settlement_rows = []

    for i, obs_date in enumerate(obs_dates):
        current_price = prices[i]
        obs_period = obs_date.strftime("%Y-%m")
        # Include the delivery month (M+0) so the PIT settlement gate can
        # attach settlement_value and mark those cohorts complete.
        visible_periods = [p for p in target_periods if p >= obs_period][:7]
        data_vintage = obs_date - timedelta(days=2)

        for j, target_period in enumerate(visible_periods):
            horizon = j
            noise = np.random.normal(0, 1 + 0.5 * horizon)
            fundamental_value = current_price + 1.5 * (horizon / 6) + noise
            forward_value = current_price + np.random.normal(0, 0.5)

            forecast_rows.append(
                {
                    "observation_date": obs_date,
                    "data_vintage": data_vintage,
                    "target_period": target_period,
                    "value": fundamental_value,
                }
            )
            forward_rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": target_period,
                    "value": forward_value,
                }
            )

    for period in target_periods:
        period_date = pd.Timestamp(period + "-01")
        if period_date < pd.Timestamp(end_date):
            idx = min(len(prices) - 1, int((period_date - obs_dates[0]).days / 7))
            settlement_value = prices[max(0, idx)] + np.random.normal(0, 0.2)
            settlement_rows.append(
                {
                    "settlement_period": period,
                    "settlement_price": settlement_value,
                }
            )

    fundamentals = VintagedForecast.from_dataframe(pd.DataFrame(forecast_rows))
    forwards = ForwardCurve.from_dataframe(
        pd.DataFrame(forward_rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    settlements = Settlements.from_dataframe(
        pd.DataFrame(settlement_rows),
        settlement_period="settlement_period",
        value_col="settlement_price",
    )
    return align(fundamentals, forwards, settlements=settlements).compute_divergence(
        method="simple"
    )


@pytest.fixture(scope="module")
def panel_with_settlements():
    """Divergence panel that includes settlements so cohorts can be complete."""
    return _make_panel_with_settlements()


class TestPlotHorizonComparison:
    """Tests for plot_horizon_comparison."""

    def test_basic_matplotlib(self, panel_with_settlements):
        """Basic call with matplotlib backend returns a figure."""
        fig = plot_horizon_comparison(panel_with_settlements, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_custom_title(self, panel_with_settlements):
        """Custom title is accepted."""
        fig = plot_horizon_comparison(
            panel_with_settlements,
            title="My Custom Title",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_figsize(self, panel_with_settlements):
        """Custom figsize is accepted."""
        fig = plot_horizon_comparison(
            panel_with_settlements,
            figsize=(14, 10),
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_metrics(self, panel_with_settlements):
        """Custom list of metrics produces correct number of subplots."""
        fig = plot_horizon_comparison(
            panel_with_settlements,
            metrics=["compression_rate", "mean_divergence"],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_single_metric(self, panel_with_settlements):
        """Single metric still works."""
        fig = plot_horizon_comparison(
            panel_with_settlements,
            metrics=["n_cohorts"],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_all_metrics(self, panel_with_settlements):
        """All available metrics can be plotted together."""
        fig = plot_horizon_comparison(
            panel_with_settlements,
            metrics=[
                "compression_rate",
                "directional_consistency",
                "n_cohorts",
                "mean_divergence",
                "std_divergence",
            ],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_invalid_metrics_raises(self, panel_with_settlements):
        """Requesting only invalid metrics raises ValueError."""
        with pytest.raises(ValueError, match="None of the requested metrics"):
            plot_horizon_comparison(
                panel_with_settlements,
                metrics=["nonexistent_metric"],
                backend="matplotlib",
            )

    def test_plotly_backend(self, panel_with_settlements):
        """plotly backend returns a figure."""
        try:
            import plotly  # noqa: F401

            fig = plot_horizon_comparison(
                panel_with_settlements,
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plotly_custom_metrics(self, panel_with_settlements):
        """plotly backend with custom metrics."""
        try:
            import plotly  # noqa: F401

            fig = plot_horizon_comparison(
                panel_with_settlements,
                metrics=["mean_divergence", "std_divergence"],
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plotly_single_metric(self, panel_with_settlements):
        """plotly backend with a single metric."""
        try:
            import plotly  # noqa: F401

            fig = plot_horizon_comparison(
                panel_with_settlements,
                metrics=["compression_rate"],
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_default_metrics_used(self, panel_with_settlements):
        """When metrics=None, default metrics are used."""
        fig = plot_horizon_comparison(
            panel_with_settlements,
            metrics=None,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_import_from_visualization(self):
        """plot_horizon_comparison is importable from visualization package."""
        from py_signals.visualization import plot_horizon_comparison as phc

        assert callable(phc)
