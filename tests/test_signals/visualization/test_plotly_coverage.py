"""
Plotly backend tests for visualization functions lacking isinstance(fig, go.Figure) checks.

All existing plotly tests in test_visualization.py and test_advanced_viz.py only assert
`fig is not None`. These tests add the stronger `isinstance(fig, go.Figure)` assertion
for key functions, including plot_panel_summary's plotly backend (added in #20).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

import plotly.graph_objects as go

from py_signals import ForwardCurve, Settlements, VintagedForecast, align
from py_signals.visualization import (
    plot_coverage_heatmap,
    plot_divergence_boxplot,
    plot_divergence_by_target,
    plot_divergence_heatmap,
    plot_divergence_timeseries,
    plot_rolling_metrics,
    plot_vintage_audit,
)

# ---------------------------------------------------------------------------
# Shared fixture: a reasonably-sized panel with settlements
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sample_panel():
    """
    Build a DivergencePanel with settlements — mirrors the pattern from
    test_visualization.py but scoped at module level for speed.
    """
    np.random.seed(99)
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2023, 6, 30)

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
            idx = min(
                len(prices) - 1,
                int((period_date - obs_dates[0]).days / 7),
            )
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
    panel = align(fundamentals, forwards, settlements=settlements)
    return panel.compute_divergence(method="simple")


# ---------------------------------------------------------------------------
# Tests with isinstance(fig, go.Figure) assertions
# ---------------------------------------------------------------------------


class TestPlotlyFigureTypes:
    """Verify that plotly backend functions return plotly Figure objects."""

    def test_plot_rolling_metrics_plotly_returns_figure(self, sample_panel):
        """plot_rolling_metrics with plotly backend returns a go.Figure."""
        fig = plot_rolling_metrics(
            sample_panel,
            metrics=["volatility"],
            window=20,
            backend="plotly",
        )
        assert isinstance(fig, go.Figure)

    def test_plot_divergence_by_target_plotly_returns_figure(self, sample_panel):
        """plot_divergence_by_target with plotly backend returns a go.Figure."""
        fig = plot_divergence_by_target(sample_panel, backend="plotly")
        assert isinstance(fig, go.Figure)

    def test_plot_divergence_boxplot_plotly_returns_figure(self, sample_panel):
        """plot_divergence_boxplot with plotly backend returns a go.Figure."""
        fig = plot_divergence_boxplot(sample_panel, backend="plotly")
        assert isinstance(fig, go.Figure)

    def test_plot_coverage_heatmap_plotly_returns_figure(self, sample_panel):
        """plot_coverage_heatmap with plotly backend returns a go.Figure."""
        fig = plot_coverage_heatmap(sample_panel, backend="plotly")
        assert isinstance(fig, go.Figure)

    def test_plot_divergence_heatmap_plotly_returns_figure(self, sample_panel):
        """plot_divergence_heatmap with plotly backend returns a go.Figure."""
        fig = plot_divergence_heatmap(sample_panel, backend="plotly")
        assert isinstance(fig, go.Figure)

    def test_plot_divergence_timeseries_plotly_returns_figure(self, sample_panel):
        """plot_divergence_timeseries with plotly backend returns a go.Figure."""
        fig = plot_divergence_timeseries(sample_panel, backend="plotly")
        assert isinstance(fig, go.Figure)

    def test_plot_vintage_audit_plotly_returns_figure(self):
        """plot_vintage_audit with plotly backend returns a go.Figure."""
        data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2022-01-01", periods=50, freq="D"),
                "data_vintage": pd.date_range("2021-12-30", periods=50, freq="D"),
                "target_period": ["2022-06"] * 50,
                "value": np.random.randn(50) + 50,
            }
        )
        forecast = VintagedForecast.from_dataframe(data)
        fig = plot_vintage_audit(forecast, backend="plotly")
        assert isinstance(fig, go.Figure)

    def test_plot_panel_summary_plotly_returns_figure(self, sample_panel):
        """plot_panel_summary now supports the plotly backend (#20)."""
        from py_signals.visualization import plot_panel_summary

        fig = plot_panel_summary(sample_panel, backend="plotly")
        assert isinstance(fig, go.Figure)


class TestPlotlyFigureNotNone:
    """Secondary check: plotly returns are not None (belt-and-suspenders)."""

    def test_plot_rolling_metrics_plotly_not_none(self, sample_panel):
        fig = plot_rolling_metrics(sample_panel, metrics=["hit_rate"], window=20, backend="plotly")
        assert fig is not None

    def test_plot_divergence_by_target_plotly_not_none(self, sample_panel):
        fig = plot_divergence_by_target(
            sample_panel,
            targets=sample_panel.target_periods[:3],
            backend="plotly",
        )
        assert fig is not None

    def test_plot_divergence_boxplot_by_horizon_plotly_not_none(self, sample_panel):
        fig = plot_divergence_boxplot(sample_panel, by="relative_horizon", backend="plotly")
        assert fig is not None

    def test_plot_divergence_boxplot_by_target_plotly_not_none(self, sample_panel):
        fig = plot_divergence_boxplot(sample_panel, by="target_period", backend="plotly")
        assert fig is not None

    def test_plot_coverage_heatmap_plotly_custom_title(self, sample_panel):
        fig = plot_coverage_heatmap(sample_panel, title="Coverage (Plotly)", backend="plotly")
        assert isinstance(fig, go.Figure)
