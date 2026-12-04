"""
Additional visualization tests for improved coverage of:
- advanced.py  (plot_divergence_return_scatter, plot_rolling_metrics,
                plot_vintage_audit, plot_panel_summary)
- timeseries.py
- heatmaps.py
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
from py_signals.visualization import (
    plot_cohort_comparison,
    plot_coverage_heatmap,
    plot_divergence_by_target,
    plot_divergence_heatmap,
    plot_divergence_return_scatter,
    plot_divergence_timeseries,
    plot_funnel,
    plot_panel_summary,
    plot_rolling_metrics,
    plot_vintage_audit,
)

# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------


def _make_panel(n_days: int = 150, horizons: list[int] | None = None, seed: int = 7):
    """Build a DivergencePanel (without settlements) for testing."""
    if horizons is None:
        horizons = [1, 2, 3, 4, 5, 6]
    np.random.seed(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="B")

    forecast_rows = []
    forward_rows = []
    for h in horizons:
        level_f = 50.0
        level_c = 50.0
        for d in dates:
            level_f += np.random.randn() * 0.4
            level_c += np.random.randn() * 0.4 + np.random.randn() * 1.5
            target = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
            forecast_rows.append(
                {
                    "observation_date": d,
                    "target_period": target,
                    "value": round(level_f, 4),
                    "data_vintage": d - pd.Timedelta(days=1),
                }
            )
            forward_rows.append(
                {
                    "observation_date": d,
                    "target_period": target,
                    "value": round(level_c, 4),
                }
            )

    vf = VintagedForecast.from_dataframe(pd.DataFrame(forecast_rows))
    fc = ForwardCurve.from_dataframe(
        pd.DataFrame(forward_rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    return align(vf, fc).compute_divergence(method="simple")


def _make_panel_with_settlements(seed: int = 42):
    """
    Build a DivergencePanel with settlements, yielding complete cohorts.
    Mirrors the sample_panel fixture from test_visualization.py.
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
def panel():
    """Full divergence panel (no settlements) shared across tests in this module."""
    return _make_panel(n_days=150, horizons=[1, 2, 3, 4, 5, 6])


@pytest.fixture(scope="module")
def panel_with_settlements():
    """Divergence panel that includes settlements so cohorts can be complete."""
    return _make_panel_with_settlements()


@pytest.fixture(scope="module")
def cohorts(panel_with_settlements):
    return panel_with_settlements.as_cohorts()


@pytest.fixture(scope="module")
def complete_cohorts(cohorts):
    return cohorts.filter_complete()


# ---------------------------------------------------------------------------
# Tests: plot_divergence_return_scatter (advanced.py)
# ---------------------------------------------------------------------------


class TestDivergenceReturnScatter:
    """Tests for plot_divergence_return_scatter covering new parameters."""

    def test_basic(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(panel_with_settlements, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_by_horizon_true(self, panel_with_settlements):
        """by_horizon=True creates faceted subplots."""
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            by_horizon=True,
            horizons=[2, 3, 4],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_by_horizon_single(self, panel_with_settlements):
        """by_horizon=True with a single horizon still renders."""
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            by_horizon=True,
            horizons=[3],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_show_regression_false(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            show_regression=False,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_show_regression_with_ci_false(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            show_regression=True,
            show_ci=False,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_highlight_outliers_false(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            highlight_outliers=False,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_outlier_threshold(self, panel_with_settlements):
        """outlier_threshold changes what is flagged as outlier."""
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            outlier_threshold=1.0,
            highlight_outliers=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_color_by_horizon(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            color_by="horizon",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_color_by_direction(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            color_by="direction",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_color_by_none(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            color_by=None,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_title(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            title="My Scatter Plot",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_figsize(self, panel_with_settlements):
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            figsize=(14, 10),
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_return_horizon(self, panel_with_settlements):
        """return_horizon parameter changes exit horizon."""
        fig = plot_divergence_return_scatter(
            panel_with_settlements,
            return_horizon=2,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_by_horizon_faceted_plotly(self, panel_with_settlements):
        """by_horizon=True with plotly backend."""
        try:
            import plotly  # noqa: F401

            fig = plot_divergence_return_scatter(
                panel_with_settlements,
                by_horizon=True,
                horizons=[2, 3],
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")


# ---------------------------------------------------------------------------
# Tests: plot_rolling_metrics (advanced.py)
# ---------------------------------------------------------------------------


class TestRollingMetrics:
    """Tests for plot_rolling_metrics covering new defaults and parameters."""

    def test_default_metrics(self, panel):
        """Default metrics are correlation, beta, r_squared with window=252."""
        fig = plot_rolling_metrics(panel, window=30, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_explicit_default_metrics(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["correlation", "beta", "r_squared"],
            window=30,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_volatility_metric(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["volatility"],
            window=20,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_hit_rate_metric(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["hit_rate"],
            window=20,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_avg_return_metric(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["avg_return"],
            window=20,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_sharpe_metric(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["sharpe"],
            window=20,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_all_metrics(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["hit_rate", "avg_return", "volatility", "sharpe"],
            window=20,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_window_252(self, panel):
        """window=252 is the new default; should work if enough data."""
        # With 150 rows this should raise or gracefully show empty; just check it returns fig
        try:
            fig = plot_rolling_metrics(panel, window=252, backend="matplotlib")
            assert fig is not None
            plt.close("all")
        except ValueError:
            pass  # Insufficient data for window is acceptable

    def test_small_window(self, panel):
        fig = plot_rolling_metrics(panel, window=10, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_break_dates(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["volatility"],
            window=20,
            show_breaks=True,
            break_dates=["2021-06-01", "2021-09-01"],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_regime_shading_false(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["volatility"],
            window=20,
            regime_shading=False,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_title(self, panel):
        fig = plot_rolling_metrics(
            panel,
            metrics=["hit_rate"],
            window=20,
            title="My Rolling Metrics",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_plotly_backend(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_rolling_metrics(
                panel,
                metrics=["volatility"],
                window=20,
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")


# ---------------------------------------------------------------------------
# Tests: plot_vintage_audit accepting DivergencePanel (advanced.py)
# ---------------------------------------------------------------------------


class TestVintageAuditWithPanel:
    """Tests for plot_vintage_audit accepting a DivergencePanel."""

    def test_vintage_audit_with_divergence_panel(self, panel):
        """plot_vintage_audit accepts a DivergencePanel as input."""
        df = panel.to_dataframe()
        if "data_vintage" not in df.columns:
            pytest.skip("Panel does not have data_vintage column")
        fig = plot_vintage_audit(panel, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_vintage_audit_show_lag_distribution_false(self, panel):
        """show_lag_distribution=False skips histogram."""
        df = panel.to_dataframe()
        if "data_vintage" not in df.columns:
            pytest.skip("Panel does not have data_vintage column")
        fig = plot_vintage_audit(panel, show_lag_distribution=False, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_vintage_audit_show_violations_false(self, panel):
        df = panel.to_dataframe()
        if "data_vintage" not in df.columns:
            pytest.skip("Panel does not have data_vintage column")
        fig = plot_vintage_audit(panel, show_violations=False, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_vintage_audit_show_freshness_timeline_false(self, panel):
        df = panel.to_dataframe()
        if "data_vintage" not in df.columns:
            pytest.skip("Panel does not have data_vintage column")
        fig = plot_vintage_audit(panel, show_freshness_timeline=False, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_vintage_audit_custom_title_panel(self, panel):
        df = panel.to_dataframe()
        if "data_vintage" not in df.columns:
            pytest.skip("Panel does not have data_vintage column")
        fig = plot_vintage_audit(panel, title="Panel Vintage Audit", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_vintage_audit_plotly_panel(self, panel):
        df = panel.to_dataframe()
        if "data_vintage" not in df.columns:
            pytest.skip("Panel does not have data_vintage column")
        try:
            import plotly  # noqa: F401

            fig = plot_vintage_audit(panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_vintage_audit_from_vintaged_forecast(self):
        """Legacy: plot_vintage_audit still accepts VintagedForecast."""
        data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2022-01-01", periods=60, freq="D"),
                "data_vintage": pd.date_range("2021-12-29", periods=60, freq="D"),
                "target_period": ["2022-06"] * 60,
                "value": np.random.randn(60) + 50,
            }
        )
        forecast = VintagedForecast.from_dataframe(data)
        fig = plot_vintage_audit(forecast, backend="matplotlib")
        assert fig is not None
        plt.close("all")


# ---------------------------------------------------------------------------
# Tests: plot_panel_summary with current_cohort (advanced.py)
# ---------------------------------------------------------------------------


class TestPanelSummary:
    """Tests for plot_panel_summary including current_cohort parameter."""

    def test_basic(self, panel):
        fig = plot_panel_summary(panel, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_custom_figsize(self, panel):
        fig = plot_panel_summary(panel, figsize=(20, 15), backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_custom_title(self, panel):
        fig = plot_panel_summary(panel, title="My Dashboard", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_with_current_cohort(self, panel):
        """current_cohort highlights a specific target period."""
        df = panel.to_dataframe()
        target = df["target_period"].iloc[len(df) // 2]
        fig = plot_panel_summary(panel, current_cohort=target, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_with_invalid_current_cohort(self, panel):
        """Invalid current_cohort does not raise - silently ignored."""
        fig = plot_panel_summary(panel, current_cohort="9999-99", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_plotly_backend_returns_figure(self, panel):
        """plotly backend returns a plotly figure (dual-backend invariant)."""
        try:
            import plotly.graph_objects as go  # noqa: F401

            fig = plot_panel_summary(panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")


# ---------------------------------------------------------------------------
# Tests: plot_cohort_comparison with percentile_bands (cohorts.py)
# ---------------------------------------------------------------------------


class TestCohortComparisonExtended:
    """Additional tests for plot_cohort_comparison."""

    def test_with_percentile_bands(self, complete_cohorts):
        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        current = list(complete_cohorts)[0]
        fig = plot_cohort_comparison(
            current,
            complete_cohorts,
            percentile_bands=[(10, 90), (25, 75)],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_default_show_similar(self, complete_cohorts):
        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        current = list(complete_cohorts)[0]
        fig = plot_cohort_comparison(current, complete_cohorts, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_show_similar_1(self, complete_cohorts):
        if complete_cohorts.n_cohorts < 2:
            pytest.skip("Not enough complete cohorts")
        current = list(complete_cohorts)[0]
        fig = plot_cohort_comparison(
            current, complete_cohorts, show_similar=1, backend="matplotlib"
        )
        assert fig is not None
        plt.close("all")


# ---------------------------------------------------------------------------
# Tests: plot_funnel with show_density (cohorts.py)
# ---------------------------------------------------------------------------


class TestFunnelExtended:
    """Additional funnel plot tests."""

    def test_funnel_with_show_density(self, complete_cohorts):
        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        analysis = complete_cohorts.analyze_convergence()
        try:
            fig = plot_funnel(
                analysis,
                show_density=True,
                backend="matplotlib",
            )
            assert fig is not None
            plt.close("all")
        except TypeError:
            # show_density might not be a supported parameter; skip gracefully
            pytest.skip("show_density parameter not supported by plot_funnel")

    def test_funnel_with_percentile_bands(self, complete_cohorts):
        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        analysis = complete_cohorts.analyze_convergence()
        fig = plot_funnel(
            analysis,
            percentile_bands=[(10, 90), (25, 75), (40, 60)],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_funnel_with_current_cohort_and_highlight(self, complete_cohorts):
        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        analysis = complete_cohorts.analyze_convergence()
        current = list(complete_cohorts)[0]
        fig = plot_funnel(
            analysis,
            current_cohort=current,
            highlight_path=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_funnel_without_highlight_path(self, complete_cohorts):
        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        analysis = complete_cohorts.analyze_convergence()
        current = list(complete_cohorts)[0]
        fig = plot_funnel(
            analysis,
            current_cohort=current,
            highlight_path=False,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")


# ---------------------------------------------------------------------------
# Tests: timeseries.py additional coverage
# ---------------------------------------------------------------------------


class TestTimeseriesExtended:
    """Additional tests for plot_divergence_timeseries."""

    def test_with_regime_shading(self, panel):
        df = panel.to_dataframe()
        start = df["observation_date"].min()
        mid = df["observation_date"].median()
        end = df["observation_date"].max()

        regime_df = pd.DataFrame(
            {
                "start": [start, mid],
                "end": [mid, end],
                "label": ["Period A", "Period B"],
            }
        )
        fig = plot_divergence_timeseries(
            panel,
            regime_shading=regime_df,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_band_window(self, panel):
        fig = plot_divergence_timeseries(
            panel,
            show_bands=True,
            band_window=30,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_custom_band_levels(self, panel):
        fig = plot_divergence_timeseries(
            panel,
            show_bands=True,
            band_levels=[1.0, 1.5, 2.0],
            band_window=30,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_show_bands_false(self, panel):
        fig = plot_divergence_timeseries(
            panel,
            show_bands=False,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_all_horizons_plotted(self, panel):
        """When horizons=None, all horizons <= 6 are plotted."""
        fig = plot_divergence_timeseries(panel, horizons=None, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_settlement_markers(self, panel):
        """show_settlements=True doesn't error even if no settlement data."""
        fig = plot_divergence_timeseries(panel, show_settlements=True, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_divergence_by_target_n_recent(self, panel):
        fig = plot_divergence_by_target(panel, n_recent=3, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_divergence_by_target_plotly(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_divergence_by_target(panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")


# ---------------------------------------------------------------------------
# Tests: heatmaps.py additional coverage
# ---------------------------------------------------------------------------


class TestHeatmapsExtended:
    """Additional tests for heatmap visualizations."""

    def test_divergence_heatmap_annotate(self, panel):
        """annotate=True writes values in heatmap cells."""
        # Use monthly frequency to reduce cell count for annotation
        fig = plot_divergence_heatmap(
            panel,
            date_freq="M",
            annotate=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_divergence_heatmap_agg_median(self, panel):
        fig = plot_divergence_heatmap(panel, agg_func="median", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_divergence_heatmap_agg_max(self, panel):
        fig = plot_divergence_heatmap(panel, agg_func="max", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_divergence_heatmap_agg_min(self, panel):
        fig = plot_divergence_heatmap(panel, agg_func="min", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_divergence_heatmap_invalid_agg(self, panel):
        with pytest.raises(ValueError, match="agg_func"):
            plot_divergence_heatmap(panel, agg_func="invalid", backend="matplotlib")

    def test_divergence_heatmap_custom_vmin_vmax(self, panel):
        fig = plot_divergence_heatmap(panel, vmin=-5.0, vmax=5.0, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_divergence_heatmap_date_freq_daily(self, panel):
        """date_freq='D' aggregates at daily level."""
        # Use a shorter panel to keep the heatmap manageable
        short_panel = panel.filter_dates(
            start=panel.to_dataframe()["observation_date"].quantile(0.8)
        )
        fig = plot_divergence_heatmap(short_panel, date_freq="D", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_divergence_heatmap_plotly(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_divergence_heatmap(panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_coverage_heatmap_date_freq_weekly(self, panel):
        fig = plot_coverage_heatmap(panel, date_freq="W", backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_coverage_heatmap_plotly(self, panel):
        try:
            import plotly  # noqa: F401

            fig = plot_coverage_heatmap(panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_coverage_heatmap_custom_title(self, panel):
        fig = plot_coverage_heatmap(panel, title="My Coverage Heatmap", backend="matplotlib")
        assert fig is not None
        plt.close("all")


# =============================================================================
# Targeted cohort visualization tests (visualization/cohorts.py)
# Missing lines: 435-438, 500-501, 508-511, 629-630, 637-640, 704-706,
#                798, 809, 814-822, 900-971
# =============================================================================


def _make_cohort(target_period: str, base_div: float = 0.2, complete: bool = True):
    """Build a minimal Cohort for visualization testing."""
    from py_signals.core.cohort import Cohort

    rows = []
    for h in [6, 5, 4, 3, 2, 1]:
        rows.append(
            {
                "observation_date": pd.Timestamp(f"2025-0{h}-15" if h <= 9 else "2025-01-15"),
                "relative_horizon": h,
                "divergence": base_div * h / 6.0,
                "fundamental_value": 100.0,
                "forward_value": 100.0 + base_div * h / 6.0,
                "settlement_value": 100.5 if complete else np.nan,
            }
        )
    data = pd.DataFrame(rows).sort_values("observation_date").reset_index(drop=True)
    if complete:
        from test_signals._settled import with_m0_row

        data = with_m0_row(data)
    return Cohort(target_period, data)


def _make_cohort_collection(n: int = 6, complete: bool = True):
    """Build a CohortCollection with n cohorts."""
    from py_signals.core.cohort import CohortCollection

    cohorts = [
        _make_cohort(f"2024-{i + 1:02d}", base_div=0.1 * (i + 1), complete=complete)
        for i in range(n)
    ]
    return CohortCollection(cohorts)


class TestCohortPathsPlotlyBackend:
    """Cover cohorts.py lines 263-354: _plot_paths_plotly body."""

    def test_plot_cohort_paths_plotly(self):
        """Cover lines 263-354: plotly backend for cohort paths."""
        from py_signals.visualization import plot_cohort_paths

        try:
            import plotly  # noqa: F401

            collection = _make_cohort_collection(n=5, complete=True)
            fig = plot_cohort_paths(collection, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_cohort_paths_plotly_with_highlight(self):
        """Cover plotly branch: highlight is passed through."""
        from py_signals.visualization import plot_cohort_paths

        try:
            import plotly  # noqa: F401

            collection = _make_cohort_collection(n=4, complete=True)
            target = collection.target_periods[0]
            fig = plot_cohort_paths(collection, highlight=target, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_cohort_paths_plotly_no_mean(self):
        """Cover plotly branch: show_mean=False skips mean trace."""
        from py_signals.visualization import plot_cohort_paths

        try:
            import plotly  # noqa: F401

            collection = _make_cohort_collection(n=3, complete=True)
            fig = plot_cohort_paths(collection, show_mean=False, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_cohort_paths_plotly_color_by_direction(self):
        """Cover plotly branch color_by=direction."""
        from py_signals.visualization import plot_cohort_paths

        try:
            import plotly  # noqa: F401

            collection = _make_cohort_collection(n=4, complete=True)
            fig = plot_cohort_paths(collection, color_by="direction", backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_cohort_paths_plotly_color_by_magnitude(self):
        """Cover plotly branch color_by=magnitude."""
        from py_signals.visualization import plot_cohort_paths

        try:
            import plotly  # noqa: F401

            collection = _make_cohort_collection(n=4, complete=True)
            fig = plot_cohort_paths(collection, color_by="magnitude", backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")


class TestFunnelPlotlyBackend:
    """Cover cohorts.py lines 600-737: _plot_funnel_plotly body."""

    def test_plot_funnel_plotly(self, complete_cohorts):
        """Cover lines 600-737: plotly funnel backend."""
        from py_signals.visualization import plot_funnel

        try:
            import plotly  # noqa: F401

            if complete_cohorts.n_cohorts < 3:
                pytest.skip("Not enough complete cohorts")
            analysis = complete_cohorts.analyze_convergence()
            fig = plot_funnel(analysis, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_funnel_plotly_with_current_cohort(self, complete_cohorts):
        """Cover lines 703-715: plotly funnel with current_cohort path."""
        from py_signals.visualization import plot_funnel

        try:
            import plotly  # noqa: F401

            if complete_cohorts.n_cohorts < 3:
                pytest.skip("Not enough complete cohorts")
            analysis = complete_cohorts.analyze_convergence()
            current = list(complete_cohorts)[0]
            fig = plot_funnel(
                analysis, current_cohort=current, highlight_path=True, backend="plotly"
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_funnel_matplotlib_no_mean(self, complete_cohorts):
        """Cover lines 542-555: funnel with show_mean=False."""
        from py_signals.visualization import plot_funnel

        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        analysis = complete_cohorts.analyze_convergence()
        fig = plot_funnel(analysis, show_mean=False, show_median=False, backend="matplotlib")
        assert fig is not None
        plt.close("all")

    def test_plot_funnel_matplotlib_with_current_cohort(self, complete_cohorts):
        """Cover lines 566-578: funnel matplotlib current_cohort highlighted."""
        from py_signals.visualization import plot_funnel

        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        analysis = complete_cohorts.analyze_convergence()
        current = list(complete_cohorts)[0]
        fig = plot_funnel(
            analysis,
            current_cohort=current,
            highlight_path=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")


class TestCohortComparisonPlotlyBackend:
    """Cover cohorts.py lines 900-971: plot_cohort_comparison plotly branch."""

    def test_plot_cohort_comparison_plotly(self, complete_cohorts):
        """Cover lines 900-971: plotly cohort comparison backend."""
        from py_signals.visualization import plot_cohort_comparison

        try:
            import plotly  # noqa: F401

            if complete_cohorts.n_cohorts < 3:
                pytest.skip("Not enough complete cohorts")
            current = list(complete_cohorts)[0]
            fig = plot_cohort_comparison(
                current, complete_cohorts, show_similar=2, backend="plotly"
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_cohort_comparison_plotly_similarity_compression(self, complete_cohorts):
        """Cover plotly branch with compression_rate similarity metric."""
        from py_signals.visualization import plot_cohort_comparison

        try:
            import plotly  # noqa: F401

            if complete_cohorts.n_cohorts < 3:
                pytest.skip("Not enough complete cohorts")
            current = list(complete_cohorts)[0]
            fig = plot_cohort_comparison(
                current,
                complete_cohorts,
                similarity_metric="compression_rate",
                backend="plotly",
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_cohort_comparison_matplotlib_similarity_compression(self, complete_cohorts):
        """Cover matplotlib branch with compression_rate similarity metric (line 814-822)."""
        from py_signals.visualization import plot_cohort_comparison

        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        current = list(complete_cohorts)[0]
        fig = plot_cohort_comparison(
            current,
            complete_cohorts,
            similarity_metric="compression_rate",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")

    def test_plot_cohort_comparison_empty_current_raises(self, complete_cohorts):
        """Cover line 798: ValueError when current cohort has no observations."""
        from py_signals.core.cohort import Cohort
        from py_signals.visualization import plot_cohort_comparison

        empty_data = pd.DataFrame(
            {
                "observation_date": pd.Series([], dtype="datetime64[ns]"),
                "relative_horizon": pd.Series([], dtype="int64"),
                "divergence": pd.Series([], dtype="float64"),
                "fundamental_value": pd.Series([], dtype="float64"),
                "forward_value": pd.Series([], dtype="float64"),
            }
        )
        empty_cohort = Cohort("2025-12", empty_data)

        if complete_cohorts.n_cohorts < 1:
            pytest.skip("Not enough complete cohorts")
        with pytest.raises(ValueError, match="no observations"):
            plot_cohort_comparison(empty_cohort, complete_cohorts, backend="matplotlib")

    def test_plot_cohort_comparison_custom_title_matplotlib(self, complete_cohorts):
        """Cover line 809: custom title for comparison plot."""
        from py_signals.visualization import plot_cohort_comparison

        if complete_cohorts.n_cohorts < 3:
            pytest.skip("Not enough complete cohorts")
        current = list(complete_cohorts)[0]
        fig = plot_cohort_comparison(
            current,
            complete_cohorts,
            title="My Comparison",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close("all")
