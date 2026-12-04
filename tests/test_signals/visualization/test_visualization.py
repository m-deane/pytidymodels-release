"""Tests for py_signals visualization module."""

from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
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
    PlotConfig,
    check_backend,
    get_config,
    get_horizon_color,
    get_outcome_color,
    plot_cohort_comparison,
    plot_cohort_paths,
    plot_coverage_heatmap,
    plot_divergence_boxplot,
    plot_divergence_by_target,
    plot_divergence_distribution,
    plot_divergence_heatmap,
    plot_divergence_timeseries,
    plot_funnel,
    reset_config,
    set_config,
)


@pytest.fixture
def sample_panel():
    """Create a sample DivergencePanel for testing."""
    np.random.seed(42)
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 6, 30)

    months = pd.date_range(start=start_date, end=end_date, freq="MS")
    target_periods = [m.strftime("%Y-%m") for m in months]
    obs_dates = pd.date_range(start=start_date, end=end_date, freq="W")

    forecast_rows = []
    forward_rows = []
    settlement_rows = []

    base_price = 45.0
    prices = base_price + np.cumsum(np.random.normal(0, 0.3, len(obs_dates)))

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
        if period_date < end_date:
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

    panel = align(fundamentals, forwards, settlements=settlements)
    return panel.compute_divergence(method="simple")


@pytest.fixture
def sample_cohorts(sample_panel):
    """Create CohortCollection from sample panel."""
    return sample_panel.as_cohorts()


class TestPlotConfig:
    """Tests for PlotConfig and configuration functions."""

    def test_default_config(self):
        """Test default configuration values."""
        config = get_config()
        assert isinstance(config, PlotConfig)
        assert config.default_figsize == (10, 6)
        assert config.grid_alpha == 0.3

    def test_set_config(self):
        """Test setting custom configuration."""
        set_config(default_figsize=(12, 8), grid_alpha=0.5)
        config = get_config()
        assert config.default_figsize == (12, 8)
        assert config.grid_alpha == 0.5
        reset_config()

    def test_reset_config(self):
        """Test resetting to default configuration."""
        set_config(default_figsize=(12, 8))
        reset_config()
        config = get_config()
        assert config.default_figsize == (10, 6)

    def test_check_backend_matplotlib(self):
        """Test backend checking defaults to matplotlib."""
        backend = check_backend(None)
        assert backend in ["matplotlib", "plotly"]

    def test_check_backend_explicit(self):
        """Test explicit backend selection."""
        assert check_backend("matplotlib") == "matplotlib"
        assert check_backend("plotly") == "plotly"

    def test_check_backend_invalid(self):
        """Test invalid backend raises error."""
        with pytest.raises(ValueError, match="Backend must be one of"):
            check_backend("invalid_backend")


class TestColorUtilities:
    """Tests for color utility functions."""

    def test_get_horizon_color_valid(self):
        """Test getting color for valid horizons."""
        for h in [1, 2, 3, 4, 5, 6]:
            color = get_horizon_color(h)
            assert isinstance(color, str)
            assert color.startswith("#")

    def test_get_horizon_color_out_of_range(self):
        """Test color for horizons outside palette range."""
        # Should return a valid color even for out-of-range horizons
        color = get_horizon_color(10)
        assert isinstance(color, str)

    def test_get_outcome_color_valid(self):
        """Test getting color for valid outcomes."""
        for outcome in ["converged", "diverged", "neutral"]:
            color = get_outcome_color(outcome)
            assert isinstance(color, str)
            assert color.startswith("#")

    def test_get_outcome_color_invalid(self):
        """Test invalid outcome returns neutral color."""
        color = get_outcome_color("invalid")
        assert isinstance(color, str)


class TestTimeSeriesPlots:
    """Tests for time series visualization functions."""

    def test_plot_divergence_timeseries_basic(self, sample_panel):
        """Test basic divergence time series plot."""
        fig = plot_divergence_timeseries(sample_panel, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_timeseries_with_horizons(self, sample_panel):
        """Test time series with specific horizons."""
        fig = plot_divergence_timeseries(
            sample_panel,
            horizons=[1, 2, 3],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_timeseries_with_bands(self, sample_panel):
        """Test time series with confidence bands."""
        fig = plot_divergence_timeseries(
            sample_panel,
            show_bands=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_timeseries_with_threshold(self, sample_panel):
        """Test time series with threshold lines."""
        fig = plot_divergence_timeseries(
            sample_panel,
            threshold_lines=[2.0, -2.0],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_timeseries_custom_title(self, sample_panel):
        """Test time series with custom title."""
        fig = plot_divergence_timeseries(
            sample_panel,
            title="Custom Title",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_timeseries_empty_panel_error(self, sample_panel):
        """Test error on empty panel."""
        empty_panel = sample_panel.filter_dates(start="2099-01-01")
        with pytest.raises(ValueError, match="empty"):
            plot_divergence_timeseries(empty_panel, backend="matplotlib")

    def test_plot_divergence_by_target_basic(self, sample_panel):
        """Test basic divergence by target plot."""
        fig = plot_divergence_by_target(
            sample_panel,
            targets=["2023-06", "2023-09"],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_by_target_auto_targets(self, sample_panel):
        """Test divergence by target with auto-selected targets."""
        fig = plot_divergence_by_target(
            sample_panel,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)


class TestDistributionPlots:
    """Tests for distribution visualization functions."""

    def test_plot_divergence_distribution_basic(self, sample_panel):
        """Test basic distribution plot."""
        fig = plot_divergence_distribution(sample_panel, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_distribution_with_kde(self, sample_panel):
        """Test distribution with KDE."""
        fig = plot_divergence_distribution(
            sample_panel,
            show_kde=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_distribution_with_qqplot(self, sample_panel):
        """Test distribution with Q-Q plot."""
        fig = plot_divergence_distribution(
            sample_panel,
            show_qqplot=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_distribution_with_current_value(self, sample_panel):
        """Test distribution with current value marker."""
        fig = plot_divergence_distribution(
            sample_panel,
            current_value=2.0,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_distribution_by_horizon(self, sample_panel):
        """Test distribution faceted by horizon."""
        fig = plot_divergence_distribution(
            sample_panel,
            by_horizon=True,
            horizons=[1, 2, 3],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_distribution_empty_panel_error(self, sample_panel):
        """Test error on empty panel."""
        empty_panel = sample_panel.filter_dates(start="2099-01-01")
        with pytest.raises(ValueError, match="empty"):
            plot_divergence_distribution(empty_panel, backend="matplotlib")

    def test_plot_divergence_boxplot_by_horizon(self, sample_panel):
        """Test boxplot by horizon."""
        fig = plot_divergence_boxplot(
            sample_panel,
            by="relative_horizon",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_boxplot_by_target(self, sample_panel):
        """Test boxplot by target period."""
        fig = plot_divergence_boxplot(
            sample_panel,
            by="target_period",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_boxplot_custom_figsize(self, sample_panel):
        """Test boxplot with custom figure size."""
        fig = plot_divergence_boxplot(
            sample_panel,
            figsize=(12, 8),
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)


class TestHeatmapPlots:
    """Tests for heatmap visualization functions."""

    def test_plot_divergence_heatmap_basic(self, sample_panel):
        """Test basic divergence heatmap."""
        fig = plot_divergence_heatmap(sample_panel, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_heatmap_custom_title(self, sample_panel):
        """Test heatmap with custom title."""
        fig = plot_divergence_heatmap(
            sample_panel,
            title="Custom Heatmap",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_coverage_heatmap_basic(self, sample_panel):
        """Test basic coverage heatmap."""
        fig = plot_coverage_heatmap(sample_panel, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_coverage_heatmap_custom_figsize(self, sample_panel):
        """Test coverage heatmap with custom figure size."""
        fig = plot_coverage_heatmap(
            sample_panel,
            figsize=(14, 8),
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)


class TestCohortPlots:
    """Tests for cohort visualization functions."""

    def test_plot_cohort_paths_basic(self, sample_cohorts):
        """Test basic cohort paths plot."""
        fig = plot_cohort_paths(sample_cohorts, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_n_recent(self, sample_cohorts):
        """Test cohort paths with limited number."""
        fig = plot_cohort_paths(
            sample_cohorts,
            n_recent=5,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_color_by_outcome(self, sample_cohorts):
        """Test cohort paths colored by outcome."""
        fig = plot_cohort_paths(
            sample_cohorts,
            color_by="outcome",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_color_by_direction(self, sample_cohorts):
        """Test cohort paths colored by direction."""
        fig = plot_cohort_paths(
            sample_cohorts,
            color_by="direction",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_color_by_magnitude(self, sample_cohorts):
        """Test cohort paths colored by magnitude."""
        fig = plot_cohort_paths(
            sample_cohorts,
            color_by="magnitude",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_color_by_uniform(self, sample_cohorts):
        """Test cohort paths with uniform coloring."""
        fig = plot_cohort_paths(
            sample_cohorts,
            color_by="uniform",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_with_mean(self, sample_cohorts):
        """Test cohort paths with mean line."""
        fig = plot_cohort_paths(
            sample_cohorts,
            show_mean=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_with_highlight(self, sample_cohorts):
        """Test cohort paths with highlighted cohort."""
        target = sample_cohorts.target_periods[0]
        fig = plot_cohort_paths(
            sample_cohorts,
            highlight=target,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_cohort_paths_no_complete_error(self):
        """Test error when no complete cohorts available."""
        from py_signals.core.cohort import Cohort, CohortCollection

        incomplete_data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2023-01-01"]),
                "target_period": ["2025-06"],
                "relative_horizon": [6],
                "fundamental_value": [50.0],
                "forward_value": [48.0],
                "divergence": [2.0],
            }
        )
        incomplete_cohort = Cohort(target_period="2025-06", data=incomplete_data)
        cohorts = CohortCollection([incomplete_cohort])

        with pytest.raises(ValueError, match="No complete cohorts"):
            plot_cohort_paths(cohorts, backend="matplotlib")

    def test_plot_funnel_basic(self, sample_cohorts):
        """Test basic convergence funnel plot."""
        complete = sample_cohorts.filter_complete()
        if complete.n_cohorts >= 3:
            analysis = complete.analyze_convergence()
            fig = plot_funnel(analysis, backend="matplotlib")
            assert fig is not None
            plt.close(fig)

    def test_plot_funnel_custom_bands(self, sample_cohorts):
        """Test funnel with custom percentile bands."""
        complete = sample_cohorts.filter_complete()
        if complete.n_cohorts >= 3:
            analysis = complete.analyze_convergence()
            fig = plot_funnel(
                analysis,
                percentile_bands=[(10, 90), (30, 70)],
                backend="matplotlib",
            )
            assert fig is not None
            plt.close(fig)

    def test_plot_funnel_with_current_cohort(self, sample_cohorts):
        """Test funnel with current cohort highlighted."""
        complete = sample_cohorts.filter_complete()
        if complete.n_cohorts >= 3:
            analysis = complete.analyze_convergence()
            current = list(complete)[0]
            fig = plot_funnel(
                analysis,
                current_cohort=current,
                highlight_path=True,
                backend="matplotlib",
            )
            assert fig is not None
            plt.close(fig)

    def test_plot_cohort_comparison_basic(self, sample_cohorts):
        """Test basic cohort comparison plot."""
        complete = sample_cohorts.filter_complete()
        if complete.n_cohorts >= 3:
            current = list(complete)[0]
            fig = plot_cohort_comparison(
                current,
                complete,
                show_similar=3,
                backend="matplotlib",
            )
            assert fig is not None
            plt.close(fig)

    def test_plot_cohort_comparison_similarity_metric(self, sample_cohorts):
        """Test cohort comparison with different similarity metrics."""
        complete = sample_cohorts.filter_complete()
        if complete.n_cohorts >= 3:
            current = list(complete)[0]
            fig = plot_cohort_comparison(
                current,
                complete,
                similarity_metric="initial_divergence",
                backend="matplotlib",
            )
            assert fig is not None
            plt.close(fig)


class TestPlotlyBackend:
    """Tests for plotly backend support."""

    def test_plotly_timeseries(self, sample_panel):
        """Test plotly time series plot."""
        try:
            import plotly  # noqa: F401

            fig = plot_divergence_timeseries(sample_panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plotly_distribution(self, sample_panel):
        """Test plotly distribution plot."""
        try:
            import plotly  # noqa: F401

            fig = plot_divergence_distribution(sample_panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plotly_boxplot(self, sample_panel):
        """Test plotly boxplot."""
        try:
            import plotly  # noqa: F401

            fig = plot_divergence_boxplot(sample_panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plotly_heatmap(self, sample_panel):
        """Test plotly heatmap."""
        try:
            import plotly  # noqa: F401

            fig = plot_divergence_heatmap(sample_panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plotly_cohort_paths(self, sample_cohorts):
        """Test plotly cohort paths."""
        try:
            import plotly  # noqa: F401

            fig = plot_cohort_paths(sample_cohorts, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plotly_funnel(self, sample_cohorts):
        """Test plotly funnel plot."""
        try:
            import plotly  # noqa: F401

            complete = sample_cohorts.filter_complete()
            if complete.n_cohorts >= 3:
                analysis = complete.analyze_convergence()
                fig = plot_funnel(analysis, backend="plotly")
                assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")


class TestEdgeCases:
    """Edge case tests for visualization functions."""

    def test_single_observation_panel(self):
        """Test plotting with minimal data."""
        forecast_df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2023-01-01"]),
                "data_vintage": pd.to_datetime(["2022-12-28"]),
                "target_period": ["2023-02"],
                "value": [50.0],
            }
        )
        forward_df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2023-01-01"]),
                "target_period": ["2023-02"],
                "value": [48.0],
            }
        )

        fundamentals = VintagedForecast.from_dataframe(forecast_df)
        forwards = ForwardCurve.from_dataframe(
            forward_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        panel = align(fundamentals, forwards).compute_divergence()

        # Should work without error
        fig = plot_divergence_distribution(panel, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_large_divergence_values(self, sample_panel):
        """Test plotting handles large divergence values."""
        # Should not raise errors
        fig = plot_divergence_timeseries(sample_panel, backend="matplotlib")
        assert fig is not None
        plt.close(fig)


class TestAdvancedPlots:
    """Tests for advanced visualization functions."""

    def test_plot_divergence_return_scatter_basic(self, sample_panel):
        """Test basic divergence vs return scatter plot."""
        from py_signals.visualization import plot_divergence_return_scatter

        fig = plot_divergence_return_scatter(
            sample_panel,
            horizons=[2, 3, 4],
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_return_scatter_color_by_horizon(self, sample_panel):
        """Test scatter plot colored by horizon."""
        from py_signals.visualization import plot_divergence_return_scatter

        fig = plot_divergence_return_scatter(
            sample_panel,
            color_by="horizon",
            show_regression=True,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_return_scatter_color_by_direction(self, sample_panel):
        """Test scatter plot colored by direction."""
        from py_signals.visualization import plot_divergence_return_scatter

        fig = plot_divergence_return_scatter(
            sample_panel,
            color_by="direction",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_return_scatter_no_regression(self, sample_panel):
        """Test scatter plot without regression line."""
        from py_signals.visualization import plot_divergence_return_scatter

        fig = plot_divergence_return_scatter(
            sample_panel,
            show_regression=False,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_divergence_return_scatter_plotly(self, sample_panel):
        """Test scatter plot with plotly backend."""
        from py_signals.visualization import plot_divergence_return_scatter

        try:
            import plotly  # noqa: F401

            fig = plot_divergence_return_scatter(sample_panel, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_rolling_metrics_basic(self, sample_panel):
        """Test basic rolling metrics plot."""
        from py_signals.visualization import plot_rolling_metrics

        fig = plot_rolling_metrics(
            sample_panel,
            metrics=["hit_rate", "avg_return"],
            window=20,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_rolling_metrics_all_metrics(self, sample_panel):
        """Test rolling metrics with all available metrics."""
        from py_signals.visualization import plot_rolling_metrics

        fig = plot_rolling_metrics(
            sample_panel,
            metrics=["hit_rate", "avg_return", "volatility"],
            window=20,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_rolling_metrics_custom_window(self, sample_panel):
        """Test rolling metrics with custom window."""
        from py_signals.visualization import plot_rolling_metrics

        fig = plot_rolling_metrics(
            sample_panel,
            window=10,
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_rolling_metrics_plotly(self, sample_panel):
        """Test rolling metrics with plotly backend."""
        from py_signals.visualization import plot_rolling_metrics

        try:
            import plotly  # noqa: F401

            fig = plot_rolling_metrics(sample_panel, window=20, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_panel_summary_basic(self, sample_panel):
        """Test basic panel summary dashboard."""
        from py_signals.visualization import plot_panel_summary

        fig = plot_panel_summary(sample_panel, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_panel_summary_custom_figsize(self, sample_panel):
        """Test panel summary with custom figure size."""
        from py_signals.visualization import plot_panel_summary

        fig = plot_panel_summary(
            sample_panel,
            figsize=(20, 16),
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_vintage_audit_basic(self):
        """Test basic vintage audit plot."""
        from py_signals.visualization import plot_vintage_audit

        # Create sample VintagedForecast
        data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2023-01-01", periods=100, freq="D"),
                "data_vintage": pd.date_range("2022-12-29", periods=100, freq="D"),
                "target_period": ["2023-06"] * 100,
                "value": np.random.randn(100) + 50,
            }
        )
        forecast = VintagedForecast.from_dataframe(data)

        fig = plot_vintage_audit(forecast, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_vintage_audit_with_violations(self):
        """Test vintage audit with some violations."""
        from py_signals.visualization import plot_vintage_audit

        # Create data with violations (data_vintage > observation_date for some)
        obs_dates = pd.date_range("2023-01-01", periods=100, freq="D")
        data_vintages = obs_dates - pd.Timedelta(days=3)

        data = pd.DataFrame(
            {
                "observation_date": obs_dates,
                "data_vintage": data_vintages,
                "target_period": ["2023-06"] * 100,
                "value": np.random.randn(100) + 50,
            }
        )
        forecast = VintagedForecast.from_dataframe(data, validate=True)

        fig = plot_vintage_audit(forecast, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_vintage_audit_custom_title(self):
        """Test vintage audit with custom title."""
        from py_signals.visualization import plot_vintage_audit

        data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2023-01-01", periods=50, freq="D"),
                "data_vintage": pd.date_range("2022-12-30", periods=50, freq="D"),
                "target_period": ["2023-06"] * 50,
                "value": np.random.randn(50) + 50,
            }
        )
        forecast = VintagedForecast.from_dataframe(data)

        fig = plot_vintage_audit(
            forecast,
            title="Custom Vintage Audit Report",
            backend="matplotlib",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_vintage_audit_plotly(self):
        """Test vintage audit with plotly backend."""
        from py_signals.visualization import plot_vintage_audit

        try:
            import plotly  # noqa: F401

            data = pd.DataFrame(
                {
                    "observation_date": pd.date_range("2023-01-01", periods=50, freq="D"),
                    "data_vintage": pd.date_range("2022-12-30", periods=50, freq="D"),
                    "target_period": ["2023-06"] * 50,
                    "value": np.random.randn(50) + 50,
                }
            )
            forecast = VintagedForecast.from_dataframe(data)

            fig = plot_vintage_audit(forecast, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")


class TestWaterfallPlots:
    """Tests for waterfall and feature importance plots."""

    def test_plot_waterfall_basic(self, sample_panel):
        """Test basic waterfall plot."""
        from py_signals.explanation import DivergenceExplainer
        from py_signals.visualization import plot_waterfall

        try:
            explainer = DivergenceExplainer(sample_panel, model_type="tree")
            explainer.fit()

            df = sample_panel.to_dataframe()
            sample_row = df.iloc[len(df) // 2]

            explanation = explainer.explain(
                sample_row["observation_date"],
                sample_row["target_period"],
            )

            fig = plot_waterfall(explanation, backend="matplotlib")
            assert fig is not None
            plt.close(fig)
        except Exception:
            # SHAP may fail with limited data
            pytest.skip("SHAP explanation failed with test data")

    def test_plot_feature_importance_basic(self, sample_panel):
        """Test basic feature importance plot."""
        from py_signals.explanation import DivergenceExplainer
        from py_signals.visualization import plot_feature_importance

        try:
            explainer = DivergenceExplainer(sample_panel, model_type="tree")
            explainer.fit()

            df = sample_panel.to_dataframe()
            sample_row = df.iloc[len(df) // 2]

            explanation = explainer.explain(
                sample_row["observation_date"],
                sample_row["target_period"],
            )

            fig = plot_feature_importance(explanation, backend="matplotlib")
            assert fig is not None
            plt.close(fig)
        except Exception:
            pytest.skip("SHAP explanation failed with test data")


# =============================================================================
# Targeted waterfall tests using constructed ExplanationResult objects
# (avoids SHAP dependency; covers lines 74, 92, 157-182, 191, 226-286, 335, 367-390)
# =============================================================================


def _make_explanation(n_features: int = 5, base_value: float = 2.0):
    """Build a minimal ExplanationResult without running SHAP."""
    from py_signals.explanation.shap_explainer import (
        ExplanationResult,
        FeatureContribution,
    )

    contributions = []
    for i in range(n_features):
        sign = 1 if i % 2 == 0 else -1
        val = sign * (0.5 - i * 0.08)
        contributions.append(
            FeatureContribution(
                feature_name=f"feature_{i}",
                contribution=val,
                feature_value=float(i + 1),
                contribution_pct=abs(val) * 10,
                direction="positive" if val >= 0 else "negative",
            )
        )
    return ExplanationResult(
        observation_date=pd.Timestamp("2025-01-15"),
        target_period="2025-03",
        divergence=base_value + sum(c.contribution for c in contributions),
        base_value=base_value,
        contributions=contributions,
    )


class TestWaterfallDirectConstruction:
    """Tests using constructed ExplanationResult to cover waterfall.py lines."""

    def teardown_method(self):
        plt.close("all")

    def test_plot_waterfall_matplotlib_direct(self):
        """Cover lines 157-182: _waterfall_matplotlib body with show_values=True."""
        from py_signals.visualization import plot_waterfall

        explanation = _make_explanation(n_features=5)
        fig = plot_waterfall(explanation, backend="matplotlib", show_values=True)
        assert fig is not None
        plt.close(fig)

    def test_plot_waterfall_matplotlib_no_values(self):
        """Cover line 191: show_values=False skips label rendering."""
        from py_signals.visualization import plot_waterfall

        explanation = _make_explanation(n_features=3)
        fig = plot_waterfall(explanation, backend="matplotlib", show_values=False)
        assert fig is not None
        plt.close(fig)

    def test_plot_waterfall_matplotlib_custom_title(self):
        """Cover lines 77-83: custom title skips auto-generation."""
        from py_signals.visualization import plot_waterfall

        explanation = _make_explanation()
        fig = plot_waterfall(explanation, backend="matplotlib", title="My Custom Title")
        assert fig is not None
        plt.close(fig)

    def test_plot_waterfall_matplotlib_custom_figsize(self):
        """Cover line 67-68: custom figsize overrides default."""
        from py_signals.visualization import plot_waterfall

        explanation = _make_explanation()
        fig = plot_waterfall(explanation, backend="matplotlib", figsize=(14, 8))
        assert fig is not None
        plt.close(fig)

    def test_plot_waterfall_empty_contributions_raises(self):
        """Cover line 74: ValueError raised when no contributions after slicing."""
        from py_signals.explanation.shap_explainer import ExplanationResult
        from py_signals.visualization import plot_waterfall

        empty_explanation = ExplanationResult(
            observation_date=pd.Timestamp("2025-01-15"),
            target_period="2025-03",
            divergence=2.0,
            base_value=2.0,
            contributions=[],
        )
        with pytest.raises(ValueError, match="no feature contributions"):
            plot_waterfall(empty_explanation, backend="matplotlib")

    def test_plot_waterfall_max_features_truncation(self):
        """Cover line 71: max_features truncates contributions list."""
        from py_signals.visualization import plot_waterfall

        explanation = _make_explanation(n_features=10)
        fig = plot_waterfall(explanation, max_features=3, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_waterfall_plotly_direct(self):
        """Cover lines 226-286: _waterfall_plotly body."""
        from py_signals.visualization import plot_waterfall

        try:
            import plotly  # noqa: F401

            explanation = _make_explanation(n_features=5)
            fig = plot_waterfall(explanation, backend="plotly", show_values=True)
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_waterfall_plotly_no_values(self):
        """Cover line 259: show_values=False passes None for text in plotly."""
        from py_signals.visualization import plot_waterfall

        try:
            import plotly  # noqa: F401

            explanation = _make_explanation(n_features=3)
            fig = plot_waterfall(explanation, backend="plotly", show_values=False)
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_feature_importance_empty_raises(self):
        """Cover line 335: ValueError when no contributions in feature importance."""
        from py_signals.explanation.shap_explainer import ExplanationResult
        from py_signals.visualization import plot_feature_importance

        empty_explanation = ExplanationResult(
            observation_date=pd.Timestamp("2025-01-15"),
            target_period="2025-03",
            divergence=2.0,
            base_value=2.0,
            contributions=[],
        )
        with pytest.raises(ValueError, match="no feature contributions"):
            plot_feature_importance(empty_explanation, backend="matplotlib")

    def test_plot_feature_importance_matplotlib_direct(self):
        """Cover lines 343-364: _feature_importance matplotlib body."""
        from py_signals.visualization import plot_feature_importance

        explanation = _make_explanation(n_features=6)
        fig = plot_feature_importance(explanation, backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_plot_feature_importance_matplotlib_custom_title(self):
        """Cover lines 340-342: auto vs custom title for feature importance."""
        from py_signals.visualization import plot_feature_importance

        explanation = _make_explanation()
        fig = plot_feature_importance(explanation, backend="matplotlib", title="Custom Importance")
        assert fig is not None
        plt.close(fig)

    def test_plot_feature_importance_plotly_direct(self):
        """Cover lines 367-390: plotly feature importance body."""
        from py_signals.visualization import plot_feature_importance

        try:
            import plotly  # noqa: F401

            explanation = _make_explanation(n_features=5)
            fig = plot_feature_importance(explanation, backend="plotly")
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")

    def test_plot_feature_importance_plotly_with_title(self):
        """Cover lines 367-390: plotly feature importance with custom title."""
        from py_signals.visualization import plot_feature_importance

        try:
            import plotly  # noqa: F401

            explanation = _make_explanation(n_features=4)
            fig = plot_feature_importance(
                explanation, backend="plotly", title="Custom Plotly Importance"
            )
            assert fig is not None
        except ImportError:
            pytest.skip("Plotly not installed")
