"""Tests for plot_timing_heatmap and TimingAnalysis.plot_heatmap."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from py_signals.analysis import optimal_timing
from py_signals.exceptions import ConfigurationError
from py_signals.visualization import plot_timing_heatmap

pytest.importorskip("matplotlib")


class TestPlotTimingHeatmap:
    """Dual-backend coverage for the timing heatmap."""

    def test_matplotlib_from_analysis(self, sample_panel):
        analysis = optimal_timing(sample_panel, entry_horizons=range(1, 5))
        fig = plot_timing_heatmap(analysis, backend="matplotlib")
        assert fig is not None
        assert hasattr(fig, "axes")
        plt.close(fig)

    def test_matplotlib_from_panel(self, sample_panel):
        fig = plot_timing_heatmap(
            sample_panel,
            backend="matplotlib",
            entry_horizons=range(1, 4),
        )
        assert fig is not None
        plt.close(fig)

    def test_method_wrapper(self, sample_panel):
        analysis = optimal_timing(sample_panel, entry_horizons=range(1, 4))
        fig = analysis.plot_heatmap(backend="matplotlib")
        assert fig is not None
        plt.close(fig)

    def test_unknown_metric_raises(self, sample_panel):
        analysis = optimal_timing(sample_panel, entry_horizons=range(1, 4))
        with pytest.raises(ConfigurationError, match="Unknown timing metrics"):
            plot_timing_heatmap(
                analysis,
                metrics=["not_a_real_metric"],
                backend="matplotlib",
            )

    def test_invalid_input_raises(self):
        with pytest.raises(ConfigurationError, match="TimingAnalysis or DivergencePanel"):
            plot_timing_heatmap("not-a-panel", backend="matplotlib")

    def test_plotly_backend(self, sample_panel):
        pytest.importorskip("plotly")
        import plotly.graph_objects as go

        analysis = optimal_timing(sample_panel, entry_horizons=range(1, 4))
        fig = plot_timing_heatmap(analysis, backend="plotly")
        assert isinstance(fig, go.Figure)
