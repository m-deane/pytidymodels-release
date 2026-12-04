"""Semantic dual-backend parity checks for key visualization families (R-E03)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("plotly")

import plotly.graph_objects as go

from py_signals.analysis import optimal_timing
from py_signals.visualization import (
    plot_coverage_heatmap,
    plot_divergence_heatmap,
    plot_timing_heatmap,
)


def _assert_backends(mpl_fig, ply_fig) -> None:
    assert mpl_fig is not None
    assert hasattr(mpl_fig, "axes")
    assert isinstance(ply_fig, go.Figure)
    assert len(ply_fig.data) >= 1
    plt.close(mpl_fig)


class TestBackendParity:
    """Family-level matplotlib vs plotly smoke parity."""

    def test_divergence_heatmap_parity(self, sample_panel):
        mpl = plot_divergence_heatmap(sample_panel, backend="matplotlib")
        ply = plot_divergence_heatmap(sample_panel, backend="plotly")
        _assert_backends(mpl, ply)

    def test_coverage_heatmap_parity(self, sample_panel):
        mpl = plot_coverage_heatmap(sample_panel, backend="matplotlib")
        ply = plot_coverage_heatmap(sample_panel, backend="plotly")
        _assert_backends(mpl, ply)

    def test_timing_heatmap_parity(self, sample_panel):
        analysis = optimal_timing(sample_panel, entry_horizons=range(1, 4))
        mpl = plot_timing_heatmap(analysis, backend="matplotlib")
        ply = plot_timing_heatmap(analysis, backend="plotly")
        _assert_backends(mpl, ply)
