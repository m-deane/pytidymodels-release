"""
Tests for causal inference visualizations.
"""

import numpy as np
import pandas as pd
import pytest

from py_causal.visualizations import (
    plot_cate_distribution,
    plot_treatment_balance,
    plot_propensity_overlap,
)


@pytest.fixture
def cate_values():
    rng = np.random.default_rng(42)
    return rng.normal(3.0, 1.0, 500)


@pytest.fixture
def balance_df():
    return pd.DataFrame(
        {
            "covariate": ["X1", "X2", "X3"],
            "mean_treated": [0.05, 0.8, -0.1],
            "mean_control": [0.0, 0.5, 0.0],
            "smd": [0.05, 0.30, 0.10],
        }
    )


@pytest.fixture
def propensity_df():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame(
        {
            "propensity_score": rng.beta(2, 2, n),
            "treatment": rng.choice([0, 1], size=n),
        }
    )


class TestPlotCATEDistribution:
    def test_returns_plotly_figure(self, cate_values):
        import plotly.graph_objects as go

        fig = plot_cate_distribution(cate_values)
        assert isinstance(fig, go.Figure)

    def test_has_histogram_trace(self, cate_values):
        fig = plot_cate_distribution(cate_values)
        assert len(fig.data) >= 1
        assert fig.data[0].type == "histogram"

    def test_custom_title(self, cate_values):
        fig = plot_cate_distribution(cate_values, title="My Custom Title")
        assert fig.layout.title.text == "My Custom Title"

    def test_custom_nbins(self, cate_values):
        fig = plot_cate_distribution(cate_values, nbins=20)
        assert fig.data[0].nbinsx == 20


class TestPlotTreatmentBalance:
    def test_returns_plotly_figure(self, balance_df):
        import plotly.graph_objects as go

        fig = plot_treatment_balance(balance_df)
        assert isinstance(fig, go.Figure)

    def test_has_bar_trace(self, balance_df):
        fig = plot_treatment_balance(balance_df)
        assert len(fig.data) >= 1
        assert fig.data[0].type == "bar"

    def test_custom_threshold(self, balance_df):
        fig = plot_treatment_balance(balance_df, threshold=0.2)
        assert isinstance(fig.layout.title.text, str)


class TestPlotPropensityOverlap:
    def test_returns_plotly_figure(self, propensity_df):
        import plotly.graph_objects as go

        fig = plot_propensity_overlap(propensity_df)
        assert isinstance(fig, go.Figure)

    def test_has_two_histogram_traces(self, propensity_df):
        fig = plot_propensity_overlap(propensity_df)
        assert len(fig.data) == 2
        assert fig.data[0].type == "histogram"
        assert fig.data[1].type == "histogram"

    def test_overlay_barmode(self, propensity_df):
        fig = plot_propensity_overlap(propensity_df)
        assert fig.layout.barmode == "overlay"
