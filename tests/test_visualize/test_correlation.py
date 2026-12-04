"""Tests for py_visualize.correlation module."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from py_visualize.correlation import plot_correlation, plot_correlation_pairs

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def numeric_df():
    """DataFrame with 5 numeric columns and known correlations."""
    rng = np.random.default_rng(42)
    n = 100
    x1 = rng.standard_normal(n)
    x2 = x1 * 0.9 + rng.standard_normal(n) * 0.1  # high positive corr with x1
    x3 = -x1 * 0.8 + rng.standard_normal(n) * 0.2  # high negative corr with x1
    x4 = rng.standard_normal(n)  # independent
    x5 = rng.standard_normal(n)  # independent
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5})


@pytest.fixture
def mixed_df(numeric_df):
    """DataFrame with numeric and non-numeric columns."""
    df = numeric_df.copy()
    df["category"] = ["a", "b"] * 50
    df["label"] = [f"row_{i}" for i in range(100)]
    return df


# ---------------------------------------------------------------------------
# plot_correlation tests
# ---------------------------------------------------------------------------


class TestPlotCorrelation:
    def test_basic_defaults(self, numeric_df):
        fig = plot_correlation(numeric_df)
        assert isinstance(fig, go.Figure)
        heatmap = fig.data[0]
        assert isinstance(heatmap, go.Heatmap)
        assert heatmap.z.shape == (5, 5)
        assert "Pearson" in fig.layout.title.text

    def test_spearman_method(self, numeric_df):
        fig = plot_correlation(numeric_df, method="spearman")
        assert "Spearman" in fig.layout.title.text

    def test_kendall_method(self, numeric_df):
        fig = plot_correlation(numeric_df, method="kendall")
        assert "Kendall" in fig.layout.title.text

    def test_column_subset(self, numeric_df):
        fig = plot_correlation(numeric_df, columns=["x1", "x2", "x3"])
        heatmap = fig.data[0]
        assert heatmap.z.shape == (3, 3)
        assert list(heatmap.x) == ["x1", "x2", "x3"]

    def test_mask_upper(self, numeric_df):
        fig = plot_correlation(numeric_df, mask_upper=True)
        z = fig.data[0].z
        # Upper triangle (above diagonal) should be NaN
        for i in range(z.shape[0]):
            for j in range(i + 1, z.shape[1]):
                assert np.isnan(z[i][j]), f"z[{i}][{j}] should be NaN"
        # Diagonal should be 1.0
        for i in range(z.shape[0]):
            assert z[i][i] == pytest.approx(1.0)

    def test_annotate_true(self, numeric_df):
        fig = plot_correlation(numeric_df, annotate=True)
        heatmap = fig.data[0]
        assert heatmap.text is not None
        assert heatmap.texttemplate == "%{text}"

    def test_annotate_false(self, numeric_df):
        fig = plot_correlation(numeric_df, annotate=False)
        heatmap = fig.data[0]
        assert heatmap.texttemplate is None

    def test_cluster(self, numeric_df):
        fig_no_cluster = plot_correlation(numeric_df, cluster=False)
        fig_cluster = plot_correlation(numeric_df, cluster=True)
        # Clustered order may differ from original
        original_labels = list(fig_no_cluster.data[0].x)
        clustered_labels = list(fig_cluster.data[0].x)
        # Both should contain the same columns (possibly reordered)
        assert sorted(original_labels) == sorted(clustered_labels)

    def test_threshold_bold(self, numeric_df):
        fig = plot_correlation(numeric_df, threshold=0.5, annotate=True)
        text = fig.data[0].text
        # At least some cells should have <b> tags (x1 vs x2 has high corr)
        has_bold = any("<b>" in cell for row in text for cell in row if cell)
        assert has_bold, "Expected bold annotations for high correlations"

    def test_custom_title(self, numeric_df):
        fig = plot_correlation(numeric_df, title="My Custom Title")
        assert fig.layout.title.text == "My Custom Title"

    def test_height_and_width(self, numeric_df):
        fig = plot_correlation(numeric_df, height=800, width=900)
        assert fig.layout.height == 800
        assert fig.layout.width == 900

    def test_width_defaults_to_height(self, numeric_df):
        fig = plot_correlation(numeric_df, height=700)
        assert fig.layout.width == 700

    def test_mixed_types_auto_filter(self, mixed_df):
        fig = plot_correlation(mixed_df)
        heatmap = fig.data[0]
        # Should only include numeric columns (5), not category/label
        assert heatmap.z.shape == (5, 5)

    def test_single_numeric_column(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
        fig = plot_correlation(df)
        assert fig.data[0].z.shape == (1, 1)

    def test_no_numeric_columns_raises(self):
        df = pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
        with pytest.raises(ValueError, match="No numeric columns"):
            plot_correlation(df)

    def test_missing_column_raises(self, numeric_df):
        with pytest.raises(ValueError, match="Columns not found"):
            plot_correlation(numeric_df, columns=["x1", "nonexistent"])

    def test_colorscale_range(self, numeric_df):
        fig = plot_correlation(numeric_df)
        heatmap = fig.data[0]
        assert heatmap.zmin == -1
        assert heatmap.zmax == 1

    def test_all_nan_column(self):
        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0],
                "y": [np.nan, np.nan, np.nan],
                "z": [3.0, 2.0, 1.0],
            }
        )
        # Should produce a figure (pandas corr handles NaN gracefully)
        fig = plot_correlation(df)
        assert isinstance(fig, go.Figure)

    def test_theme_applied(self, numeric_df):
        fig = plot_correlation(numeric_df, theme="corporate")
        # Corporate theme has white background
        assert fig.layout.paper_bgcolor == "#f8f9fa"

    def test_mask_upper_annotations_empty_for_upper(self, numeric_df):
        fig = plot_correlation(numeric_df, mask_upper=True, annotate=True)
        text = fig.data[0].text
        # Upper triangle annotations should be empty strings
        for i in range(len(text)):
            for j in range(i + 1, len(text[i])):
                assert text[i][j] == ""


# ---------------------------------------------------------------------------
# plot_correlation_pairs tests
# ---------------------------------------------------------------------------


class TestPlotCorrelationPairs:
    def test_basic_defaults(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df)
        assert isinstance(fig, go.Figure)
        bar = fig.data[0]
        assert isinstance(bar, go.Bar)
        assert bar.orientation == "h"

    def test_n_top(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, n_top=3)
        bar = fig.data[0]
        assert len(bar.x) == 3

    def test_n_top_exceeds_pairs(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]})
        # Only 1 pair possible
        fig = plot_correlation_pairs(df, n_top=10)
        bar = fig.data[0]
        assert len(bar.x) == 1

    def test_pair_labels_format(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, n_top=3)
        bar = fig.data[0]
        for label in bar.y:
            assert " vs " in label

    def test_color_by_sign(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, n_top=10)
        bar = fig.data[0]
        # Bar colors should be a sequence (one per bar)
        colors = bar.marker.color
        assert isinstance(colors, (list, tuple))
        assert len(colors) == len(bar.x)

    def test_spearman_method(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, method="spearman")
        assert "Spearman" in fig.layout.title.text

    def test_custom_title(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, title="Top Pairs")
        assert fig.layout.title.text == "Top Pairs"

    def test_single_column_raises(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError, match="At least 2 numeric columns"):
            plot_correlation_pairs(df)

    def test_mixed_types_auto_filter(self, mixed_df):
        fig = plot_correlation_pairs(mixed_df, n_top=5)
        bar = fig.data[0]
        # Should produce pairs from the 5 numeric columns only
        assert len(bar.x) == 5

    def test_sorted_by_absolute_correlation(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, n_top=10)
        bar = fig.data[0]
        # Bars are reversed (highest abs corr at top = last in array)
        abs_corrs = [abs(v) for v in bar.x]
        # Should be ascending in the array (top bar = last element = highest)
        for i in range(len(abs_corrs) - 1):
            assert abs_corrs[i] <= abs_corrs[i + 1] + 1e-10

    def test_height_and_width(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, height=700, width=900)
        assert fig.layout.height == 700
        assert fig.layout.width == 900

    def test_theme_applied(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df, theme="academic")
        assert fig.layout.paper_bgcolor == "#ffffff"

    def test_x_axis_range(self, numeric_df):
        fig = plot_correlation_pairs(numeric_df)
        assert fig.layout.xaxis.range[0] == pytest.approx(-1.05)
        assert fig.layout.xaxis.range[1] == pytest.approx(1.05)
