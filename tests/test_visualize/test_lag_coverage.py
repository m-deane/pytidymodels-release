"""
Tests for plot_lag_coverage() in py_visualize/feature_coverage.py.

Covers:
- Real baked Recipe output (step_lag + step_rolling) drives the plot
- Accepting a plain DataFrame, a Recipe, and a PreparedRecipe directly
- bar vs heatmap plot_type
- Explicit columns= override
- Auto-detection finding no warm-up columns raises ValueError
- Missing/invalid columns raise ValueError
- Empty data raises ValueError
- Invalid plot_type raises ValueError
- Coverage percentages match the real NaN counts produced by py_recipes
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_visualize import plot_lag_coverage

# ---------------------------------------------------------------------------
# Shared fixtures — real py_recipes lag/rolling features
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def raw_series():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-01", periods=60, freq="D")
    sales = np.arange(60, dtype=float) + rng.normal(scale=2.0, size=60)
    return pd.DataFrame({"date": dates, "sales": sales})


@pytest.fixture(scope="module")
def lag_recipe(raw_series):
    return (
        recipe(raw_series)
        .step_lag(["sales"], lags=[1, 7, 14])
        .step_rolling(["sales"], window=7, stats=["mean", "std"])
    )


@pytest.fixture(scope="module")
def baked_features(lag_recipe, raw_series):
    return lag_recipe.prep(raw_series).bake(raw_series)


# ---------------------------------------------------------------------------
# Basic rendering against a real baked DataFrame
# ---------------------------------------------------------------------------


class TestPlotLagCoverageBasic:
    def test_returns_figure(self, baked_features):
        fig = plot_lag_coverage(baked_features)
        assert fig is not None

    def test_has_bar_trace(self, baked_features):
        fig = plot_lag_coverage(baked_features)
        assert len(fig.data) == 1
        assert fig.data[0].type == "bar"

    def test_auto_detects_warmup_columns(self, baked_features):
        fig = plot_lag_coverage(baked_features)
        plotted_features = set(fig.data[0].y)
        expected = {
            "sales_lag_1",
            "sales_lag_7",
            "sales_lag_14",
            "sales_rolling_7_mean",
            "sales_rolling_7_std",
        }
        assert plotted_features == expected
        # 'date' and 'sales' have no missing values and must be excluded
        assert "sales" not in plotted_features
        assert "date" not in plotted_features

    def test_coverage_matches_real_nan_counts(self, baked_features):
        fig = plot_lag_coverage(baked_features)
        n = len(baked_features)
        by_feature = dict(zip(fig.data[0].y, fig.data[0].x))
        for col in ("sales_lag_1", "sales_lag_7", "sales_lag_14"):
            expected_pct = round(100.0 * baked_features[col].notna().sum() / n, 2)
            assert by_feature[col] == pytest.approx(expected_pct)

    def test_lag_14_has_lowest_coverage(self, baked_features):
        """The longest lag warms up the most rows, so it has the lowest coverage."""
        fig = plot_lag_coverage(baked_features)
        by_feature = dict(zip(fig.data[0].y, fig.data[0].x))
        assert by_feature["sales_lag_14"] < by_feature["sales_lag_1"]
        assert by_feature["sales_lag_14"] < by_feature["sales_lag_7"]

    def test_custom_title(self, baked_features):
        fig = plot_lag_coverage(baked_features, title="Warm-up Coverage")
        assert "Warm-up Coverage" in str(fig.layout.title.text)

    def test_default_title_includes_row_count(self, baked_features):
        fig = plot_lag_coverage(baked_features)
        assert str(len(baked_features)) in str(fig.layout.title.text)


# ---------------------------------------------------------------------------
# plot_type variants
# ---------------------------------------------------------------------------


class TestPlotLagCoveragePlotType:
    def test_heatmap_returns_heatmap_trace(self, baked_features):
        fig = plot_lag_coverage(baked_features, plot_type="heatmap")
        assert len(fig.data) == 1
        assert fig.data[0].type == "heatmap"

    def test_heatmap_shape_matches_rows_and_features(self, baked_features):
        fig = plot_lag_coverage(baked_features, plot_type="heatmap")
        z = np.array(fig.data[0].z)
        assert z.shape[1] == len(baked_features)
        assert z.shape[0] == len(fig.data[0].y)

    def test_invalid_plot_type_raises(self, baked_features):
        with pytest.raises(ValueError, match="plot_type"):
            plot_lag_coverage(baked_features, plot_type="scatter")


# ---------------------------------------------------------------------------
# Accepting Recipe / PreparedRecipe directly
# ---------------------------------------------------------------------------


class TestPlotLagCoverageRecipeInputs:
    def test_accepts_recipe_with_template(self, lag_recipe):
        fig = plot_lag_coverage(lag_recipe)
        assert fig is not None
        assert len(fig.data) == 1

    def test_accepts_prepared_recipe(self, lag_recipe, raw_series):
        prepared = lag_recipe.prep(raw_series)
        fig = plot_lag_coverage(prepared)
        assert fig is not None
        assert len(fig.data) == 1

    def test_recipe_without_template_raises(self):
        bare_recipe = recipe().step_lag(["sales"], lags=[1])
        with pytest.raises(ValueError, match="template"):
            plot_lag_coverage(bare_recipe)

    def test_invalid_type_raises_type_error(self):
        with pytest.raises(TypeError):
            plot_lag_coverage([1, 2, 3])


# ---------------------------------------------------------------------------
# columns= override
# ---------------------------------------------------------------------------


class TestPlotLagCoverageColumnsOverride:
    def test_explicit_columns_subset(self, baked_features):
        fig = plot_lag_coverage(baked_features, columns=["sales_lag_1", "sales_lag_14"])
        assert set(fig.data[0].y) == {"sales_lag_1", "sales_lag_14"}

    def test_explicit_columns_including_fully_populated(self, baked_features):
        """Explicit columns= bypasses auto-detection, so a 0%-missing column is allowed."""
        fig = plot_lag_coverage(baked_features, columns=["sales", "sales_lag_7"])
        by_feature = dict(zip(fig.data[0].y, fig.data[0].x))
        assert by_feature["sales"] == 100.0

    def test_unknown_column_raises(self, baked_features):
        with pytest.raises(ValueError, match="not found"):
            plot_lag_coverage(baked_features, columns=["no_such_column"])


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


class TestPlotLagCoverageValidation:
    def test_no_warmup_columns_raises(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        with pytest.raises(ValueError, match="No columns with missing values"):
            plot_lag_coverage(df)

    def test_empty_dataframe_raises(self):
        df = pd.DataFrame({"a": pd.Series([], dtype=float)})
        with pytest.raises(ValueError, match="no rows"):
            plot_lag_coverage(df)
