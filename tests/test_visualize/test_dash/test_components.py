"""Tests for py_visualize.dash.components modules."""

import pytest
import pandas as pd
import numpy as np

pytest.importorskip("dash")
from dash import html
import dash_bootstrap_components as dbc

from py_visualize.dash.components.filters import (
    create_dropdown,
    create_filter_row,
    create_metric_sliders,
    create_metric_selector,
    create_date_aggregation_selector,
    create_variable_selector,
)
from py_visualize.dash.components.tables import (
    create_train_test_info_table,
    create_metrics_table,
    create_coefficients_table,
    create_dynamic_table,
    create_static_metrics_table,
    create_dynamic_metrics_table,
)
from py_visualize.dash.components.traffic_lights import (
    create_traffic_light_indicator,
    create_traffic_light_table,
    create_multi_model_traffic_light_table,
)
from py_visualize.dash.components.plots import (
    create_time_series_plot,
    create_residuals_plot,
    create_multi_model_plot,
    create_multi_model_residuals_plot,
    create_residual_diagnostic_plots,
    create_cv_plot,
    create_scatterplot,
    create_partial_residual_plot,
    create_actual_vs_fitted_plot,
    create_residuals_vs_fitted_plot,
    create_acf_pacf_plot,
    THEME_EMERALD_DARK,
    THEME_EMERALD_LIGHT,
)


class TestFilterComponents:
    """Tests for filter components."""

    def test_create_dropdown_basic(self):
        """Test basic dropdown creation."""
        options = [{"label": "A", "value": "a"}, {"label": "B", "value": "b"}]
        result = create_dropdown("test-id", options, "a", "Test Label")
        assert result is not None

    def test_create_filter_row(self, sample_outputs, sample_coefficients):
        """Test filter row creation."""
        result = create_filter_row(sample_outputs, sample_coefficients, prefix="test-")
        assert result is not None

    def test_create_filter_row_multi_model(self, sample_outputs, sample_coefficients):
        """Test filter row with multi-model selection."""
        result = create_filter_row(
            sample_outputs, sample_coefficients, prefix="test-", multi_model=True
        )
        assert result is not None

    def test_create_metric_sliders(self, sample_stats):
        """Test metric sliders creation."""
        result = create_metric_sliders(sample_stats, prefix="test-")
        assert result is not None

    def test_create_metric_selector(self):
        """Test metric selector creation."""
        result = create_metric_selector(id="test-metric")
        assert result is not None

    def test_create_date_aggregation_selector(self):
        """Test date aggregation selector creation."""
        result = create_date_aggregation_selector(id="test-date-agg")
        assert result is not None

    def test_create_variable_selector(self, sample_processed_data):
        """Test variable selector creation."""
        result = create_variable_selector(
            id="test-var", processed_data=sample_processed_data, exclude_columns=["date", "split"]
        )
        assert result is not None


class TestTableComponents:
    """Tests for table components."""

    def test_create_train_test_info_table(self, single_model_outputs):
        """Test train/test info table creation."""
        result = create_train_test_info_table(single_model_outputs)
        assert result is not None

    def test_create_train_test_info_empty(self, empty_dataframe):
        """Test train/test info table with empty data."""
        result = create_train_test_info_table(empty_dataframe)
        assert result is not None

    def test_create_metrics_table(self, single_model_stats):
        """Test metrics table creation."""
        result = create_metrics_table(single_model_stats, "model_a")
        assert result is not None

    def test_create_metrics_table_empty(self, empty_dataframe):
        """Test metrics table with empty data."""
        result = create_metrics_table(empty_dataframe, "model_a")
        assert result is not None

    def test_create_coefficients_table(self, single_model_coefficients):
        """Test coefficients table creation."""
        result = create_coefficients_table(single_model_coefficients, "model_a")
        assert result is not None

    def test_create_coefficients_table_empty(self, empty_dataframe):
        """Test coefficients table with empty data."""
        result = create_coefficients_table(empty_dataframe, "model_a")
        assert result is not None

    def test_create_dynamic_table(self, single_model_outputs):
        """Test dynamic table creation."""
        result = create_dynamic_table(single_model_outputs, "model_a", "M")
        assert result is not None

    def test_create_static_metrics_table(self, sample_stats, sample_coefficients):
        """Test static metrics table creation."""
        result = create_static_metrics_table(sample_stats, sample_coefficients)
        assert result is not None

    def test_create_dynamic_metrics_table(self, sample_outputs):
        """Test dynamic metrics table creation."""
        result = create_dynamic_metrics_table(sample_outputs, "rmse", "M")
        assert result is not None


class TestTrafficLightComponents:
    """Tests for traffic light components."""

    def test_create_indicator_green(self):
        """Test green indicator creation."""
        result = create_traffic_light_indicator("green", "G")
        assert result is not None

    def test_create_indicator_yellow(self):
        """Test yellow indicator creation."""
        result = create_traffic_light_indicator("yellow", "Y")
        assert result is not None

    def test_create_indicator_red(self):
        """Test red indicator creation."""
        result = create_traffic_light_indicator("red", "R")
        assert result is not None

    def test_create_traffic_light_table(self, single_model_outputs, single_model_coefficients):
        """Test traffic light table creation."""
        result = create_traffic_light_table(
            single_model_outputs, single_model_coefficients, "model_a"
        )
        assert result is not None

    def test_create_traffic_light_table_empty(self, empty_dataframe, single_model_coefficients):
        """Test traffic light table with empty data."""
        result = create_traffic_light_table(empty_dataframe, single_model_coefficients, "model_a")
        assert result is not None

    def test_create_multi_model_traffic_light_table(self, sample_outputs, sample_coefficients):
        """Test multi-model traffic light table creation."""
        result = create_multi_model_traffic_light_table(sample_outputs, sample_coefficients)
        assert result is not None


class TestPlotComponents:
    """Tests for plot components."""

    def test_create_time_series_plot(self, single_model_outputs):
        """Test time series plot creation."""
        fig = create_time_series_plot(single_model_outputs, "model_a", "D")
        assert fig is not None
        assert hasattr(fig, "data")

    def test_create_time_series_plot_empty(self, empty_dataframe):
        """Test time series plot with empty data."""
        fig = create_time_series_plot(empty_dataframe)
        assert fig is not None

    def test_create_time_series_plot_aggregations(self, single_model_outputs):
        """Test time series plot with different aggregations."""
        for agg in ["D", "W", "M", "Q", "Y"]:
            fig = create_time_series_plot(single_model_outputs, "model_a", agg)
            assert fig is not None

    def test_create_multi_model_plot(self, sample_outputs):
        """Test multi-model plot creation."""
        models = ["model_a", "model_b"]
        fig = create_multi_model_plot(sample_outputs, models)
        assert fig is not None

    def test_create_multi_model_plot_single_model(self, single_model_outputs):
        """Test multi-model plot with single model."""
        fig = create_multi_model_plot(single_model_outputs, ["model_a"])
        assert fig is not None

    def test_create_residual_diagnostic_plots(self, single_model_outputs):
        """Test residual diagnostic plots creation."""
        fig = create_residual_diagnostic_plots(single_model_outputs, "model_a")
        assert fig is not None

    def test_create_residual_diagnostic_plots_empty(self, empty_dataframe):
        """Test residual diagnostic plots with empty data."""
        fig = create_residual_diagnostic_plots(empty_dataframe)
        assert fig is not None

    def test_create_cv_plot(self, sample_cv_results, sample_outputs):
        """Test CV plot creation."""
        fig = create_cv_plot(sample_cv_results, sample_outputs)
        assert fig is not None

    def test_create_cv_plot_empty(self, empty_dataframe, sample_outputs):
        """Test CV plot with empty CV results."""
        fig = create_cv_plot(empty_dataframe, sample_outputs)
        assert fig is not None

    def test_create_scatterplot(self, sample_processed_data):
        """Test scatterplot creation."""
        fig = create_scatterplot(sample_processed_data, "x1", "y", "split")
        assert fig is not None

    def test_create_scatterplot_empty(self, empty_dataframe):
        """Test scatterplot with empty data."""
        fig = create_scatterplot(empty_dataframe, "", "")
        assert fig is not None

    def test_create_partial_residual_plot(self):
        """Test partial residual plot creation."""
        data = pd.DataFrame(
            {
                "x1": np.random.randn(100),
                "partial_residual": np.random.randn(100),
            }
        )
        fig = create_partial_residual_plot(data, "x1")
        assert fig is not None

    def test_create_partial_residual_plot_empty(self, empty_dataframe):
        """Test partial residual plot with empty data."""
        fig = create_partial_residual_plot(empty_dataframe, "x1")
        assert fig is not None


class TestPlotThemeAwareColors:
    """Regression tests: figure-creation functions must honor the `theme` param.

    Bug: every Plotly-figure-producing function unconditionally colored traces
    from the module-level dark-theme COLORS constant, so the 'Actuals' trace
    rendered pure white (#ffffff) and was invisible against a light-theme
    background regardless of the live theme toggle.
    """

    def test_create_time_series_plot_actuals_color_matches_theme(self, single_model_outputs):
        fig_dark = create_time_series_plot(
            single_model_outputs, "model_a", "D", theme="emerald_dark"
        )
        fig_light = create_time_series_plot(single_model_outputs, "model_a", "D", theme="light")

        actuals_dark = next(tr for tr in fig_dark.data if tr.name == "Actuals")
        actuals_light = next(tr for tr in fig_light.data if tr.name == "Actuals")

        assert actuals_dark.line.color == THEME_EMERALD_DARK["actual"] == "#ffffff"
        assert actuals_light.line.color == THEME_EMERALD_LIGHT["actual"] == "#0f172a"
        assert actuals_dark.line.color != actuals_light.line.color

    def test_create_time_series_plot_default_theme_is_dark(self, single_model_outputs):
        """Omitting theme must keep the pre-existing default (backwards compatible)."""
        fig = create_time_series_plot(single_model_outputs, "model_a", "D")
        actuals = next(tr for tr in fig.data if tr.name == "Actuals")
        assert actuals.line.color == THEME_EMERALD_DARK["actual"]

    def test_create_residuals_plot_accepts_theme(self, single_model_outputs):
        fig_dark = create_residuals_plot(single_model_outputs, "model_a", "D", theme="emerald_dark")
        fig_light = create_residuals_plot(single_model_outputs, "model_a", "D", theme="light")
        assert fig_dark is not None and fig_light is not None

    def test_create_multi_model_plot_actual_color_matches_theme(self, sample_outputs):
        models = ["model_a", "model_b"]
        fig_dark = create_multi_model_plot(sample_outputs, models, theme="emerald_dark")
        fig_light = create_multi_model_plot(sample_outputs, models, theme="light")

        actual_dark = next(tr for tr in fig_dark.data if tr.name == "Actual")
        actual_light = next(tr for tr in fig_light.data if tr.name == "Actual")

        assert actual_dark.line.color == THEME_EMERALD_DARK["actual"]
        assert actual_light.line.color == THEME_EMERALD_LIGHT["actual"]

    def test_create_multi_model_residuals_plot_accepts_theme(self, single_model_outputs):
        fig = create_multi_model_residuals_plot(single_model_outputs, ["model_a"], theme="light")
        assert fig is not None

    def test_create_actual_vs_fitted_plot_actual_color_matches_theme(self, single_model_outputs):
        fig_dark = create_actual_vs_fitted_plot(
            single_model_outputs, "model_a", theme="emerald_dark"
        )
        fig_light = create_actual_vs_fitted_plot(single_model_outputs, "model_a", theme="light")

        actual_dark = next(tr for tr in fig_dark.data if tr.name == "Actual")
        actual_light = next(tr for tr in fig_light.data if tr.name == "Actual")

        assert actual_dark.line.color == THEME_EMERALD_DARK["actual"]
        assert actual_light.line.color == THEME_EMERALD_LIGHT["actual"]

    def test_create_residuals_vs_fitted_plot_accepts_theme(self, single_model_outputs):
        fig = create_residuals_vs_fitted_plot(single_model_outputs, "model_a", theme="light")
        assert fig is not None

    def test_create_acf_pacf_plot_bar_color_matches_theme(self, single_model_outputs):
        fig_dark = create_acf_pacf_plot(single_model_outputs, "model_a", theme="emerald_dark")
        fig_light = create_acf_pacf_plot(single_model_outputs, "model_a", theme="light")

        # First ACF bar (lag 0) always uses the 'actual' theme color
        assert fig_dark.data[0].marker.color == THEME_EMERALD_DARK["actual"]
        assert fig_light.data[0].marker.color == THEME_EMERALD_LIGHT["actual"]

    def test_create_cv_plot_actual_color_matches_theme(self, sample_cv_results, sample_outputs):
        fig_dark = create_cv_plot(sample_cv_results, sample_outputs, theme="emerald_dark")
        fig_light = create_cv_plot(sample_cv_results, sample_outputs, theme="light")

        actual_dark = next(tr for tr in fig_dark.data if tr.name == "Actual")
        actual_light = next(tr for tr in fig_light.data if tr.name == "Actual")

        assert actual_dark.line.color == THEME_EMERALD_DARK["actual"]
        assert actual_light.line.color == THEME_EMERALD_LIGHT["actual"]

    def test_create_scatterplot_accepts_theme(self, sample_processed_data):
        fig = create_scatterplot(sample_processed_data, "x1", "y", "split", theme="light")
        assert fig is not None

    def test_create_partial_residual_plot_split_colors_match_theme(self):
        data = pd.DataFrame(
            {
                "x1": np.random.randn(60),
                "partial_residual": np.random.randn(60),
                "split": ["train"] * 30 + ["test"] * 30,
            }
        )
        fig_dark = create_partial_residual_plot(data, "x1", theme="emerald_dark")
        fig_light = create_partial_residual_plot(data, "x1", theme="light")

        train_dark = next(tr for tr in fig_dark.data if tr.name == "Partial Residual - train")
        train_light = next(tr for tr in fig_light.data if tr.name == "Partial Residual - train")

        assert train_dark.marker.color == THEME_EMERALD_DARK["train"]
        assert train_light.marker.color == THEME_EMERALD_LIGHT["train"]
