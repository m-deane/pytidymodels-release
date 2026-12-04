"""Tests for py_visualize.dash.app module."""

import pytest
import pandas as pd
import numpy as np

pytest.importorskip("dash")
from dash import Dash


class TestCreateDashboard:
    """Tests for create_dashboard function."""

    def test_import(self):
        """Test that create_dashboard can be imported."""
        from py_visualize.dash import create_dashboard

        assert create_dashboard is not None

    def test_create_dashboard_basic(self, sample_outputs, sample_coefficients, sample_stats):
        """Test basic dashboard creation."""
        from py_visualize.dash import create_dashboard

        app = create_dashboard(
            outputs=sample_outputs,
            coefficients=sample_coefficients,
            stats=sample_stats,
        )
        assert isinstance(app, Dash)

    def test_create_dashboard_with_title(self, sample_outputs, sample_coefficients, sample_stats):
        """Test dashboard creation with custom title."""
        from py_visualize.dash import create_dashboard

        app = create_dashboard(
            outputs=sample_outputs,
            coefficients=sample_coefficients,
            stats=sample_stats,
            title="Test Dashboard",
        )
        assert app.title == "Test Dashboard"

    def test_create_dashboard_with_processed_data(
        self, sample_outputs, sample_coefficients, sample_stats, sample_processed_data
    ):
        """Test dashboard creation with processed data."""
        from py_visualize.dash import create_dashboard

        app = create_dashboard(
            outputs=sample_outputs,
            coefficients=sample_coefficients,
            stats=sample_stats,
            processed_data=sample_processed_data,
        )
        assert isinstance(app, Dash)

    def test_create_dashboard_with_cv_results(
        self, sample_outputs, sample_coefficients, sample_stats, sample_cv_results
    ):
        """Test dashboard creation with CV results."""
        from py_visualize.dash import create_dashboard

        app = create_dashboard(
            outputs=sample_outputs,
            coefficients=sample_coefficients,
            stats=sample_stats,
            cv_results=sample_cv_results,
        )
        assert isinstance(app, Dash)

    def test_create_dashboard_full(
        self,
        sample_outputs,
        sample_coefficients,
        sample_stats,
        sample_processed_data,
        sample_cv_results,
    ):
        """Test dashboard creation with all optional parameters."""
        from py_visualize.dash import create_dashboard

        app = create_dashboard(
            outputs=sample_outputs,
            coefficients=sample_coefficients,
            stats=sample_stats,
            processed_data=sample_processed_data,
            cv_results=sample_cv_results,
            title="Full Test Dashboard",
            debug=False,
        )
        assert isinstance(app, Dash)

    def test_dashboard_has_layout(self, sample_outputs, sample_coefficients, sample_stats):
        """Test that dashboard has a layout."""
        from py_visualize.dash import create_dashboard

        app = create_dashboard(
            outputs=sample_outputs,
            coefficients=sample_coefficients,
            stats=sample_stats,
        )
        assert app.layout is not None

    def test_dashboard_has_callbacks(self, sample_outputs, sample_coefficients, sample_stats):
        """Test that dashboard has registered callbacks."""
        from py_visualize.dash import create_dashboard

        app = create_dashboard(
            outputs=sample_outputs,
            coefficients=sample_coefficients,
            stats=sample_stats,
        )
        # Callbacks are registered via callback_map
        assert hasattr(app, "callback_map")


class TestLayoutImports:
    """Tests for layout imports."""

    def test_model_details_layout_import(self):
        """Test model details layout can be imported."""
        from py_visualize.dash.layouts.model_details import create_model_details_layout

        assert create_model_details_layout is not None

    def test_model_exploration_layout_import(self):
        """Test model exploration layout can be imported."""
        from py_visualize.dash.layouts.model_exploration import create_model_exploration_layout

        assert create_model_exploration_layout is not None


class TestCallbackImports:
    """Tests for callback imports."""

    def test_model_details_callbacks_import(self):
        """Test model details callbacks can be imported."""
        from py_visualize.dash.callbacks.model_details_cb import register_model_details_callbacks

        assert register_model_details_callbacks is not None

    def test_model_exploration_callbacks_import(self):
        """Test model exploration callbacks can be imported."""
        from py_visualize.dash.callbacks.model_exploration_cb import (
            register_model_exploration_callbacks,
        )

        assert register_model_exploration_callbacks is not None


class TestUtilityImports:
    """Tests for utility imports."""

    def test_data_processing_imports(self):
        """Test data processing utilities can be imported."""
        from py_visualize.dash.utils.data_processing import (
            filter_data,
            aggregate_by_date,
            pivot_outputs_to_wide,
            get_train_test_dates,
            calculate_partial_residuals,
        )

        assert all(
            [
                filter_data,
                aggregate_by_date,
                pivot_outputs_to_wide,
                get_train_test_dates,
                calculate_partial_residuals,
            ]
        )

    def test_metrics_imports(self):
        """Test metrics utilities can be imported."""
        from py_visualize.dash.utils.metrics import (
            calculate_rmse,
            calculate_mae,
            calculate_smape,
            calculate_r_squared,
            calculate_mda,
            calculate_dynamic_metrics,
        )

        assert all(
            [
                calculate_rmse,
                calculate_mae,
                calculate_smape,
                calculate_r_squared,
                calculate_mda,
                calculate_dynamic_metrics,
            ]
        )

    def test_diagnostics_imports(self):
        """Test diagnostics utilities can be imported."""
        from py_visualize.dash.utils.diagnostics import (
            calculate_durbin_watson,
            calculate_shapiro_wilk,
            calculate_traffic_lights,
            get_traffic_light_color,
        )

        assert all(
            [
                calculate_durbin_watson,
                calculate_shapiro_wilk,
                calculate_traffic_lights,
                get_traffic_light_color,
            ]
        )


class TestComponentImports:
    """Tests for component imports."""

    def test_filter_imports(self):
        """Test filter components can be imported."""
        from py_visualize.dash.components.filters import (
            create_dropdown,
            create_filter_row,
            create_metric_sliders,
        )

        assert all([create_dropdown, create_filter_row, create_metric_sliders])

    def test_table_imports(self):
        """Test table components can be imported."""
        from py_visualize.dash.components.tables import (
            create_train_test_info_table,
            create_metrics_table,
            create_coefficients_table,
        )

        assert all([create_train_test_info_table, create_metrics_table, create_coefficients_table])

    def test_plot_imports(self):
        """Test plot components can be imported."""
        from py_visualize.dash.components.plots import (
            create_time_series_plot,
            create_multi_model_plot,
            create_residual_diagnostic_plots,
        )

        assert all(
            [create_time_series_plot, create_multi_model_plot, create_residual_diagnostic_plots]
        )

    def test_traffic_light_imports(self):
        """Test traffic light components can be imported."""
        from py_visualize.dash.components.traffic_lights import (
            create_traffic_light_indicator,
            create_traffic_light_table,
        )

        assert all([create_traffic_light_indicator, create_traffic_light_table])
