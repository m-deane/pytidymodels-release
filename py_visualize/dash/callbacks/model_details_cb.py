"""Callbacks for Model Details page (Page 1)."""

from dash import Input, Output, State
import pandas as pd
from typing import Optional, Tuple, Any

from py_visualize.dash.utils.model_ids import transform_model_ids_for_grouped_analysis
from py_visualize.dash.utils.contracts import (
    normalize_coefficient_frame,
    normalize_metric_frame,
)
from py_visualize.dash.utils.data_processing import (
    filter_data,
    aggregate_outputs_by_workflow,
    aggregate_stats_by_workflow,
    aggregate_coefficients_by_workflow,
)
from py_visualize.dash.components.tables import (
    create_model_info_table,
    create_metrics_table,
    create_coefficients_table,
    create_dynamic_table,
    create_dynamic_metrics_table,
)
from py_visualize.dash.components.traffic_lights import create_traffic_light_table
from py_visualize.dash.components.plots import create_time_series_plot, create_residuals_plot


def register_model_details_callbacks(
    app,
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    cv_results: Optional[pd.DataFrame] = None,
):
    """
    Register all callbacks for the Model Details page.

    Parameters
    ----------
    app : Dash
        Dash application instance
    outputs : pd.DataFrame
        Model outputs
    coefficients : pd.DataFrame
        Model coefficients
    stats : pd.DataFrame
        Model stats
    cv_results : pd.DataFrame, optional
        Cross-validation results for resample metrics
    """
    coefficients = normalize_coefficient_frame(coefficients)
    stats = normalize_metric_frame(stats)
    cv_results = normalize_metric_frame(cv_results)

    @app.callback(
        [
            Output("details-model-info", "children"),
            Output("details-metrics-table", "children"),
            Output("details-traffic-lights", "children"),
            Output("details-coefficients-table", "children"),
            Output("details-time-series-plot", "figure"),
            Output("details-residuals-plot", "figure"),
            Output("details-model-warning", "is_open"),
            Output("details-selected-model", "data"),
            Output("details-plot-model-name", "children"),
            Output("details-group-filter", "disabled"),  # Disable group filter when grouped
        ],
        [
            Input("details-wflow-filter", "value"),
            Input("details-model-group-filter", "value"),
            Input("details-group-filter", "value"),
            Input("details-model-filter", "value"),
            Input("details-model-type-filter", "value"),
            Input("details-split-filter", "value"),
            Input("details-year-filter", "value"),
            Input("details-month-filter", "value"),
            Input("details-plot-agg", "value"),
            Input("theme-store", "data"),
            Input("details-grouped-analysis", "value"),  # Grouped analysis mode
        ],
        prevent_initial_call=False,
    )
    def update_model_details(
        wflow_id: Optional[str],
        model_group: Optional[str],
        group: Optional[str],
        model_unique: Optional[str],
        model_type: Optional[str],
        split: Optional[str],
        year: Optional[int],
        month: Optional[int],
        plot_agg: str,  # Date frequency code (D, W, M, Q, Y, ML, S)
        theme: str = "emerald_dark",
        grouped_analysis_values: Optional[list] = None,  # Grouped analysis checkbox values
    ) -> Tuple[Any, ...]:
        """Update all Model Details page components based on filters."""

        # Check if grouped analysis is enabled (ensure boolean for disabled property)
        grouped_analysis = bool(grouped_analysis_values and "enabled" in grouped_analysis_values)

        # Check if multiple models selected (shouldn't happen with single select)
        show_warning = False
        if isinstance(model_unique, list) and len(model_unique) > 1:
            show_warning = True
            model_unique = model_unique[0] if model_unique else None
        elif isinstance(model_unique, list):
            model_unique = model_unique[0] if model_unique else None

        # When grouped analysis is enabled, aggregate across all groups
        if grouped_analysis:
            # Aggregate outputs, stats, and coefficients across groups
            agg_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")
            agg_stats = aggregate_stats_by_workflow(stats, agg_method="mean")
            agg_coefficients = aggregate_coefficients_by_workflow(coefficients, agg_method="mean")

            # Handle "All" model selection - auto-select first available model
            # Transform model_unique to aggregated format for filtering
            if model_unique == "All" or model_unique is None:
                model_unique_for_filter = None
            else:
                # Transform to aggregated format: "wflow_id | group | model" -> "wflow_id | ALL | model"
                transformed = transform_model_ids_for_grouped_analysis(model_unique)
                model_unique_for_filter = transformed[0] if transformed else None

            # Get available models from aggregated data
            if model_unique_for_filter is None:
                from py_visualize.dash.utils.data_processing import get_model_unique_values

                filtered_by_wflow = filter_data(
                    agg_outputs,
                    wflow_id=wflow_id,
                    model_group_name=model_group,
                    model_type=model_type,
                )
                available_models = get_model_unique_values(filtered_by_wflow)
                if available_models:
                    model_unique = available_models[0]
                    model_unique_for_filter = model_unique
                else:
                    model_unique = None
                    model_unique_for_filter = None

            # Filter aggregated data
            filtered_outputs = filter_data(
                agg_outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                model_unique=model_unique_for_filter,
                split=split,
                year=year,
                month=month,
            )

            filtered_coefs = filter_data(
                agg_coefficients,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                model_unique=model_unique_for_filter,
            )

            filtered_stats = filter_data(
                agg_stats,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                model_unique=model_unique_for_filter,
                split=split,
            )
        else:
            # Normal mode: filter by specific group
            # Handle "All" group selection - auto-select first available group
            # This page is for single-model deep-dive, so we need a specific group to avoid phantom traces
            group_for_filter = None if group == "All" else group

            # First filter by model_group and wflow_id to get available groups
            filtered_by_model_group = filter_data(
                outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
            )

            # If "All" group is selected, auto-select the first available group
            if group == "All" or group is None:
                if "group" in filtered_by_model_group.columns and len(filtered_by_model_group) > 0:
                    group = sorted(filtered_by_model_group["group"].unique())[0]
                    group_for_filter = group
                else:
                    group = None
                    group_for_filter = None

            # Handle "All" model selection - auto-select first available model
            # This page is for single-model deep-dive, so we need a specific model
            model_unique_for_filter = None if model_unique == "All" else model_unique

            # Filter by group to get available models
            filtered_by_group = filter_data(
                outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                group=group_for_filter,
            )

            # If "All" model_unique is selected, auto-select the first available model
            if model_unique == "All" or model_unique is None:
                # Use get_model_unique_values to get the unique IDs
                from py_visualize.dash.utils.data_processing import get_model_unique_values

                available_models = get_model_unique_values(filtered_by_group)
                if available_models:
                    model_unique = available_models[0]
                    model_unique_for_filter = model_unique
                else:
                    model_unique = None
                    model_unique_for_filter = None

            # Filter outputs with the selected model_unique AND group (prevents phantom traces)
            filtered_outputs = filter_data(
                outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                group=group_for_filter,
                model_unique=model_unique_for_filter,
                split=split,
                year=year,
                month=month,
            )

            # Filter coefficients (use group_for_filter to match the selected group)
            filtered_coefs = filter_data(
                coefficients,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                group=group_for_filter,
                model_unique=model_unique_for_filter,
            )

            # Filter stats (use group_for_filter to match the selected group)
            filtered_stats = filter_data(
                stats,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                group=group_for_filter,
                model_unique=model_unique_for_filter,
                split=split,
            )

        # Handle empty data
        if filtered_outputs.empty:
            empty_fig = create_time_series_plot(pd.DataFrame(), theme=theme)
            empty_resid_fig = create_residuals_plot(pd.DataFrame(), theme=theme)
            return (
                "No model info available",
                "No metrics available",
                "No diagnostics available",
                "No coefficients available",
                empty_fig,
                empty_resid_fig,
                show_warning,
                model_unique,
                "No model",  # Model name for plot display
                grouped_analysis,  # Disable group filter when grouped
            )

        # Extract model name from unique ID for display (use the model part after " | ")
        display_model = model_unique
        if model_unique and " | " in str(model_unique):
            display_model = model_unique.split(" | ")[-1]

        # Add "(All Groups)" suffix when grouped analysis is enabled
        if grouped_analysis:
            display_model = f"{display_model} (All Groups)"

        # Create components - pass the actual model name (not None) for display
        # Combined Model Info includes train/test dates and model metadata
        model_info = create_model_info_table(
            filtered_stats, filtered_coefs, display_model, filtered_outputs, theme=theme
        )
        metrics_table = create_metrics_table(filtered_stats, display_model, cv_results, theme=theme)
        traffic_lights = create_traffic_light_table(filtered_outputs, filtered_coefs, display_model)
        coefficients_table = create_coefficients_table(filtered_coefs, display_model, theme=theme)

        # Use plot_agg directly as date_freq code
        date_freq = plot_agg if plot_agg else "M"

        # Main time series plot (actuals vs fitted) - no residuals
        time_series_fig = create_time_series_plot(
            filtered_outputs,
            display_model,
            date_freq,
            show_residuals=False,
            height=500,
            theme=theme,
        )
        # Separate residuals plot
        residuals_fig = create_residuals_plot(
            filtered_outputs, display_model, date_freq, height=180, theme=theme
        )

        return (
            model_info,
            metrics_table,
            traffic_lights,
            coefficients_table,
            time_series_fig,
            residuals_fig,
            show_warning,
            model_unique,
            display_model,  # Model name for plot display
            grouped_analysis,  # Disable group filter when grouped
        )

    # Callback to populate model filter based on group selection
    @app.callback(
        [
            Output("details-model-filter", "options"),
            Output("details-model-filter", "value"),
        ],
        [
            Input("details-wflow-filter", "value"),
            Input("details-model-group-filter", "value"),
            Input("details-group-filter", "value"),
            Input("details-model-type-filter", "value"),
            Input("details-grouped-analysis", "value"),  # Grouped analysis mode
        ],
        prevent_initial_call=False,  # Allow initial call so grouped analysis toggle works
    )
    def update_model_options(
        wflow_id: Optional[str],
        model_group: Optional[str],
        group: Optional[str],
        model_type: Optional[str],
        grouped_analysis_values: Optional[list] = None,
    ):
        """Update model dropdown options based on group filters - uses unique IDs."""
        from py_visualize.dash.utils.data_processing import get_model_unique_values

        # Check if grouped analysis is enabled
        grouped_analysis = bool(grouped_analysis_values and "enabled" in grouped_analysis_values)

        if grouped_analysis:
            # Use aggregated data for model options
            agg_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")
            filtered = filter_data(
                agg_outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
            )
        else:
            filtered = filter_data(
                outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                group=group,
            )

        # Get unique model IDs (wflow_id | ALL | model for grouped, wflow_id | group | model for normal)
        model_unique_values = get_model_unique_values(filtered)
        if not model_unique_values:
            return [{"label": "All", "value": "All"}], "All"

        options = [{"label": "All", "value": "All"}]
        options.extend([{"label": m, "value": m} for m in model_unique_values])

        # Auto-select first model when grouped analysis changes
        default_value = model_unique_values[0] if model_unique_values else "All"

        return options, default_value

    # Callback to populate year filter based on data
    @app.callback(
        Output("details-year-filter", "options"),
        Input("details-model-filter", "value"),
        prevent_initial_call=True,
    )
    def update_year_options(model: Optional[str]):
        """Update year dropdown options."""
        if "date" not in outputs.columns:
            return [{"label": "All", "value": "All"}]

        df = outputs.copy()
        df["date"] = pd.to_datetime(df["date"])
        # Filter out NaN years before creating options
        years = df["date"].dt.year.dropna().unique()
        years = sorted([int(y) for y in years])

        options = [{"label": "All", "value": "All"}]
        options.extend([{"label": str(y), "value": y} for y in years])

        return options

    # Formula toggle callback
    @app.callback(
        Output("details-formula-collapse", "is_open"),
        Input("details-formula-toggle", "n_clicks"),
        State("details-formula-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_formula(n_clicks, is_open):
        """Toggle formula visibility."""
        if n_clicks:
            return not is_open
        return is_open

    # Dynamic table callback - separate from main update for independent aggregation
    @app.callback(
        Output("details-dynamic-table", "children"),
        [
            Input("details-selected-model", "data"),
            Input("details-table-agg", "value"),
            Input("details-wflow-filter", "value"),
            Input("details-model-group-filter", "value"),
            Input("details-group-filter", "value"),
            Input("details-model-type-filter", "value"),
            Input("details-split-filter", "value"),
            Input("details-year-filter", "value"),
            Input("details-month-filter", "value"),
            Input("theme-store", "data"),
            Input("details-grouped-analysis", "value"),  # Grouped analysis mode
        ],
        prevent_initial_call=False,
    )
    def update_dynamic_table(
        model_unique: Optional[str],
        table_agg: str,
        wflow_id: Optional[str],
        model_group: Optional[str],
        group: Optional[str],
        model_type: Optional[str],
        split: Optional[str],
        year: Optional[int],
        month: Optional[int],
        theme: str = "emerald_dark",
        grouped_analysis_values: Optional[list] = None,  # Grouped analysis checkbox values
    ):
        """Update dynamic table with separate aggregation."""
        if model_unique is None:
            return "No model selected"

        # Check if grouped analysis is enabled
        grouped_analysis = bool(grouped_analysis_values and "enabled" in grouped_analysis_values)

        if grouped_analysis:
            # Use aggregated outputs
            agg_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")

            # Transform model_unique to aggregated format for filtering
            transformed = transform_model_ids_for_grouped_analysis(model_unique)
            model_unique_for_filter = transformed[0] if transformed else None

            filtered_outputs = filter_data(
                agg_outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                model_unique=model_unique_for_filter,
                split=split,
                year=year,
                month=month,
            )
        else:
            # Handle "All" group selection - auto-select first available group
            group_for_filter = None if group == "All" else group
            if group == "All" or group is None:
                filtered_by_model_group = filter_data(
                    outputs, wflow_id=wflow_id, model_group_name=model_group, model_type=model_type
                )
                if "group" in filtered_by_model_group.columns and len(filtered_by_model_group) > 0:
                    group_for_filter = sorted(filtered_by_model_group["group"].unique())[0]

            filtered_outputs = filter_data(
                outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                group=group_for_filter,
                model_unique=model_unique,
                split=split,
                year=year,
                month=month,
            )

        if filtered_outputs.empty:
            return "No data available"

        # Extract model name from unique ID for display
        display_model = model_unique
        if model_unique and " | " in str(model_unique):
            display_model = model_unique.split(" | ")[-1]

        if grouped_analysis:
            display_model = f"{display_model} (All Groups)"

        return create_dynamic_table(
            filtered_outputs, display_model or "Unknown", table_agg, theme=theme
        )

    # Formula display callback - construct from ALL coefficient variables
    @app.callback(
        Output("details-formula-display", "children"),
        Input("details-selected-model", "data"),
        prevent_initial_call=False,
    )
    def update_formula_display(model_unique: Optional[str]):
        """Update formula display for selected model - shows ALL variables from coefficients."""
        if model_unique is None:
            return "No model selected"

        # Extract model name from unique ID for filtering
        display_model = model_unique
        if model_unique and " | " in str(model_unique):
            display_model = model_unique.split(" | ")[-1]

        # Filter coefficients by model_unique
        filtered_coefs = filter_data(coefficients, model_unique=model_unique)

        # Get response variable name from stats formula if available
        response_var = "y"
        if "metric" in stats.columns and "value" in stats.columns:
            filtered_stats = filter_data(stats, model_unique=model_unique)
            formula_rows = (
                filtered_stats[filtered_stats["metric"] == "formula"]
                if "metric" in filtered_stats.columns
                else pd.DataFrame()
            )
            if not formula_rows.empty:
                formula = formula_rows["value"].iloc[0]
                if pd.notna(formula) and formula and "~" in str(formula):
                    # Extract response variable from formula (e.g., "refinery_kbd ~ brent")
                    response_var = str(formula).split("~")[0].strip()

        # ALWAYS construct formula from ALL coefficients to show complete model specification
        if not filtered_coefs.empty and "variable" in filtered_coefs.columns:
            variables = filtered_coefs["variable"].unique().tolist()
            # Filter out intercept variations
            variables = [
                v for v in variables if v.lower() not in ["(intercept)", "intercept", "const"]
            ]
            if variables:
                # R formula syntax: response ~ var1 + var2 + var3 (single line)
                return f"{response_var} ~ {' + '.join(variables)}"

        return "Formula not available"

    # Dynamic metrics table callback - shows metrics by date aggregation
    @app.callback(
        Output("details-dynamic-metrics-table", "children"),
        [
            Input("details-selected-model", "data"),
            Input("details-table-agg", "value"),
            Input("details-metrics-selector", "value"),
            Input("details-metrics-format", "value"),
            Input("details-wflow-filter", "value"),
            Input("details-model-group-filter", "value"),
            Input("details-group-filter", "value"),
            Input("details-model-type-filter", "value"),
            Input("details-split-filter", "value"),
            Input("details-year-filter", "value"),
            Input("details-month-filter", "value"),
            Input("theme-store", "data"),
            Input("details-grouped-analysis", "value"),  # Grouped analysis mode
        ],
        prevent_initial_call=False,
    )
    def update_dynamic_metrics_table(
        model_unique: Optional[str],
        table_agg: str,
        selected_metric: str,
        metrics_format: str,
        wflow_id: Optional[str],
        model_group: Optional[str],
        group: Optional[str],
        model_type: Optional[str],
        split: Optional[str],
        year: Optional[int],
        month: Optional[int],
        theme: str = "emerald_dark",
        grouped_analysis_values: Optional[list] = None,  # Grouped analysis checkbox values
    ):
        """Update dynamic metrics table with date aggregation."""
        if model_unique is None:
            return "No model selected"

        # Check if grouped analysis is enabled
        grouped_analysis = bool(grouped_analysis_values and "enabled" in grouped_analysis_values)

        if grouped_analysis:
            # Use aggregated outputs
            agg_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")

            # Transform model_unique to aggregated format for filtering
            transformed = transform_model_ids_for_grouped_analysis(model_unique)
            model_unique_for_filter = transformed[0] if transformed else None

            filtered_outputs = filter_data(
                agg_outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                model_unique=model_unique_for_filter,
                split=split,
                year=year,
                month=month,
            )
        else:
            # Handle "All" group selection - auto-select first available group
            group_for_filter = None if group == "All" else group
            if group == "All" or group is None:
                filtered_by_model_group = filter_data(
                    outputs, wflow_id=wflow_id, model_group_name=model_group, model_type=model_type
                )
                if "group" in filtered_by_model_group.columns and len(filtered_by_model_group) > 0:
                    group_for_filter = sorted(filtered_by_model_group["group"].unique())[0]

            filtered_outputs = filter_data(
                outputs,
                wflow_id=wflow_id,
                model_group_name=model_group,
                model_type=model_type,
                group=group_for_filter,
                model_unique=model_unique,
                split=split,
                year=year,
                month=month,
            )

        if filtered_outputs.empty:
            return "No data available"

        # Use format parameter to switch between wide and long format
        return create_dynamic_metrics_table(
            filtered_outputs,
            selected_metric or "rmse",
            table_agg,
            format_type=metrics_format or "wide",
            theme=theme,
        )

    # Model ID display callback - shows the unique model ID next to the formula title
    @app.callback(
        Output("details-model-id-display", "children"),
        Input("details-selected-model", "data"),
        prevent_initial_call=False,
    )
    def update_model_id_display(model_unique: Optional[str]):
        """Display the unique model ID next to the formula title."""
        if model_unique is None:
            return "No model selected"
        return model_unique

    # Toggle callbacks for left column collapsible sections
    @app.callback(
        Output("details-model-info-collapse", "is_open"),
        Input("details-model-info-toggle", "n_clicks"),
        State("details-model-info-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_model_info(n_clicks, is_open):
        """Toggle Model Info section visibility."""
        if n_clicks:
            return not is_open
        return is_open

    @app.callback(
        Output("details-metrics-collapse", "is_open"),
        Input("details-metrics-toggle", "n_clicks"),
        State("details-metrics-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_metrics(n_clicks, is_open):
        """Toggle Metrics section visibility."""
        if n_clicks:
            return not is_open
        return is_open

    @app.callback(
        Output("details-coefficients-collapse", "is_open"),
        Input("details-coefficients-toggle", "n_clicks"),
        State("details-coefficients-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_coefficients(n_clicks, is_open):
        """Toggle Coefficients section visibility."""
        if n_clicks:
            return not is_open
        return is_open

    @app.callback(
        Output("details-traffic-lights-collapse", "is_open"),
        Input("details-traffic-lights-toggle", "n_clicks"),
        State("details-traffic-lights-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_traffic_lights(n_clicks, is_open):
        """Toggle Residual Statistical Measures section visibility."""
        if n_clicks:
            return not is_open
        return is_open

    # Toggle callback for plot section
    @app.callback(
        Output("details-plot-collapse", "is_open"),
        Input("details-plot-toggle", "n_clicks"),
        State("details-plot-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_plot(n_clicks, is_open):
        """Toggle Actuals/Fitted/Forecast plot section visibility."""
        if n_clicks:
            return not is_open
        return is_open
