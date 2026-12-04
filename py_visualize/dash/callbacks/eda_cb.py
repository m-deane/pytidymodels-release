"""EDA tab callbacks for the dashboard."""

from dash import Input, Output, State, html, dcc, no_update, ALL
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate
import pandas as pd
from typing import Optional, List, Dict
import plotly.graph_objects as go

from py_visualize.dash.components.eda_plots import (
    # Beginner plots
    create_eda_histogram,
    create_eda_bar,
    create_eda_line,
    create_eda_scatter,
    create_eda_box,
    # Intermediate plots
    create_eda_violin,
    create_eda_density,
    create_eda_heatmap,
    create_eda_pairplot,
    create_eda_strip,
    # Advanced plots
    create_eda_regression,
    create_eda_residual,
    create_eda_qq,
    create_eda_joint,
    create_eda_contour,
    create_eda_hexbin,
    # Summary
    create_variable_summary,
)
from py_visualize.dash.components.plots import apply_theme
from py_visualize.dash.utils.eda_utils import (
    extract_datetime_features,
    PLOT_CAPABILITIES,
    get_plot_description,
    get_plot_best_for,
    compute_correlation_with_pvalue,
)

# Plot type to function mapping
PLOT_FUNCTIONS = {
    # Beginner
    "histogram": create_eda_histogram,
    "bar": create_eda_bar,
    "line": create_eda_line,
    "scatter": create_eda_scatter,
    "box": create_eda_box,
    # Intermediate
    "violin": create_eda_violin,
    "density": create_eda_density,
    "heatmap": create_eda_heatmap,
    "pairplot": create_eda_pairplot,
    "strip": create_eda_strip,
    # Advanced
    "regression": create_eda_regression,
    "residual": create_eda_residual,
    "qq": create_eda_qq,
    "joint": create_eda_joint,
    "contour": create_eda_contour,
    "hexbin": create_eda_hexbin,
}

# Plot type display names
PLOT_NAMES = {
    "histogram": "Histogram",
    "bar": "Bar Chart",
    "line": "Line Chart",
    "scatter": "Scatter Plot",
    "box": "Box Plot",
    "violin": "Violin Plot",
    "density": "Density Plot (KDE)",
    "heatmap": "Correlation Heatmap",
    "pairplot": "Pair Plot",
    "strip": "Strip Plot",
    "regression": "Regression Plot",
    "residual": "Residual Plot",
    "qq": "Q-Q Plot",
    "joint": "Joint Plot",
    "contour": "Contour Plot",
    "hexbin": "Hexbin Plot",
}

# Plots that require only X variable
X_ONLY_PLOTS = ["histogram", "density", "qq"]

# Plots that work without X variable (categorical Y)
Y_ONLY_PLOTS = ["box", "violin", "strip"]

# Plots that need special handling
SPECIAL_PLOTS = ["heatmap", "pairplot"]


def register_eda_callbacks(
    app,
    processed_data: Optional[pd.DataFrame] = None,
):
    """
    Register EDA tab callbacks.

    Parameters
    ----------
    app : Dash
        Dash application instance
    processed_data : pd.DataFrame, optional
        Processed data for EDA
    """
    # Enhance data with datetime features
    enhanced_data = processed_data
    datetime_derivatives = []

    if processed_data is not None and not processed_data.empty:
        datetime_cols = processed_data.select_dtypes(include=["datetime64"]).columns.tolist()
        if datetime_cols:
            enhanced_data, datetime_derivatives = extract_datetime_features(
                processed_data, datetime_cols
            )

    # Callback to update plot description based on selected plot type
    @app.callback(
        Output("eda-plot-description", "children"),
        Input("eda-selected-plot-type", "data"),
    )
    def update_plot_description(plot_type: str):
        """Update the plot description tooltip."""
        if not plot_type:
            return ""
        description = get_plot_description(plot_type)
        best_for = get_plot_best_for(plot_type)
        return f"{description}. Best for: {best_for}"

    # Callback to update capability badges
    @app.callback(
        Output("eda-color-badge", "children"),
        Output("eda-facet-badge", "children"),
        Input("eda-selected-plot-type", "data"),
    )
    def update_capability_badges(plot_type: str):
        """Update badges showing if color/facet are supported."""
        caps = PLOT_CAPABILITIES.get(plot_type, {})

        color_badge = ""
        if caps.get("supports_color", False):
            color_badge = dbc.Badge("✓ supported", color="success", pill=True)
        else:
            color_badge = dbc.Badge("not available", color="secondary", pill=True)

        facet_badge = ""
        if caps.get("supports_facet", False):
            facet_badge = dbc.Badge("✓ supported", color="success", pill=True)
        else:
            facet_badge = dbc.Badge("not available", color="secondary", pill=True)

        return color_badge, facet_badge

    # Callback to update sample indicator
    @app.callback(
        Output("eda-sample-indicator", "children"),
        Input("eda-selected-plot-type", "data"),
    )
    def update_sample_indicator(plot_type: str):
        """Update the sample size indicator."""
        if enhanced_data is None or enhanced_data.empty:
            return ""

        n_rows = len(enhanced_data)
        # Large dataset threshold
        if n_rows > 5000:
            return dbc.Alert(
                [
                    html.I(className="fas fa-info-circle me-1"),
                    f"Large dataset ({n_rows:,} rows). Some plots may auto-sample for performance.",
                ],
                color="info",
                className="py-1 px-2 mb-2",
                style={"fontSize": "11px"},
            )
        return ""

    # Callback to update stats badge (correlation, R², etc.)
    @app.callback(
        Output("eda-stats-badge", "children"),
        Input("eda-selected-plot-type", "data"),
        Input("eda-x-variable", "value"),
        Input("eda-y-variable", "value"),
    )
    def update_stats_badge(plot_type: str, x_var: Optional[str], y_var: Optional[str]):
        """Update statistical annotation badge."""
        if enhanced_data is None or enhanced_data.empty:
            return ""

        # Only show for plots that benefit from correlation stats
        correlation_plots = ["scatter", "regression", "line", "joint", "contour", "hexbin"]

        if plot_type in correlation_plots and x_var and y_var:
            stats = compute_correlation_with_pvalue(enhanced_data, x_var, y_var)
            if stats.get("r") is not None:
                r = stats["r"]
                r2 = stats["r_squared"]
                p = stats["p_value"]

                # Color code by significance
                badge_color = "success" if p < 0.05 else "warning" if p < 0.1 else "secondary"

                return dbc.Badge(
                    f"r={r:.3f}, R²={r2:.3f}, p={p:.4f}",
                    color=badge_color,
                    pill=True,
                    style={"fontSize": "10px"},
                )

        return ""

    # Callback to unify plot type selection across tabs
    @app.callback(
        Output("eda-selected-plot-type", "data"),
        Output("eda-plot-type-beginner", "value"),
        Output("eda-plot-type-intermediate", "value"),
        Output("eda-plot-type-advanced", "value"),
        Input("eda-plot-type-beginner", "value"),
        Input("eda-plot-type-intermediate", "value"),
        Input("eda-plot-type-advanced", "value"),
        State("eda-skill-tabs", "active_tab"),
        prevent_initial_call=True,
    )
    def unify_plot_type_selection(
        beginner_val: Optional[str],
        intermediate_val: Optional[str],
        advanced_val: Optional[str],
        active_tab: str,
    ):
        """
        Ensure only one plot type is selected across all tabs.
        Clear other tabs when a selection is made.
        """
        # Determine which tab triggered the callback
        if active_tab == "tab-beginner" and beginner_val:
            return beginner_val, beginner_val, None, None
        elif active_tab == "tab-intermediate" and intermediate_val:
            return intermediate_val, None, intermediate_val, None
        elif active_tab == "tab-advanced" and advanced_val:
            return advanced_val, None, None, advanced_val

        # Default case
        return no_update, no_update, no_update, no_update

    # Callback to update plot options based on plot type (using pattern matching IDs)
    @app.callback(
        Output("eda-plot-options", "children"),
        Input("eda-selected-plot-type", "data"),
        State("eda-column-info", "data"),
    )
    def update_plot_options(plot_type: str, column_info: Dict):
        """
        Update the plot options panel based on selected plot type.
        Uses pattern-matching IDs for dynamic options.
        """
        # Get numeric columns for size variable dropdown
        numeric_cols = column_info.get("numeric", []) if column_info else []
        size_options = [{"label": col, "value": col} for col in numeric_cols]

        if plot_type == "histogram":
            return [
                html.Label("Number of Bins", className="section-label"),
                dcc.Slider(
                    id={"type": "eda-dynamic-option", "id": "histogram-bins"},
                    min=5,
                    max=100,
                    step=5,
                    value=30,
                    marks={5: "5", 25: "25", 50: "50", 75: "75", 100: "100"},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ]

        elif plot_type == "bar":
            return [
                html.Label("Aggregation Function", className="section-label"),
                dcc.Dropdown(
                    id={"type": "eda-dynamic-option", "id": "bar-agg"},
                    options=[
                        {"label": "Mean", "value": "mean"},
                        {"label": "Sum", "value": "sum"},
                        {"label": "Count", "value": "count"},
                        {"label": "Median", "value": "median"},
                    ],
                    value="mean",
                    clearable=False,
                    className="mb-2",
                    style={"fontSize": "12px"},
                ),
            ]

        elif plot_type == "scatter":
            return [
                html.Label("Trendline", className="section-label"),
                dcc.Dropdown(
                    id={"type": "eda-dynamic-option", "id": "scatter-trendline"},
                    options=[
                        {"label": "None", "value": "none"},
                        {"label": "OLS (Linear)", "value": "ols"},
                        {"label": "LOWESS (Smooth)", "value": "lowess"},
                    ],
                    value="none",
                    clearable=False,
                    className="mb-2",
                    style={"fontSize": "12px"},
                ),
                html.Label("Size Variable (optional)", className="section-label mt-2"),
                dcc.Dropdown(
                    id={"type": "eda-dynamic-option", "id": "scatter-size"},
                    options=size_options,
                    value=None,
                    clearable=True,
                    placeholder="Select size variable...",
                    className="mb-2",
                    style={"fontSize": "12px"},
                ),
            ]

        elif plot_type in ["box", "violin"]:
            return [
                dbc.Checklist(
                    id={"type": "eda-dynamic-option", "id": "box-options"},
                    options=[
                        {"label": " Show Points", "value": "points"},
                    ],
                    value=[],
                    inline=True,
                    style={"fontSize": "12px"},
                ),
            ]

        elif plot_type == "heatmap":
            return [
                html.Label("Correlation Method", className="section-label"),
                dcc.Dropdown(
                    id={"type": "eda-dynamic-option", "id": "heatmap-method"},
                    options=[
                        {"label": "Pearson", "value": "pearson"},
                        {"label": "Spearman", "value": "spearman"},
                        {"label": "Kendall", "value": "kendall"},
                    ],
                    value="pearson",
                    clearable=False,
                    className="mb-2",
                    style={"fontSize": "12px"},
                ),
            ]

        elif plot_type == "pairplot":
            return [
                html.Label("Max Variables", className="section-label"),
                dcc.Slider(
                    id={"type": "eda-dynamic-option", "id": "pairplot-maxvars"},
                    min=2,
                    max=8,
                    step=1,
                    value=5,
                    marks={2: "2", 4: "4", 6: "6", 8: "8"},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ]

        elif plot_type == "hexbin":
            return [
                html.Label("Grid Size", className="section-label"),
                dcc.Slider(
                    id={"type": "eda-dynamic-option", "id": "hexbin-gridsize"},
                    min=10,
                    max=50,
                    step=5,
                    value=20,
                    marks={10: "10", 20: "20", 30: "30", 40: "40", 50: "50"},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ]

        else:
            # Default: no special options - but still need a pattern-matched element
            return [
                html.P(
                    "No additional options for this plot type.",
                    className="text-muted",
                    style={"fontSize": "11px", "fontStyle": "italic"},
                ),
                # Hidden store to ensure pattern matching works
                dcc.Store(id={"type": "eda-dynamic-option", "id": "placeholder"}, data=None),
            ]

    # Main plot update callback with dynamic options
    @app.callback(
        Output("eda-main-plot", "figure"),
        Output("eda-plot-title", "children"),
        Input("eda-selected-plot-type", "data"),
        Input("eda-x-variable", "value"),
        Input("eda-y-variable", "value"),
        Input("eda-color-variable", "value"),
        Input("eda-facet-variable", "value"),
        Input({"type": "eda-dynamic-option", "id": ALL}, "value"),
        State({"type": "eda-dynamic-option", "id": ALL}, "id"),
        State("eda-column-info", "data"),
    )
    def update_eda_plot(
        plot_type: str,
        x_var: Optional[str],
        y_var: Optional[str],
        color_var: Optional[str],
        facet_var: Optional[str],
        dynamic_values: List,
        dynamic_ids: List,
        column_info: Dict,
    ):
        """
        Update the main EDA plot based on selections.
        """
        # Build dynamic options dict from pattern-matched inputs
        dynamic_options = {}
        for id_dict, value in zip(dynamic_ids, dynamic_values):
            if id_dict and "id" in id_dict:
                dynamic_options[id_dict["id"]] = value

        if enhanced_data is None or enhanced_data.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No processed data available. Pass processed_data to create_dashboard().",
                showarrow=False,
                font=dict(size=14, color="#f59e0b"),
            )
            fig.update_layout(height=550)
            return apply_theme(fig), "No Data"

        plot_name = PLOT_NAMES.get(plot_type, plot_type.title())

        # Validate required variables based on plot type
        if plot_type in X_ONLY_PLOTS:
            if not x_var:
                fig = go.Figure()
                fig.add_annotation(
                    text=f"Please select an X variable for {plot_name}",
                    showarrow=False,
                    font=dict(size=14, color="#f59e0b"),
                )
                fig.update_layout(height=550)
                return apply_theme(fig), plot_name

        elif plot_type in SPECIAL_PLOTS:
            # Heatmap and pairplot don't need specific variables
            pass

        elif plot_type not in Y_ONLY_PLOTS:
            # Most plots need both X and Y
            if not x_var or not y_var:
                fig = go.Figure()
                fig.add_annotation(
                    text=f"Please select both X and Y variables for {plot_name}",
                    showarrow=False,
                    font=dict(size=14, color="#f59e0b"),
                )
                fig.update_layout(height=550)
                return apply_theme(fig), plot_name

        # Get capability info for this plot type
        caps = PLOT_CAPABILITIES.get(plot_type, {})

        # Only pass color/facet if supported by this plot type
        effective_color = color_var if caps.get("supports_color", False) else None
        effective_facet = facet_var if caps.get("supports_facet", False) else None

        # Create the plot
        try:
            if plot_type == "histogram":
                nbins = dynamic_options.get("histogram-bins", 30)
                fig = create_eda_histogram(
                    enhanced_data,
                    x_var,
                    effective_color,
                    effective_facet,
                    nbins=nbins,
                )

            elif plot_type == "bar":
                agg_func = dynamic_options.get("bar-agg", "mean")
                fig = create_eda_bar(
                    enhanced_data,
                    x_var,
                    y_var,
                    effective_color,
                    effective_facet,
                    agg_func=agg_func,
                )

            elif plot_type == "line":
                fig = create_eda_line(
                    enhanced_data,
                    x_var,
                    y_var,
                    effective_color,
                    effective_facet,
                )

            elif plot_type == "scatter":
                trendline = dynamic_options.get("scatter-trendline", "none")
                trendline = None if trendline == "none" else trendline
                size_var = dynamic_options.get("scatter-size", None)
                fig = create_eda_scatter(
                    enhanced_data,
                    x_var,
                    y_var,
                    effective_color,
                    size_var=size_var,
                    facet_var=effective_facet,
                    trendline=trendline,
                )

            elif plot_type == "box":
                box_options = dynamic_options.get("box-options", [])
                show_points = "points" in box_options if box_options else False
                fig = create_eda_box(
                    enhanced_data,
                    x_var,
                    y_var,
                    effective_color,
                    effective_facet,
                    show_points=show_points,
                )

            elif plot_type == "violin":
                box_options = dynamic_options.get("box-options", [])
                show_points = "points" in box_options if box_options else False
                fig = create_eda_violin(
                    enhanced_data,
                    x_var,
                    y_var,
                    effective_color,
                    effective_facet,
                    show_box=True,
                )

            elif plot_type == "density":
                fig = create_eda_density(
                    enhanced_data,
                    x_var,
                    effective_color,
                    effective_facet,
                )

            elif plot_type == "heatmap":
                numeric_vars = column_info.get("numeric", [])
                method = dynamic_options.get("heatmap-method", "pearson")
                fig = create_eda_heatmap(
                    enhanced_data,
                    variables=numeric_vars,
                    method=method,
                )

            elif plot_type == "pairplot":
                numeric_vars = column_info.get("numeric", [])
                max_vars = dynamic_options.get("pairplot-maxvars", 5)
                fig = create_eda_pairplot(
                    enhanced_data,
                    variables=numeric_vars,
                    color_var=effective_color,
                    max_vars=max_vars,
                )

            elif plot_type == "strip":
                fig = create_eda_strip(
                    enhanced_data,
                    x_var,
                    y_var,
                    effective_color,
                    effective_facet,
                )

            elif plot_type == "regression":
                fig = create_eda_regression(
                    enhanced_data,
                    x_var,
                    y_var,
                    effective_color,
                    effective_facet,
                )

            elif plot_type == "residual":
                fig = create_eda_residual(
                    enhanced_data,
                    x_var,
                    y_var,
                )

            elif plot_type == "qq":
                fig = create_eda_qq(
                    enhanced_data,
                    x_var,
                )

            elif plot_type == "joint":
                fig = create_eda_joint(
                    enhanced_data,
                    x_var,
                    y_var,
                )

            elif plot_type == "contour":
                fig = create_eda_contour(
                    enhanced_data,
                    x_var,
                    y_var,
                )

            elif plot_type == "hexbin":
                gridsize = dynamic_options.get("hexbin-gridsize", 20)
                fig = create_eda_hexbin(
                    enhanced_data,
                    x_var,
                    y_var,
                    gridsize=gridsize,
                )

            else:
                fig = go.Figure()
                fig.add_annotation(
                    text=f"Plot type '{plot_type}' not implemented yet",
                    showarrow=False,
                )
                fig.update_layout(height=550)
                fig = apply_theme(fig)

        except Exception as e:
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error creating plot: {str(e)}",
                showarrow=False,
                font=dict(size=12, color="#ef4444"),
            )
            fig.update_layout(height=550)
            fig = apply_theme(fig)

        return fig, plot_name

    # Summary statistics callback
    @app.callback(
        Output("eda-summary-stats", "children"),
        Input("eda-x-variable", "value"),
        Input("eda-y-variable", "value"),
    )
    def update_summary_stats(
        x_var: Optional[str],
        y_var: Optional[str],
    ):
        """
        Update summary statistics for selected variables.
        """
        if enhanced_data is None or enhanced_data.empty:
            return html.P("No data available", className="text-muted")

        summary_df = create_variable_summary(enhanced_data, x_var, y_var)

        if summary_df.empty:
            return html.P("Select variables to see summary statistics", className="text-muted")

        # Create table from summary
        return dbc.Table.from_dataframe(
            summary_df,
            striped=True,
            bordered=True,
            hover=True,
            responsive=True,
            className="table-dark table-sm",
            style={"fontSize": "11px"},
        )

    # Summary collapse toggle
    @app.callback(
        Output("eda-summary-collapse", "is_open"),
        Output("eda-summary-toggle", "children"),
        Input("eda-summary-toggle", "n_clicks"),
        State("eda-summary-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_summary_collapse(n_clicks: int, is_open: bool):
        """Toggle the summary stats collapse."""
        if n_clicks:
            new_state = not is_open
            button_text = "Hide" if new_state else "Show"
            return new_state, button_text
        return is_open, "Hide"

    # Reset button callback
    @app.callback(
        Output("eda-x-variable", "value", allow_duplicate=True),
        Output("eda-y-variable", "value", allow_duplicate=True),
        Output("eda-color-variable", "value", allow_duplicate=True),
        Output("eda-facet-variable", "value", allow_duplicate=True),
        Output("eda-selected-plot-type", "data", allow_duplicate=True),
        Output("eda-plot-type-beginner", "value", allow_duplicate=True),
        Output("eda-plot-type-intermediate", "value", allow_duplicate=True),
        Output("eda-plot-type-advanced", "value", allow_duplicate=True),
        Input("eda-reset-btn", "n_clicks"),
        State("eda-column-info", "data"),
        prevent_initial_call=True,
    )
    def reset_eda_selections(n_clicks: int, column_info: Dict):
        """Reset all EDA selections to defaults."""
        if n_clicks:
            numeric_cols = column_info.get("numeric", [])
            default_x = numeric_cols[0] if numeric_cols else None
            default_y = numeric_cols[1] if len(numeric_cols) > 1 else None

            return default_x, default_y, None, None, "histogram", "histogram", None, None

        raise PreventUpdate
