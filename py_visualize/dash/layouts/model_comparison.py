"""Model Comparison page layout (Page 3) - Scalable design for thousands of models."""

from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
from typing import Optional

from py_visualize.dash.utils.data_processing import (
    get_unique_values,
    get_model_unique_values,
)
from py_visualize.dash.components.metric_slicers import (
    create_metric_selector_dropdown,
)

# Date hierarchy aggregation options (compact labels for single-line display)
DATE_HIERARCHY_OPTIONS = [
    {"label": "Split", "value": "split"},
    {"label": "Year", "value": "year"},
    {"label": "Quarter", "value": "quarter"},
    {"label": "Month", "value": "month"},
    {"label": "Week", "value": "week"},
    {"label": "Season", "value": "season"},
    {"label": "Month Name", "value": "month_label"},
]


def create_model_comparison_layout(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    processed_data: Optional[pd.DataFrame] = None,
    cv_results: Optional[pd.DataFrame] = None,
) -> dbc.Container:
    """
    Create the Model Comparison page layout - scalable for thousands of models.

    Features:
    - Paginated/searchable model selector for thousands of models
    - Multi-select date hierarchy aggregation (combine Split + Year, etc.)
    - Summary table: models (rows) x metrics (columns) with train/test/cv splits
    - Metrics table: detailed breakdown by selected aggregation levels

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs from extract_outputs()
    coefficients : pd.DataFrame
        Coefficients from extract_outputs()
    stats : pd.DataFrame
        Stats from extract_outputs()
    processed_data : pd.DataFrame, optional
        Processed train/test data from recipe for partial residual plots
    cv_results : pd.DataFrame, optional
        Cross-validation results for resample metrics

    Returns
    -------
    dbc.Container
        Page layout container
    """
    # Get available options for filters
    wflow_options = [{"label": "All", "value": "All"}]
    if "wflow_id" in outputs.columns:
        wflow_values = get_unique_values(outputs, "wflow_id")
        wflow_options.extend([{"label": w, "value": w} for w in wflow_values])

    model_group_options = [{"label": "All", "value": "All"}]
    if "model_group_name" in outputs.columns:
        mg_values = get_unique_values(outputs, "model_group_name")
        model_group_options.extend([{"label": mg, "value": mg} for mg in mg_values])

    group_options = [{"label": "All", "value": "All"}]
    if "group" in outputs.columns:
        group_values = get_unique_values(outputs, "group")
        group_options.extend([{"label": g, "value": g} for g in group_values])

    model_type_options = [{"label": "All", "value": "All"}]
    if "model" in outputs.columns:
        model_values = get_unique_values(outputs, "model")
        model_type_options.extend([{"label": m, "value": m} for m in model_values])

    # Get total model count
    model_unique_values = get_model_unique_values(outputs)

    # Model unique filter options (for specific model selection)
    model_filter_options = [{"label": "All", "value": "All"}]
    model_filter_options.extend([{"label": m, "value": m} for m in model_unique_values])
    total_models = len(model_unique_values)

    # Create model data for DataTable (paginated selection)
    model_table_data = []
    for model_id in model_unique_values:
        # Parse model_id to get components
        if " | " in str(model_id):
            parts = model_id.split(" | ")
            wflow = parts[0] if len(parts) > 0 else ""
            model_name = parts[-1] if len(parts) > 1 else model_id
        else:
            wflow = ""
            model_name = model_id

        # Get formula from stats if available
        formula = ""
        if not stats.empty and "metric" in stats.columns and "value" in stats.columns:
            # Create model_unique for filtering
            if (
                "wflow_id" in stats.columns
                and "group" in stats.columns
                and "model" in stats.columns
            ):
                stats_model = stats[
                    (
                        stats["wflow_id"].astype(str)
                        + " | "
                        + stats["group"].astype(str)
                        + " | "
                        + stats["model"].astype(str)
                    )
                    == model_id
                ]
            elif "wflow_id" in stats.columns and "model" in stats.columns:
                stats_model = stats[
                    (stats["wflow_id"].astype(str) + " | " + stats["model"].astype(str)) == model_id
                ]
            else:
                stats_model = (
                    stats[stats["model"] == model_id]
                    if "model" in stats.columns
                    else pd.DataFrame()
                )

            if not stats_model.empty:
                formula_rows = stats_model[stats_model["metric"] == "formula"]
                if not formula_rows.empty and "value" in formula_rows.columns:
                    formula = str(formula_rows["value"].iloc[0])  # Full formula (no truncation)

        model_table_data.append(
            {
                "model_id": str(model_id) if model_id else "",
                "model": str(model_name) if model_name else "",
                "wflow_id": str(wflow) if wflow else "",
                "formula": str(formula) if formula and str(formula) != "nan" else "",
            }
        )

    layout = dbc.Container(
        [
            # Presets row
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "Quick Presets", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dbc.InputGroup(
                                [
                                    html.Div(
                                        [
                                            dcc.Dropdown(
                                                id="compare-preset-selector",
                                                options=[
                                                    {"label": "-- Select Preset --", "value": ""},
                                                    {
                                                        "label": "Top 5 by Test SMAPE",
                                                        "value": "top5_test_smape",
                                                    },
                                                    {
                                                        "label": "Top 5 by Test R²",
                                                        "value": "top5_test_r_squared",
                                                    },
                                                    {
                                                        "label": "Top 10 by Test SMAPE",
                                                        "value": "top10_test_smape",
                                                    },
                                                    {
                                                        "label": "Best Durbin-Watson",
                                                        "value": "best_dw",
                                                    },
                                                    {
                                                        "label": "Low P-Value Models",
                                                        "value": "low_pvalue",
                                                    },
                                                ],
                                                value="",
                                                clearable=True,
                                                style={
                                                    "fontSize": "12px",
                                                    "minWidth": "280px",
                                                },  # Increased from 220px for better visibility
                                                placeholder="Select preset...",
                                            ),
                                        ],
                                        **{"aria-label": "Quick preset selector"},
                                    ),
                                    dbc.Button(
                                        html.I(className="fas fa-play"),
                                        id="compare-apply-preset-btn",
                                        color="success",
                                        size="sm",
                                        title="Apply selected preset",
                                        style={"marginLeft": "5px"},
                                    ),
                                ],
                                size="sm",
                            ),
                        ],
                        width=3,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Custom Views",
                                style={"fontSize": "11px", "fontWeight": "bold"},
                                id="compare-saved-views-label",
                            ),
                            dbc.InputGroup(
                                [
                                    html.Div(
                                        [
                                            dcc.Dropdown(
                                                id="compare-saved-views-selector",
                                                options=[],
                                                value="",
                                                clearable=True,
                                                style={
                                                    "fontSize": "12px",
                                                    "minWidth": "220px",
                                                },  # Increased from 150px for better visibility
                                                placeholder="Saved views...",
                                            ),
                                        ],
                                        **{"aria-label": "Saved views selector"},
                                    ),
                                    dbc.Button(
                                        html.I(className="fas fa-folder-open"),
                                        id="compare-load-view-btn",
                                        color="primary",
                                        size="sm",
                                        title="Load saved view",
                                        outline=True,
                                        style={"marginLeft": "5px"},
                                    ),
                                    dbc.Button(
                                        html.I(className="fas fa-save"),
                                        id="compare-save-view-btn",
                                        color="success",
                                        size="sm",
                                        title="Save current view",
                                        outline=True,
                                        style={"marginLeft": "2px"},
                                    ),
                                    dbc.Button(
                                        html.I(className="fas fa-trash"),
                                        id="compare-delete-view-btn",
                                        color="danger",
                                        size="sm",
                                        title="Delete saved view",
                                        outline=True,
                                        style={"marginLeft": "2px"},
                                    ),
                                ],
                                size="sm",
                            ),
                        ],
                        width=3,
                    ),
                    dbc.Col(
                        [
                            html.Div(
                                id="compare-preset-status",
                                style={"fontSize": "10px", "color": "#28a745", "marginTop": "20px"},
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            # Decimals control - applies to all tables
                            html.Label(
                                "Decimals", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="compare-decimal-places",
                                options=[
                                    {"label": "0", "value": 0},
                                    {"label": "1", "value": 1},
                                    {"label": "2", "value": 2},
                                    {"label": "3", "value": 3},
                                    {"label": "4", "value": 4},
                                ],
                                value=2,  # Default to 2 decimal places
                                clearable=False,
                                searchable=False,
                                style={
                                    "width": "55px",
                                    "fontSize": "11px",
                                    "minHeight": "28px",
                                },
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Advanced Panels", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dbc.Checklist(
                                id="compare-show-advanced-panels",
                                options=[
                                    {"label": " Show", "value": "show"},
                                ],
                                value=[],  # Default: hidden (empty = not checked)
                                inline=True,
                                style={"fontSize": "11px"},
                                input_style={"marginRight": "5px"},
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Grouped Analysis", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dbc.Checklist(
                                id="compare-grouped-analysis",
                                options=[
                                    {"label": " Enable", "value": "enabled"},
                                ],
                                value=[],  # Default: disabled
                                inline=True,
                                style={"fontSize": "11px"},
                                input_style={"marginRight": "5px"},
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            # Filtered models count display
                            html.Label(
                                "Filtered Models", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            html.Div(
                                id="compare-filtered-models-count",
                                children=f"{total_models} / {total_models}",
                                style={
                                    "fontSize": "14px",
                                    "fontWeight": "bold",
                                    "color": "#10b981",  # emerald-500
                                    "fontFamily": "monospace",
                                },
                            ),
                        ],
                        width=1,
                    ),
                ],
                className="mb-2",
            ),
            # Save View Modal
            dbc.Modal(
                [
                    dbc.ModalHeader(dbc.ModalTitle("Save Current View")),
                    dbc.ModalBody(
                        [
                            dbc.Label(
                                "View Name:",
                                style={"fontSize": "12px"},
                                html_for="compare-save-view-name",
                            ),
                            dbc.Input(
                                id="compare-save-view-name",
                                type="text",
                                placeholder="Enter a name for this view...",
                                style={"fontSize": "12px"},
                            ),
                            html.Small(
                                "This will save your current filter selections and selected models.",
                                style={"color": "#6c757d", "marginTop": "5px"},
                            ),
                        ]
                    ),
                    dbc.ModalFooter(
                        [
                            dbc.Button(
                                "Cancel",
                                id="compare-save-view-cancel",
                                color="secondary",
                                size="sm",
                                title="Cancel without saving",
                            ),
                            dbc.Button(
                                "Save",
                                id="compare-save-view-confirm",
                                color="success",
                                size="sm",
                                title="Save current view",
                            ),
                        ]
                    ),
                ],
                id="compare-save-view-modal",
                is_open=False,
            ),
            # Store for saved views
            dcc.Store(id="compare-saved-views-store", storage_type="local", data={}),
            # Filter row - top level filters (all multi-select)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "Workflow", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="compare-wflow-filter",
                                options=[
                                    opt for opt in wflow_options if opt["value"] != "All"
                                ],  # Remove 'All' for multi-select
                                value=[],
                                multi=True,
                                searchable=True,
                                style={"fontSize": "11px"},
                                placeholder="All",
                            ),
                        ],
                        width=2,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Model Group", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="compare-model-group-filter",
                                options=[
                                    opt for opt in model_group_options if opt["value"] != "All"
                                ],
                                value=[],
                                multi=True,
                                searchable=True,
                                style={"fontSize": "11px"},
                                placeholder="All",
                            ),
                        ],
                        width=2,
                    ),
                    dbc.Col(
                        [
                            html.Label("Group", style={"fontSize": "11px", "fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="compare-group-filter",
                                options=[opt for opt in group_options if opt["value"] != "All"],
                                value=[],
                                multi=True,
                                searchable=True,
                                style={"fontSize": "11px"},
                                placeholder="All",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            html.Label("Model", style={"fontSize": "11px", "fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="compare-model-filter",
                                options=[
                                    opt for opt in model_filter_options if opt["value"] != "All"
                                ],
                                value=[],
                                multi=True,
                                searchable=True,
                                style={"fontSize": "11px"},
                                placeholder="All",
                            ),
                        ],
                        width=2,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Model Type", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="compare-model-type-filter",
                                options=[
                                    opt for opt in model_type_options if opt["value"] != "All"
                                ],
                                value=[],
                                multi=True,
                                searchable=True,
                                style={"fontSize": "11px"},
                                placeholder="All",
                            ),
                        ],
                        width=2,
                    ),
                    dbc.Col(
                        [
                            html.Label("Split", style={"fontSize": "11px", "fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="compare-split-filter",
                                options=[
                                    {"label": "Train", "value": "train"},
                                    {"label": "Test", "value": "test"},
                                ],
                                value=[],
                                multi=True,
                                style={"fontSize": "11px"},
                                placeholder="All",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            html.Label("Year", style={"fontSize": "11px", "fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="compare-year-filter",
                                options=(
                                    [
                                        {"label": str(y), "value": y}
                                        for y in sorted(outputs["date"].dt.year.unique())
                                        if pd.notna(y)
                                    ]
                                    if "date" in outputs.columns
                                    else []
                                ),
                                value=[],
                                multi=True,
                                placeholder="All",
                                style={"fontSize": "11px"},
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            html.Label("Month", style={"fontSize": "11px", "fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="compare-month-filter",
                                options=[{"label": str(m), "value": m} for m in range(1, 13)],
                                value=[],
                                multi=True,
                                placeholder="All",
                                style={"fontSize": "11px"},
                            ),
                        ],
                        width=1,
                    ),
                ],
                className="mb-2",
            ),
            # Filter results indicator row with Reset All button
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(
                                [
                                    html.Span(
                                        "Matching models: ",
                                        style={"fontSize": "11px", "color": "#666"},
                                    ),
                                    html.Span(
                                        id="compare-filter-model-count",
                                        children=f"{total_models}",
                                        style={
                                            "fontSize": "11px",
                                            "fontWeight": "bold",
                                            "color": "#2e7d32",
                                        },
                                    ),
                                    html.Span(
                                        f" of {total_models} total",
                                        style={"fontSize": "11px", "color": "#666"},
                                    ),
                                ],
                                style={"display": "inline-block"},
                            ),
                        ],
                        width="auto",
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                [
                                    html.I(className="fas fa-undo", style={"marginRight": "5px"}),
                                    "Reset All Filters",
                                ],
                                id="compare-reset-all-filters",
                                color="warning",
                                size="sm",
                                outline=True,
                                title="Reset all filters to default values",
                                style={"fontSize": "11px"},
                            ),
                        ],
                        width="auto",
                    ),
                ],
                className="mb-3",
                justify="between",
            ),
            # Store for pre-calculated model metrics (for slicer filtering)
            dcc.Store(id="compare-model-metrics-store", data={}),
            # Store for base filtered model table data (after top-level filters, before slicer filters)
            dcc.Store(id="compare-base-model-table-store", data=[]),
            # Store for slicer bounds (min/max for each metric)
            dcc.Store(id="compare-slicer-bounds-store", data={}),
            # Store for current slicer filter values
            dcc.Store(id="compare-slicer-filters-store", data={}),
            # Store for dynamic metric filter values (pattern-matching sliders)
            dcc.Store(id="compare-metric-filter-values-store", data={}),
            # Store for variable index data (variables by model, counts, etc.)
            dcc.Store(id="compare-variable-index-store", data={}),
            # Store for current variable filter selections
            dcc.Store(
                id="compare-variable-filter-selections-store",
                data={"include_vars": [], "exclude_vars": [], "include_logic": "ANY"},
            ),
            # Store for quick filter state (which quick filter button was clicked)
            dcc.Store(id="compare-variable-quick-filter-store", data=None),
            # Store for Best N by metric filter (model IDs to filter table by)
            dcc.Store(id="compare-best-n-filter-store", data=None),
            # Plot Aggregation - Compact single-line layout (Table Aggregation moved to Metrics by Aggregation panel)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Plot Date Aggregation",
                                                style={"fontWeight": "bold", "fontSize": "13px"},
                                            ),
                                        ],
                                        className="card-header-green",
                                        style={"padding": "6px 12px"},
                                    ),
                                    dbc.CardBody(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Checklist(
                                                        id="compare-plot-agg",
                                                        options=DATE_HIERARCHY_OPTIONS,
                                                        value=["month"],  # Default to month
                                                        inline=True,
                                                        className="aggregation-checklist",
                                                        labelStyle={
                                                            "fontSize": "10px",
                                                            "marginRight": "10px",
                                                            "fontWeight": "500",
                                                        },
                                                        inputStyle={"marginRight": "3px"},
                                                    ),
                                                ],
                                                style={
                                                    "display": "flex",
                                                    "alignItems": "center",
                                                    "flexWrap": "wrap",
                                                },
                                            ),
                                        ],
                                        style={"padding": "8px 12px"},
                                    ),
                                ],
                                className="mb-2",
                            ),
                        ],
                        width=12,
                    ),
                ]
            ),
            # Plots Section with focus mode support - Full width for both plots
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Model Comparison",
                                                style={"fontWeight": "bold", "fontSize": "12px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        html.I(className="fas fa-expand-alt"),
                                                        id="compare-plot-focus-ts",
                                                        color="link",
                                                        size="sm",
                                                        title="Focus on this plot",
                                                        style={"padding": "0 5px"},
                                                    ),
                                                ],
                                                style={"float": "right"},
                                            ),
                                        ],
                                        className="card-header-section",
                                        style={"padding": "5px 10px"},
                                    ),
                                    dbc.CardBody(
                                        [
                                            dcc.Loading(
                                                id="loading-time-series",
                                                type="circle",
                                                color="#2e7d32",
                                                children=[
                                                    dcc.Graph(
                                                        id="compare-time-series-plot",
                                                        config={
                                                            "displayModeBar": True,
                                                            "responsive": True,
                                                            "toImageButtonOptions": {
                                                                "format": "png",
                                                                "filename": "model_comparison_timeseries",
                                                                "height": 600,
                                                                "width": 1200,
                                                                "scale": 2,
                                                            },
                                                            "modeBarButtonsToAdd": [
                                                                "drawline",
                                                                "drawopenpath",
                                                                "eraseshape",
                                                            ],
                                                        },
                                                        style={
                                                            "height": "500px"
                                                        },  # Increased height for full-width view
                                                    )
                                                ],
                                            )
                                        ],
                                        style={"padding": "10px"},
                                    ),
                                ],
                                className="plot-card",
                            ),
                        ],
                        width=12,
                        id="compare-plot-ts-col",
                    ),  # Changed from width=8 to width=12 for full width
                ],
                className="mb-3",
            ),
            # Residuals Plot - Full width (collapsible, hidden by default)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Residuals",
                                                style={"fontWeight": "bold", "fontSize": "12px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        html.I(className="fas fa-chevron-down"),
                                                        id="compare-residuals-collapse-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Show/Hide Residuals Plot",
                                                        style={
                                                            "padding": "0 5px",
                                                            "marginRight": "5px",
                                                        },
                                                    ),
                                                    dbc.Button(
                                                        html.I(className="fas fa-expand-alt"),
                                                        id="compare-plot-focus-resid",
                                                        color="link",
                                                        size="sm",
                                                        title="Focus on this plot",
                                                        style={"padding": "0 5px"},
                                                    ),
                                                ],
                                                style={"float": "right"},
                                            ),
                                        ],
                                        className="card-header-section",
                                        style={"padding": "5px 10px"},
                                    ),
                                    dbc.Collapse(
                                        dbc.CardBody(
                                            [
                                                dcc.Loading(
                                                    id="loading-residuals",
                                                    type="circle",
                                                    color="#2e7d32",
                                                    children=[
                                                        dcc.Graph(
                                                            id="compare-residuals-plot",
                                                            config={
                                                                "displayModeBar": True,
                                                                "responsive": True,
                                                                "toImageButtonOptions": {
                                                                    "format": "png",
                                                                    "filename": "model_comparison_residuals",
                                                                    "height": 600,
                                                                    "width": 1600,
                                                                    "scale": 2,
                                                                },
                                                            },
                                                            style={
                                                                "height": "500px"
                                                            },  # Increased height for full-width view
                                                        )
                                                    ],
                                                )
                                            ],
                                            style={"padding": "10px"},
                                        ),
                                        id="compare-residuals-collapse",
                                        is_open=False,  # Hidden by default
                                    ),
                                ],
                                className="plot-card",
                            ),
                        ],
                        width=12,
                        id="compare-plot-resid-col",
                    ),  # Changed from width=4 to width=12 for full width
                ],
                className="mb-3",
                id="compare-plots-row",
            ),
            # Focus mode modal for full-screen plot viewing (near full-screen)
            dbc.Modal(
                [
                    dbc.ModalHeader(
                        dbc.ModalTitle(id="compare-focus-modal-title"),
                        style={"padding": "10px 20px"},
                    ),
                    dbc.ModalBody(
                        [
                            dcc.Graph(
                                id="compare-focus-plot",
                                config={"displayModeBar": True, "responsive": True},
                                style={
                                    "height": "88vh",
                                    "width": "100%",
                                },  # Maximum height and width
                            )
                        ],
                        style={"padding": "0", "margin": "0"},
                    ),  # Remove all padding/margin for maximum space
                    dbc.ModalFooter(
                        dbc.Button(
                            "Close",
                            id="compare-focus-modal-close",
                            className="ms-auto",
                            title="Close expanded view",
                        ),
                        style={"padding": "8px 20px"},
                    ),
                ],
                id="compare-focus-modal",
                is_open=False,
                className="modal-fullscreen-custom",
                style={
                    "maxWidth": "99vw",
                    "width": "99vw",
                    "margin": "0.5vh auto",
                    "height": "99vh",
                },
            ),  # Nearly full viewport
            # Model Selection Section - Scalable with DataTable (moved above Summary Statistics)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Model Selection",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                id="compare-selection-count",
                                                style={
                                                    "marginLeft": "10px",
                                                    "color": "#10b981",
                                                    "fontSize": "13px",
                                                },
                                            ),
                                            dbc.Button(
                                                html.I(className="fas fa-chevron-down"),
                                                id="compare-model-selection-collapse-btn",
                                                color="link",
                                                size="sm",
                                                title="Expand",
                                                style={
                                                    "padding": "0",
                                                    "fontSize": "11px",
                                                    "color": "white",
                                                    "marginLeft": "auto",
                                                },
                                            ),
                                        ],
                                        className="card-header-green d-flex align-items-center justify-content-between",
                                    ),
                                    dbc.Collapse(
                                        dbc.CardBody(
                                            [
                                                # Top control bar: Metric Selector, Best N by metric, and Rows per page
                                                # These filters are applied to Summary Statistics table
                                                html.Div(
                                                    [
                                                        dbc.Row(
                                                            [
                                                                dbc.Col(
                                                                    [
                                                                        create_metric_selector_dropdown(
                                                                            theme="emerald_dark"
                                                                        ),
                                                                    ],
                                                                    width=5,
                                                                ),
                                                                dbc.Col(
                                                                    [
                                                                        # Best N by metric selection - moved to top
                                                                        html.Label(
                                                                            "Select Best Models:",
                                                                            style={
                                                                                "fontSize": "11px",
                                                                                "fontWeight": "bold",
                                                                                "marginBottom": "5px",
                                                                                "color": "#e2e8f0",
                                                                            },
                                                                        ),
                                                                        dbc.InputGroup(
                                                                            [
                                                                                dbc.InputGroupText(
                                                                                    "Best",
                                                                                    style={
                                                                                        "fontSize": "10px",
                                                                                        "padding": "2px 6px",
                                                                                        "backgroundColor": "#334155",
                                                                                        "color": "#e2e8f0",
                                                                                        "border": "1px solid #475569",
                                                                                    },
                                                                                ),
                                                                                dbc.Input(
                                                                                    id="compare-best-n-count",
                                                                                    type="number",
                                                                                    value=5,
                                                                                    min=1,
                                                                                    max=50,
                                                                                    style={
                                                                                        "width": "50px",
                                                                                        "fontSize": "10px",
                                                                                        "padding": "2px 4px",
                                                                                        "backgroundColor": "#1e293b",
                                                                                        "color": "#e2e8f0",
                                                                                        "border": "1px solid #475569",
                                                                                    },
                                                                                ),
                                                                                dbc.InputGroupText(
                                                                                    "by",
                                                                                    style={
                                                                                        "fontSize": "10px",
                                                                                        "padding": "2px 6px",
                                                                                        "backgroundColor": "#334155",
                                                                                        "color": "#e2e8f0",
                                                                                        "border": "1px solid #475569",
                                                                                    },
                                                                                ),
                                                                                html.Div(
                                                                                    [
                                                                                        dcc.Dropdown(
                                                                                            id="compare-best-n-metric",
                                                                                            options=[
                                                                                                {
                                                                                                    "label": "Test SMAPE ↓",
                                                                                                    "value": "test_smape",
                                                                                                },
                                                                                                {
                                                                                                    "label": "Train SMAPE ↓",
                                                                                                    "value": "train_smape",
                                                                                                },
                                                                                                {
                                                                                                    "label": "Test R² ↑",
                                                                                                    "value": "test_r_squared",
                                                                                                },
                                                                                                {
                                                                                                    "label": "Train R² ↑",
                                                                                                    "value": "train_r_squared",
                                                                                                },
                                                                                                {
                                                                                                    "label": "D-W (→2)",
                                                                                                    "value": "durbin_watson",
                                                                                                },
                                                                                                {
                                                                                                    "label": "Max P-Val ↓",
                                                                                                    "value": "max_p_value",
                                                                                                },
                                                                                            ],
                                                                                            value="test_smape",
                                                                                            clearable=False,
                                                                                            style={
                                                                                                "width": "130px",
                                                                                                "fontSize": "10px",
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    **{
                                                                                        "aria-label": "Metric for best model selection"
                                                                                    },
                                                                                ),
                                                                                dbc.Button(
                                                                                    "Go",
                                                                                    id="compare-select-best-n",
                                                                                    size="sm",
                                                                                    color="primary",
                                                                                    style={
                                                                                        "fontSize": "10px"
                                                                                    },
                                                                                    title="Apply best N selection",
                                                                                ),
                                                                            ],
                                                                            size="sm",
                                                                        ),
                                                                    ],
                                                                    width=4,
                                                                ),
                                                                dbc.Col(
                                                                    [
                                                                        # Rows per page for Summary Statistics table
                                                                        html.Label(
                                                                            "Rows per page:",
                                                                            style={
                                                                                "fontSize": "11px",
                                                                                "fontWeight": "bold",
                                                                                "marginBottom": "5px",
                                                                                "color": "#e2e8f0",
                                                                            },
                                                                        ),
                                                                        dcc.Dropdown(
                                                                            id="compare-summary-rows-per-page",
                                                                            options=[
                                                                                {
                                                                                    "label": "5",
                                                                                    "value": 5,
                                                                                },
                                                                                {
                                                                                    "label": "10",
                                                                                    "value": 10,
                                                                                },
                                                                                {
                                                                                    "label": "15",
                                                                                    "value": 15,
                                                                                },
                                                                                {
                                                                                    "label": "20",
                                                                                    "value": 20,
                                                                                },
                                                                                {
                                                                                    "label": "25",
                                                                                    "value": 25,
                                                                                },
                                                                                {
                                                                                    "label": "50",
                                                                                    "value": 50,
                                                                                },
                                                                                {
                                                                                    "label": "100",
                                                                                    "value": 100,
                                                                                },
                                                                            ],
                                                                            value=10,
                                                                            clearable=False,
                                                                            style={
                                                                                "fontSize": "11px"
                                                                            },
                                                                        ),
                                                                    ],
                                                                    width=3,
                                                                ),
                                                            ],
                                                            className="mb-3",
                                                        ),
                                                    ],
                                                    style={
                                                        "padding": "10px",
                                                        "borderRadius": "4px",
                                                        "backgroundColor": "rgba(16, 185, 129, 0.1)",
                                                        "marginBottom": "15px",
                                                    },
                                                ),
                                                # Metric Slicers - Power BI style range filters with histograms (collapsible)
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Span(
                                                                    "Filter by Metrics",
                                                                    style={
                                                                        "fontWeight": "bold",
                                                                        "fontSize": "11px",
                                                                        "color": "#2e7d32",
                                                                    },
                                                                ),
                                                                dbc.Button(
                                                                    html.I(
                                                                        className="fas fa-chevron-up"
                                                                    ),
                                                                    id="compare-metric-slicers-collapse-btn",
                                                                    color="link",
                                                                    size="sm",
                                                                    title="Collapse",
                                                                    style={
                                                                        "padding": "0 5px",
                                                                        "float": "right",
                                                                    },
                                                                ),
                                                            ],
                                                            style={
                                                                "marginBottom": "8px",
                                                                "borderBottom": "1px solid #dee2e6",
                                                                "paddingBottom": "5px",
                                                            },
                                                        ),
                                                        dbc.Collapse(
                                                            html.Div(
                                                                [
                                                                    # Dynamic metric slicers container
                                                                    dcc.Loading(
                                                                        id="loading-metric-slicers",
                                                                        type="circle",
                                                                        color="#2e7d32",
                                                                        children=[
                                                                            html.Div(
                                                                                id="compare-metric-slicers-container",
                                                                                children=html.Div(
                                                                                    "Loading metric slicers...",
                                                                                    style={
                                                                                        "color": "#6c757d",
                                                                                        "fontSize": "11px",
                                                                                    },
                                                                                ),
                                                                            ),
                                                                        ],
                                                                    ),
                                                                ]
                                                            ),
                                                            id="compare-metric-slicers-collapse",
                                                            is_open=True,
                                                        ),
                                                    ],
                                                    className="mb-3 filter-section",
                                                    style={
                                                        "padding": "10px",
                                                        "borderRadius": "4px",
                                                    },
                                                ),
                                                # Variable Filter Panel - Filter by formula variables (collapsible)
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Span(
                                                                    "Filter by Formula Variables",
                                                                    style={
                                                                        "fontWeight": "bold",
                                                                        "fontSize": "11px",
                                                                        "color": "#10b981",
                                                                    },
                                                                ),  # emerald-500
                                                                dbc.Button(
                                                                    html.I(
                                                                        className="fas fa-chevron-down"
                                                                    ),
                                                                    id="compare-variable-filter-collapse-btn",
                                                                    color="link",
                                                                    size="sm",
                                                                    title="Expand",
                                                                    style={
                                                                        "padding": "0 5px",
                                                                        "float": "right",
                                                                    },
                                                                ),
                                                            ],
                                                            style={
                                                                "marginBottom": "8px",
                                                                "borderBottom": "1px solid #334155",
                                                                "paddingBottom": "5px",
                                                            },
                                                        ),
                                                        dbc.Collapse(
                                                            dcc.Loading(
                                                                id="loading-variable-filter",
                                                                type="circle",
                                                                color="#10b981",  # emerald-500
                                                                children=[
                                                                    html.Div(
                                                                        id="compare-variable-filter-container",
                                                                        children=html.Div(
                                                                            "Loading variables...",
                                                                            style={
                                                                                "color": "#94a3b8",
                                                                                "fontSize": "11px",
                                                                                "padding": "10px",
                                                                            },
                                                                        ),
                                                                    ),
                                                                ],
                                                            ),
                                                            id="compare-variable-filter-collapse",
                                                            is_open=False,  # Start collapsed
                                                        ),
                                                    ],
                                                    className="mb-3 filter-section",
                                                    style={
                                                        "padding": "10px",
                                                        "borderRadius": "4px",
                                                    },
                                                ),
                                                # Model Table Panel - Collapsible (default hidden)
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Span(
                                                                    "Model Table",
                                                                    style={
                                                                        "fontWeight": "bold",
                                                                        "fontSize": "11px",
                                                                        "color": "#10b981",
                                                                    },
                                                                ),  # emerald-500
                                                                dbc.Button(
                                                                    html.I(
                                                                        className="fas fa-chevron-down"
                                                                    ),
                                                                    id="compare-model-table-collapse-btn",
                                                                    color="link",
                                                                    size="sm",
                                                                    title="Expand",
                                                                    style={
                                                                        "padding": "0 5px",
                                                                        "float": "right",
                                                                    },
                                                                ),
                                                            ],
                                                            style={
                                                                "marginBottom": "8px",
                                                                "borderBottom": "1px solid #334155",
                                                                "paddingBottom": "5px",
                                                            },
                                                        ),
                                                        dbc.Collapse(
                                                            html.Div(
                                                                [
                                                                    # Search bar and rows per page selector inside Model Table panel
                                                                    dbc.Row(
                                                                        [
                                                                            dbc.Col(
                                                                                [
                                                                                    dcc.Input(
                                                                                        id="compare-model-search",
                                                                                        type="text",
                                                                                        placeholder="Search models...",
                                                                                        style={
                                                                                            "width": "100%",
                                                                                            "fontSize": "11px",
                                                                                            "backgroundColor": "#1e293b",
                                                                                            "color": "#e2e8f0",
                                                                                            "border": "1px solid #475569",
                                                                                            "borderRadius": "4px",
                                                                                            "padding": "6px 10px",
                                                                                        },
                                                                                        debounce=True,
                                                                                    ),
                                                                                ],
                                                                                width=8,
                                                                            ),
                                                                            dbc.Col(
                                                                                [
                                                                                    dbc.InputGroup(
                                                                                        [
                                                                                            dbc.InputGroupText(
                                                                                                "Rows:",
                                                                                                style={
                                                                                                    "fontSize": "10px",
                                                                                                    "padding": "4px 6px",
                                                                                                    "backgroundColor": "#334155",
                                                                                                    "color": "#e2e8f0",
                                                                                                    "border": "1px solid #475569",
                                                                                                },
                                                                                            ),
                                                                                            html.Div(
                                                                                                [
                                                                                                    dcc.Dropdown(
                                                                                                        id="compare-model-table-page-size",
                                                                                                        options=[
                                                                                                            {
                                                                                                                "label": "10",
                                                                                                                "value": 10,
                                                                                                            },
                                                                                                            {
                                                                                                                "label": "25",
                                                                                                                "value": 25,
                                                                                                            },
                                                                                                            {
                                                                                                                "label": "50",
                                                                                                                "value": 50,
                                                                                                            },
                                                                                                            {
                                                                                                                "label": "100",
                                                                                                                "value": 100,
                                                                                                            },
                                                                                                            {
                                                                                                                "label": "250",
                                                                                                                "value": 250,
                                                                                                            },
                                                                                                            {
                                                                                                                "label": "500",
                                                                                                                "value": 500,
                                                                                                            },
                                                                                                        ],
                                                                                                        value=100,
                                                                                                        clearable=False,
                                                                                                        style={
                                                                                                            "width": "80px",
                                                                                                            "fontSize": "10px",
                                                                                                        },
                                                                                                    ),
                                                                                                ],
                                                                                                **{
                                                                                                    "aria-label": "Rows per page"
                                                                                                },
                                                                                            ),
                                                                                        ],
                                                                                        size="sm",
                                                                                    ),
                                                                                ],
                                                                                width=4,
                                                                            ),
                                                                        ],
                                                                        className="mb-2",
                                                                    ),
                                                                    # Hidden placeholder for Select All button (keeps callback from breaking)
                                                                    html.Div(
                                                                        id="compare-model-table-select-all",
                                                                        style={"display": "none"},
                                                                    ),
                                                                    # Model Table - displays filtered models (no selection, just display)
                                                                    dash_table.DataTable(
                                                                        id="compare-model-table",
                                                                        columns=[
                                                                            {
                                                                                "name": "Model ID",
                                                                                "id": "model_id",
                                                                            },
                                                                            {
                                                                                "name": "Model",
                                                                                "id": "model",
                                                                            },
                                                                            {
                                                                                "name": "Workflow",
                                                                                "id": "wflow_id",
                                                                            },
                                                                            {
                                                                                "name": "Formula",
                                                                                "id": "formula",
                                                                            },
                                                                        ],
                                                                        data=model_table_data[
                                                                            :100
                                                                        ],  # Initial page
                                                                        # No row selection - table now displays filtered models
                                                                        # All filtered models are automatically used for analysis
                                                                        page_size=100,
                                                                        page_current=0,
                                                                        page_action="native",
                                                                        sort_action="native",
                                                                        filter_action="native",
                                                                        fixed_rows={
                                                                            "headers": True
                                                                        },
                                                                        tooltip_data=[
                                                                            {
                                                                                "formula": (
                                                                                    {
                                                                                        "value": str(
                                                                                            row.get(
                                                                                                "formula",
                                                                                                "",
                                                                                            )
                                                                                        ),
                                                                                        "type": "text",
                                                                                    }
                                                                                    if row.get(
                                                                                        "formula"
                                                                                    )
                                                                                    else {
                                                                                        "value": "",
                                                                                        "type": "text",
                                                                                    }
                                                                                )
                                                                            }
                                                                            for row in model_table_data
                                                                        ],
                                                                        tooltip_duration=None,
                                                                        tooltip_delay=0,
                                                                        css=[
                                                                            {
                                                                                "selector": ".dash-table-tooltip",
                                                                                "rule": "background-color: #1e293b; color: #e2e8f0; border: 1px solid #475569; "
                                                                                "font-size: 11px; padding: 10px; max-width: 90vw; max-height: 400px; "
                                                                                "white-space: pre-wrap; word-wrap: break-word; overflow-y: auto; "
                                                                                "box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3); z-index: 9999;",
                                                                            },
                                                                            {
                                                                                "selector": ".dash-cell.column-3",  # Formula column (0-indexed: model_id, model, wflow_id, formula)
                                                                                "rule": "white-space: pre-wrap !important; word-break: break-word !important; "
                                                                                "height: auto !important; line-height: 1.5;",
                                                                            },
                                                                            {
                                                                                "selector": ".dash-spreadsheet-inner .dash-cell",
                                                                                "rule": "vertical-align: top;",
                                                                            },
                                                                        ],
                                                                        style_table={
                                                                            "overflowX": "auto",
                                                                            "maxHeight": "350px",
                                                                            "overflowY": "auto",
                                                                            "backgroundColor": "#0f172a",  # slate-900
                                                                        },
                                                                        style_cell={
                                                                            "fontSize": "12px",  # Increased from 10px for better readability (text-xs)
                                                                            "padding": "8px",  # Increased from 4px for better spacing (p-2)
                                                                            "textAlign": "left",
                                                                            "backgroundColor": "#1e293b",  # slate-800
                                                                            "color": "#e2e8f0",  # slate-200
                                                                            "fontFamily": '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
                                                                        },
                                                                        style_cell_conditional=[
                                                                            {
                                                                                "if": {
                                                                                    "column_id": "model_id"
                                                                                },
                                                                                "width": "250px",
                                                                                "overflow": "hidden",
                                                                                "textOverflow": "ellipsis",
                                                                                "whiteSpace": "nowrap",
                                                                            },
                                                                            {
                                                                                "if": {
                                                                                    "column_id": "model"
                                                                                },
                                                                                "width": "100px",
                                                                                "overflow": "hidden",
                                                                                "textOverflow": "ellipsis",
                                                                                "whiteSpace": "nowrap",
                                                                            },
                                                                            {
                                                                                "if": {
                                                                                    "column_id": "wflow_id"
                                                                                },
                                                                                "width": "120px",
                                                                                "overflow": "hidden",
                                                                                "textOverflow": "ellipsis",
                                                                                "whiteSpace": "nowrap",
                                                                            },
                                                                            {
                                                                                "if": {
                                                                                    "column_id": "formula"
                                                                                },
                                                                                "width": "600px",
                                                                                "whiteSpace": "pre-wrap",
                                                                                "wordBreak": "break-word",
                                                                            },  # Expanded: wider and allows wrapping
                                                                        ],
                                                                        style_header={
                                                                            "fontWeight": "600",  # semibold
                                                                            "fontSize": "12px",  # text-xs, uppercase in CSS
                                                                            "backgroundColor": "#059669",  # emerald-600 for dark theme
                                                                            "color": "white",
                                                                            "position": "sticky",
                                                                            "top": 0,
                                                                            "zIndex": 1,
                                                                            "borderBottom": "2px solid #10b981",  # emerald-500
                                                                            "textTransform": "uppercase",
                                                                            "letterSpacing": "0.05em",  # tracking-wider
                                                                            "padding": "10px 8px",  # Slightly more padding than cells
                                                                            "fontFamily": '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
                                                                        },
                                                                        style_data={
                                                                            "backgroundColor": "#1e293b",  # slate-800
                                                                            "color": "#e2e8f0",  # slate-200
                                                                            "borderBottom": "1px solid #334155",  # slate-700
                                                                        },
                                                                        style_data_conditional=[
                                                                            {
                                                                                "if": {
                                                                                    "state": "selected"
                                                                                },
                                                                                "backgroundColor": "#065f46",  # emerald-800 for selected
                                                                                "border": "1px solid #10b981",  # emerald-500 border
                                                                            },
                                                                            {
                                                                                "if": {
                                                                                    "state": "active"
                                                                                },
                                                                                "backgroundColor": "rgba(51, 65, 85, 0.3)",  # slate-700/30 for hover
                                                                                "border": "1px solid #475569",  # slate-600
                                                                            },
                                                                        ],
                                                                        style_filter={
                                                                            "backgroundColor": "#0f172a",  # slate-900
                                                                            "color": "#e2e8f0",  # slate-200
                                                                        },
                                                                    ),
                                                                ]
                                                            ),  # Close html.Div wrapper containing search + DataTable
                                                            id="compare-model-table-collapse",
                                                            is_open=False,  # Default: hidden - click to expand
                                                        ),
                                                    ],
                                                    className="mb-3 filter-section",
                                                    style={
                                                        "padding": "10px",
                                                        "borderRadius": "4px",
                                                    },
                                                ),
                                            ]
                                        ),
                                        id="compare-model-selection-collapse",
                                        is_open=False,  # Default: hidden - click header to expand
                                    ),
                                ],
                                className="mb-3",
                            ),
                        ],
                        width=12,
                    ),
                ]
            ),
            # Summary Statistics Table - Models (rows) x Metrics (columns)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Div(
                                                [
                                                    html.Span(
                                                        "Summary Statistics",
                                                        style={
                                                            "fontWeight": "bold",
                                                            "fontSize": "15px",
                                                        },
                                                    ),
                                                    html.Span(
                                                        " (models × metrics, split by train/test/cv)",
                                                        style={
                                                            "fontSize": "10px",
                                                            "color": "rgba(255,255,255,0.7)",
                                                            "marginLeft": "8px",
                                                        },
                                                    ),
                                                ]
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        html.I(className="fas fa-download"),
                                                        id="compare-summary-export-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Export to CSV",
                                                        style={
                                                            "padding": "0",
                                                            "fontSize": "11px",
                                                            "color": "white",
                                                            "marginRight": "6px",
                                                        },
                                                    ),
                                                    dcc.Download(id="compare-summary-download"),
                                                    html.Span(
                                                        "|",
                                                        style={
                                                            "marginRight": "6px",
                                                            "color": "rgba(255,255,255,0.5)",
                                                        },
                                                    ),
                                                    dbc.Button(
                                                        html.I(className="fas fa-chevron-up"),
                                                        id="compare-summary-collapse-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Collapse",
                                                        style={
                                                            "padding": "0",
                                                            "fontSize": "11px",
                                                            "color": "white",
                                                        },
                                                    ),
                                                ],
                                                style={"marginLeft": "auto"},
                                            ),
                                        ],
                                        className="card-header-green d-flex align-items-center justify-content-between",
                                    ),
                                    dbc.Collapse(
                                        dbc.CardBody(
                                            [
                                                # Quick actions for summary table
                                                dbc.Row(
                                                    [
                                                        dbc.Col(
                                                            [
                                                                dbc.ButtonGroup(
                                                                    [
                                                                        dbc.Button(
                                                                            "Select All",
                                                                            id="compare-summary-select-all",
                                                                            size="sm",
                                                                            color="secondary",
                                                                            outline=True,
                                                                            title="Select all models in table",
                                                                        ),
                                                                        dbc.Button(
                                                                            "Select All Filtered",
                                                                            id="compare-summary-select-all-filtered",
                                                                            size="sm",
                                                                            color="success",
                                                                            outline=True,
                                                                            title="Select all filtered models on this page",
                                                                        ),
                                                                        dbc.Button(
                                                                            "Select Top 10",
                                                                            id="compare-summary-select-top-10",
                                                                            size="sm",
                                                                            color="secondary",
                                                                            outline=True,
                                                                            title="Select first 10 models",
                                                                        ),
                                                                        dbc.Button(
                                                                            "Clear Selection",
                                                                            id="compare-summary-clear-selection",
                                                                            size="sm",
                                                                            color="secondary",
                                                                            outline=True,
                                                                            title="Clear all selections",
                                                                        ),
                                                                    ],
                                                                    size="sm",
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                # Show formula column checkbox
                                                                dbc.Checklist(
                                                                    id="compare-summary-show-formula",
                                                                    options=[
                                                                        {
                                                                            "label": " Show Formula",
                                                                            "value": "show",
                                                                        },
                                                                    ],
                                                                    value=[],  # Default: hidden
                                                                    inline=True,
                                                                    style={"fontSize": "10px"},
                                                                    input_style={
                                                                        "marginRight": "4px"
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                # Show parameters column checkbox
                                                                dbc.Checklist(
                                                                    id="compare-summary-show-parameters",
                                                                    options=[
                                                                        {
                                                                            "label": " Show Parameters",
                                                                            "value": "show",
                                                                        },
                                                                    ],
                                                                    value=[],  # Default: hidden
                                                                    inline=True,
                                                                    style={"fontSize": "10px"},
                                                                    input_style={
                                                                        "marginRight": "4px"
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                # Show residual stats checkbox (Max P-Value, Max VIF)
                                                                dbc.Checklist(
                                                                    id="compare-summary-show-residual-stats",
                                                                    options=[
                                                                        {
                                                                            "label": " Show Residual Stats",
                                                                            "value": "show",
                                                                        },
                                                                    ],
                                                                    value=[],  # Default: hidden
                                                                    inline=True,
                                                                    style={"fontSize": "10px"},
                                                                    input_style={
                                                                        "marginRight": "4px"
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                html.Span(
                                                                    id="compare-summary-selection-count",
                                                                    style={
                                                                        "fontSize": "11px",
                                                                        "color": "#0066cc",
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                    ],
                                                    className="mb-2",
                                                    justify="between",
                                                ),
                                                dcc.Loading(
                                                    id="loading-summary-table",
                                                    type="circle",
                                                    color="#2e7d32",
                                                    children=[
                                                        html.Div(
                                                            id="compare-summary-table",
                                                            children=dash_table.DataTable(
                                                                id="compare-summary-datatable",
                                                                data=[],
                                                                columns=[
                                                                    {
                                                                        "name": "Loading",
                                                                        "id": "loading",
                                                                    }
                                                                ],
                                                                row_selectable="multi",
                                                                selected_rows=[],
                                                            ),
                                                        )
                                                    ],
                                                ),
                                            ]
                                        ),
                                        id="compare-summary-collapse",
                                        is_open=True,
                                    ),
                                ]
                            ),
                        ],
                        width=12,
                    ),
                ],
                className="mb-3",
            ),
            # Detailed Metrics Table - By selected aggregation
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Div(
                                                [
                                                    html.Span(
                                                        "Metrics by Aggregation",
                                                        style={
                                                            "fontWeight": "bold",
                                                            "fontSize": "15px",
                                                        },
                                                    ),
                                                    html.Span(
                                                        " (select metric below)",
                                                        style={
                                                            "fontSize": "10px",
                                                            "color": "rgba(255,255,255,0.7)",
                                                            "marginLeft": "8px",
                                                        },
                                                    ),
                                                ]
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        html.I(className="fas fa-download"),
                                                        id="compare-metrics-export-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Export to CSV",
                                                        style={
                                                            "padding": "0",
                                                            "fontSize": "11px",
                                                            "color": "white",
                                                            "marginRight": "6px",
                                                        },
                                                    ),
                                                    dcc.Download(id="compare-metrics-download"),
                                                    html.Span(
                                                        "|",
                                                        style={
                                                            "marginRight": "6px",
                                                            "color": "rgba(255,255,255,0.5)",
                                                        },
                                                    ),
                                                    dbc.Button(
                                                        html.I(className="fas fa-chevron-up"),
                                                        id="compare-metrics-collapse-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Collapse",
                                                        style={
                                                            "padding": "0",
                                                            "fontSize": "11px",
                                                            "color": "white",
                                                        },
                                                    ),
                                                ],
                                                style={"marginLeft": "auto"},
                                            ),
                                        ],
                                        className="card-header-green d-flex align-items-center justify-content-between",
                                    ),
                                    dbc.Collapse(
                                        dbc.CardBody(
                                            [
                                                # Metric selector and Table Aggregation row
                                                dbc.Row(
                                                    [
                                                        # Metric selector
                                                        dbc.Col(
                                                            [
                                                                html.Label(
                                                                    "Metric:",
                                                                    style={
                                                                        "fontSize": "11px",
                                                                        "fontWeight": "bold",
                                                                        "marginRight": "8px",
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                dcc.Dropdown(
                                                                    id="compare-metrics-selector",
                                                                    options=[
                                                                        {
                                                                            "label": "RMSE",
                                                                            "value": "rmse",
                                                                        },
                                                                        {
                                                                            "label": "MAE",
                                                                            "value": "mae",
                                                                        },
                                                                        {
                                                                            "label": "MAPE",
                                                                            "value": "mape",
                                                                        },
                                                                        {
                                                                            "label": "SMAPE",
                                                                            "value": "smape",
                                                                        },
                                                                        {
                                                                            "label": "R-squared",
                                                                            "value": "r_squared",
                                                                        },
                                                                        {
                                                                            "label": "MDA",
                                                                            "value": "mda",
                                                                        },
                                                                    ],
                                                                    value="rmse",
                                                                    clearable=False,
                                                                    style={
                                                                        "width": "150px",
                                                                        "fontSize": "12px",
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                        # Separator
                                                        dbc.Col(
                                                            [
                                                                html.Span(
                                                                    "|",
                                                                    style={
                                                                        "color": "rgba(255,255,255,0.3)",
                                                                        "margin": "0 12px",
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                            className="d-flex align-items-center",
                                                        ),
                                                        # Table Aggregation
                                                        dbc.Col(
                                                            [
                                                                html.Label(
                                                                    "Aggregate By:",
                                                                    style={
                                                                        "fontSize": "11px",
                                                                        "fontWeight": "bold",
                                                                        "marginRight": "8px",
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                dbc.Checklist(
                                                                    id="compare-table-agg",
                                                                    options=DATE_HIERARCHY_OPTIONS,
                                                                    value=[
                                                                        "split"
                                                                    ],  # Default to split
                                                                    inline=True,
                                                                    className="aggregation-checklist",
                                                                    labelStyle={
                                                                        "fontSize": "10px",
                                                                        "marginRight": "8px",
                                                                        "fontWeight": "500",
                                                                    },
                                                                    inputStyle={
                                                                        "marginRight": "3px"
                                                                    },
                                                                ),
                                                            ],
                                                            width="auto",
                                                        ),
                                                    ],
                                                    className="mb-2 align-items-center",
                                                ),
                                                dcc.Loading(
                                                    id="loading-metrics-table",
                                                    type="circle",
                                                    color="#2e7d32",
                                                    children=[html.Div(id="compare-metrics-table")],
                                                ),
                                            ]
                                        ),
                                        id="compare-metrics-collapse",
                                        is_open=True,
                                    ),
                                ]
                            ),
                        ],
                        width=12,
                    ),
                ]
            ),
            # Model Analysis Panel - Coefficients + Residual Plots/Scatterplot/Partial Resid
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Model Analysis", style={"fontWeight": "bold"}
                                            ),
                                            html.Span(
                                                " (select exactly one model from Summary Statistics)",
                                                style={
                                                    "fontSize": "10px",
                                                    "color": "#666",
                                                    "marginLeft": "10px",
                                                },
                                            ),
                                            html.Span(
                                                [
                                                    dbc.ButtonGroup(
                                                        [
                                                            dbc.Button(
                                                                "Actual vs Fitted",
                                                                id="compare-view-actualfitted-btn",
                                                                color="success",
                                                                size="sm",
                                                                title="Plot actual values vs model fitted values",
                                                            ),
                                                            dbc.Button(
                                                                "Resid vs Fitted",
                                                                id="compare-view-residfitted-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="Plot residuals vs fitted values",
                                                            ),
                                                            dbc.Button(
                                                                "ACF/PACF",
                                                                id="compare-view-acf-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="Autocorrelation and partial autocorrelation",
                                                            ),
                                                            dbc.Button(
                                                                "Residual Diag",
                                                                id="compare-view-residual-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="Residual diagnostic plots (Q-Q, histogram)",
                                                            ),
                                                            dbc.Button(
                                                                "Scatterplot",
                                                                id="compare-view-scatter-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="Scatterplot of actual vs predicted",
                                                            ),
                                                            dbc.Button(
                                                                "Partial Resid",
                                                                id="compare-view-partial-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="Partial residual plots by variable",
                                                            ),
                                                            dbc.Button(
                                                                "SHAP Summary",
                                                                id="compare-view-shap-summary-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="SHAP summary plot (beeswarm)",
                                                            ),
                                                            dbc.Button(
                                                                "SHAP Temporal",
                                                                id="compare-view-shap-temporal-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="SHAP values over time",
                                                            ),
                                                            dbc.Button(
                                                                "PDP",
                                                                id="compare-view-pdp-btn",
                                                                color="secondary",
                                                                outline=True,
                                                                size="sm",
                                                                title="Partial dependence plots",
                                                            ),
                                                        ],
                                                        size="sm",
                                                        className="ms-3",
                                                    ),
                                                    dbc.Button(
                                                        html.I(className="fas fa-chevron-up"),
                                                        id="compare-residual-panel-collapse-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Collapse",
                                                        style={
                                                            "padding": "0 5px",
                                                            "marginLeft": "10px",
                                                        },
                                                    ),
                                                ],
                                                style={"float": "right"},
                                            ),
                                        ],
                                        className="card-header-green",
                                    ),
                                    dbc.Collapse(
                                        dbc.CardBody(
                                            [
                                                dbc.Row(
                                                    [
                                                        # Left side - Coefficients table
                                                        dbc.Col(
                                                            [
                                                                html.H6(
                                                                    "Model Coefficients",
                                                                    style={
                                                                        "color": "#2e7d32",
                                                                        "marginBottom": "10px",
                                                                    },
                                                                ),
                                                                html.Div(
                                                                    id="compare-coefficients-table",
                                                                    style={
                                                                        "maxHeight": "550px",
                                                                        "overflowY": "auto",
                                                                    },
                                                                ),
                                                            ],
                                                            width=4,
                                                            style={
                                                                "borderRight": "1px solid #dee2e6",
                                                                "paddingRight": "15px",
                                                            },
                                                        ),
                                                        # Right side - Plots
                                                        dbc.Col(
                                                            [
                                                                # View-specific controls
                                                                html.Div(
                                                                    id="compare-view-controls",
                                                                    className="mb-2",
                                                                ),
                                                                # View content
                                                                html.Div(id="compare-view-content"),
                                                            ],
                                                            width=8,
                                                        ),
                                                    ]
                                                ),
                                            ]
                                        ),
                                        id="compare-residual-panel-collapse",
                                        is_open=True,  # Default to shown
                                    ),
                                ]
                            ),
                        ],
                        width=12,
                    ),
                ],
                className="mb-3",
            ),
            # Variables Panel - Show distinct variables in filtered models
            # Shown by default (not part of Advanced Panels)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Variables in Filtered Models",
                                                style={"fontWeight": "bold"},
                                            ),
                                            html.Span(
                                                " (unique variables across all selected models)",
                                                style={
                                                    "fontSize": "10px",
                                                    "color": "#666",
                                                    "marginLeft": "10px",
                                                },
                                            ),
                                            dbc.Button(
                                                html.I(className="fas fa-chevron-up"),
                                                id="compare-variables-panel-collapse-btn",
                                                color="link",
                                                size="sm",
                                                title="Collapse",
                                                style={"padding": "0 5px", "float": "right"},
                                            ),
                                        ],
                                        className="card-header-green",
                                    ),
                                    dbc.Collapse(
                                        dbc.CardBody(
                                            [
                                                dbc.Row(
                                                    [
                                                        dbc.Col(
                                                            [
                                                                # Variable count summary
                                                                html.Div(
                                                                    [
                                                                        html.Span(
                                                                            id="compare-variables-count",
                                                                            children="0 unique variables",
                                                                            style={
                                                                                "fontSize": "13px",
                                                                                "fontWeight": "bold",
                                                                                "color": "#10b981",
                                                                            },
                                                                        ),
                                                                        html.Span(
                                                                            " found across filtered models",
                                                                            style={
                                                                                "fontSize": "11px",
                                                                                "color": "#94a3b8",
                                                                                "marginLeft": "5px",
                                                                            },
                                                                        ),
                                                                    ],
                                                                    style={"marginBottom": "12px"},
                                                                ),
                                                                # Variables display
                                                                html.Div(
                                                                    id="compare-variables-list",
                                                                    style={
                                                                        "maxHeight": "300px",
                                                                        "overflowY": "auto",
                                                                    },
                                                                ),
                                                            ],
                                                            width=12,
                                                        ),
                                                    ]
                                                ),
                                            ]
                                        ),
                                        id="compare-variables-panel-collapse",
                                        is_open=True,
                                    ),
                                ]
                            ),
                        ],
                        width=12,
                    ),
                ],
                className="mb-3",
            ),
            # Advanced Panels Container (Model Ranking, Quick Compare, Parallel Coords)
            # Hidden by default, shown when "Show Advanced Panels" checkbox is checked
            html.Div(
                [
                    # Model Ranking Dashboard with Weighted Scoring
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    dbc.Card(
                                        [
                                            dbc.CardHeader(
                                                [
                                                    html.Span(
                                                        "Model Ranking",
                                                        style={"fontWeight": "bold"},
                                                    ),
                                                    html.Span(
                                                        " (customize weights to rank models)",
                                                        style={
                                                            "fontSize": "10px",
                                                            "color": "#666",
                                                            "marginLeft": "10px",
                                                        },
                                                    ),
                                                    dbc.Button(
                                                        html.I(className="fas fa-chevron-down"),
                                                        id="compare-ranking-collapse-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Expand",
                                                        style={
                                                            "padding": "0 5px",
                                                            "float": "right",
                                                        },
                                                    ),
                                                ],
                                                className="card-header-green",
                                            ),
                                            dbc.Collapse(
                                                dbc.CardBody(
                                                    [
                                                        dbc.Row(
                                                            [
                                                                # Weight sliders column
                                                                dbc.Col(
                                                                    [
                                                                        html.H6(
                                                                            "Metric Weights",
                                                                            style={
                                                                                "color": "#2e7d32",
                                                                                "marginBottom": "10px",
                                                                            },
                                                                        ),
                                                                        html.P(
                                                                            "Adjust weights to customize model ranking (0-100%)",
                                                                            style={
                                                                                "fontSize": "10px",
                                                                                "color": "#6c757d",
                                                                            },
                                                                        ),
                                                                        # Test SMAPE weight
                                                                        dbc.Row(
                                                                            [
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Test SMAPE",
                                                                                            style={
                                                                                                "fontSize": "10px"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=4,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        dcc.Slider(
                                                                                            id="compare-rank-weight-smape",
                                                                                            min=0,
                                                                                            max=100,
                                                                                            value=30,
                                                                                            marks={
                                                                                                0: "0",
                                                                                                50: "50",
                                                                                                100: "100",
                                                                                            },
                                                                                            tooltip={
                                                                                                "placement": "bottom"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=6,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Span(
                                                                                            id="compare-rank-weight-smape-val",
                                                                                            children="30%",
                                                                                            style={
                                                                                                "fontSize": "10px",
                                                                                                "fontWeight": "bold",
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=2,
                                                                                ),
                                                                            ],
                                                                            className="mb-2",
                                                                        ),
                                                                        # Test R² weight
                                                                        dbc.Row(
                                                                            [
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Test R²",
                                                                                            style={
                                                                                                "fontSize": "10px"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=4,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        dcc.Slider(
                                                                                            id="compare-rank-weight-rsq",
                                                                                            min=0,
                                                                                            max=100,
                                                                                            value=30,
                                                                                            marks={
                                                                                                0: "0",
                                                                                                50: "50",
                                                                                                100: "100",
                                                                                            },
                                                                                            tooltip={
                                                                                                "placement": "bottom"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=6,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Span(
                                                                                            id="compare-rank-weight-rsq-val",
                                                                                            children="30%",
                                                                                            style={
                                                                                                "fontSize": "10px",
                                                                                                "fontWeight": "bold",
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=2,
                                                                                ),
                                                                            ],
                                                                            className="mb-2",
                                                                        ),
                                                                        # Durbin-Watson weight
                                                                        dbc.Row(
                                                                            [
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Durbin-Watson",
                                                                                            style={
                                                                                                "fontSize": "10px"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=4,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        dcc.Slider(
                                                                                            id="compare-rank-weight-dw",
                                                                                            min=0,
                                                                                            max=100,
                                                                                            value=20,
                                                                                            marks={
                                                                                                0: "0",
                                                                                                50: "50",
                                                                                                100: "100",
                                                                                            },
                                                                                            tooltip={
                                                                                                "placement": "bottom"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=6,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Span(
                                                                                            id="compare-rank-weight-dw-val",
                                                                                            children="20%",
                                                                                            style={
                                                                                                "fontSize": "10px",
                                                                                                "fontWeight": "bold",
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=2,
                                                                                ),
                                                                            ],
                                                                            className="mb-2",
                                                                        ),
                                                                        # Max P-Value weight
                                                                        dbc.Row(
                                                                            [
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Max P-Value",
                                                                                            style={
                                                                                                "fontSize": "10px"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=4,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        dcc.Slider(
                                                                                            id="compare-rank-weight-pval",
                                                                                            min=0,
                                                                                            max=100,
                                                                                            value=20,
                                                                                            marks={
                                                                                                0: "0",
                                                                                                50: "50",
                                                                                                100: "100",
                                                                                            },
                                                                                            tooltip={
                                                                                                "placement": "bottom"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=6,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Span(
                                                                                            id="compare-rank-weight-pval-val",
                                                                                            children="20%",
                                                                                            style={
                                                                                                "fontSize": "10px",
                                                                                                "fontWeight": "bold",
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    width=2,
                                                                                ),
                                                                            ],
                                                                            className="mb-2",
                                                                        ),
                                                                        # Total weight display
                                                                        html.Div(
                                                                            [
                                                                                html.Strong(
                                                                                    "Total Weight: ",
                                                                                    style={
                                                                                        "fontSize": "11px"
                                                                                    },
                                                                                ),
                                                                                html.Span(
                                                                                    id="compare-rank-weight-total",
                                                                                    children="100%",
                                                                                    style={
                                                                                        "fontSize": "11px",
                                                                                        "color": "#28a745",
                                                                                    },
                                                                                ),
                                                                            ],
                                                                            className="weight-display",
                                                                            style={
                                                                                "marginTop": "10px",
                                                                                "padding": "5px",
                                                                                "borderRadius": "4px",
                                                                            },
                                                                        ),
                                                                    ],
                                                                    width=4,
                                                                    style={
                                                                        "borderRight": "1px solid #dee2e6",
                                                                        "paddingRight": "15px",
                                                                    },
                                                                ),
                                                                # Ranking results column
                                                                dbc.Col(
                                                                    [
                                                                        html.H6(
                                                                            "Ranking Results",
                                                                            style={
                                                                                "color": "#2e7d32",
                                                                                "marginBottom": "10px",
                                                                            },
                                                                        ),
                                                                        dcc.Loading(
                                                                            id="loading-ranking-results",
                                                                            type="circle",
                                                                            color="#2e7d32",
                                                                            children=[
                                                                                html.Div(
                                                                                    id="compare-ranking-results"
                                                                                )
                                                                            ],
                                                                        ),
                                                                    ],
                                                                    width=8,
                                                                ),
                                                            ]
                                                        ),
                                                    ]
                                                ),
                                                id="compare-ranking-collapse",
                                                is_open=False,  # Default to hidden
                                            ),
                                        ]
                                    ),
                                ],
                                width=12,
                            ),
                        ],
                        className="mb-3",
                    ),
                    # Quick Compare Panel - Side-by-side comparison of 2-3 models
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    dbc.Card(
                                        [
                                            dbc.CardHeader(
                                                [
                                                    html.Span(
                                                        "Quick Compare",
                                                        style={"fontWeight": "bold"},
                                                    ),
                                                    html.Span(
                                                        " (select 2-3 models from Summary Statistics)",
                                                        style={
                                                            "fontSize": "10px",
                                                            "color": "#666",
                                                            "marginLeft": "10px",
                                                        },
                                                    ),
                                                    dbc.Button(
                                                        html.I(className="fas fa-chevron-down"),
                                                        id="compare-quick-compare-collapse-btn",
                                                        color="link",
                                                        size="sm",
                                                        title="Expand",
                                                        style={
                                                            "padding": "0 5px",
                                                            "float": "right",
                                                        },
                                                    ),
                                                ],
                                                className="card-header-green",
                                            ),
                                            dbc.Collapse(
                                                dbc.CardBody(
                                                    [
                                                        dcc.Loading(
                                                            id="loading-quick-compare",
                                                            type="circle",
                                                            color="#2e7d32",
                                                            children=[
                                                                html.Div(
                                                                    id="compare-quick-compare-content"
                                                                )
                                                            ],
                                                        ),
                                                    ]
                                                ),
                                                id="compare-quick-compare-collapse",
                                                is_open=False,
                                            ),
                                        ]
                                    ),
                                ],
                                width=12,
                            ),
                        ],
                        className="mb-3",
                    ),
                ],
                id="compare-advanced-panels-container",
                style={"display": "none"},
            ),  # End of Advanced Panels Container
            # Hidden elements for callback compatibility
            html.Div(
                [
                    dbc.Button(id="compare-coefficients-collapse-btn", style={"display": "none"}),
                    dbc.Collapse(id="compare-coefficients-collapse", is_open=True, children=[]),
                    # Hidden placeholder for prediction intervals checkbox (created dynamically in view controls)
                    dbc.Checklist(
                        id="compare-actualfitted-show-intervals-visible", options=[], value=[]
                    ),
                    # Hidden placeholder for PDP variable dropdown (created dynamically in view controls)
                    dcc.Dropdown(
                        id="compare-pdp-variable-visible",
                        options=[],
                        value=None,
                        style={"display": "none"},
                    ),
                ],
                style={"display": "none"},
            ),
            # Warning for model selection with progress indicator
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardBody(
                                        [
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            html.Div(
                                                                [
                                                                    html.Span(
                                                                        "Selected: ",
                                                                        style={
                                                                            "fontSize": "12px",
                                                                            "color": "#666",
                                                                        },
                                                                    ),
                                                                    html.Span(
                                                                        id="compare-selection-progress-count",
                                                                        children="0",
                                                                        style={
                                                                            "fontSize": "14px",
                                                                            "fontWeight": "bold",
                                                                            "color": "#2e7d32",
                                                                        },
                                                                    ),
                                                                    html.Span(
                                                                        " / 20 recommended max",
                                                                        style={
                                                                            "fontSize": "11px",
                                                                            "color": "#999",
                                                                        },
                                                                    ),
                                                                ]
                                                            ),
                                                        ],
                                                        width=4,
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Progress(
                                                                id="compare-selection-progress-bar",
                                                                value=0,
                                                                max=20,
                                                                color="success",
                                                                style={"height": "10px"},
                                                            ),
                                                        ],
                                                        width=8,
                                                    ),
                                                ],
                                                align="center",
                                            ),
                                        ],
                                        style={"padding": "8px 15px"},
                                    ),
                                ],
                                className="progress-section",
                                style={"marginBottom": "10px", "border": "1px solid #e9ecef"},
                            ),
                            dbc.Alert(
                                id="compare-model-warning",
                                color="warning",
                                is_open=False,
                                dismissable=True,
                                style={"marginBottom": "10px"},
                            ),
                        ]
                    )
                ]
            ),
            # Stores
            dcc.Store(id="compare-selected-models", data=[]),
            dcc.Store(id="compare-all-model-data", data=model_table_data),
            dcc.Store(
                id="compare-summary-selected-model", data=None
            ),  # Track single model selected from summary
            dcc.Store(id="compare-current-view", data="actualfitted"),  # Track current view type
            dcc.Store(
                id="grouped-analysis-store", data=False, storage_type="session"
            ),  # Grouped analysis mode (shared across tabs)
            # Hidden dropdowns for scatter/partial controls - referenced by callbacks
            html.Div(
                [
                    dcc.Dropdown(
                        id="compare-scatter-x",
                        options=[],
                        placeholder="Select X variable...",
                    ),
                    dcc.Dropdown(
                        id="compare-scatter-y",
                        options=[
                            {"label": "Actuals", "value": "actuals"},
                            {"label": "Fitted", "value": "fitted"},
                            {"label": "Residuals", "value": "residuals"},
                        ],
                        value="actuals",
                        placeholder="Select Y variable...",
                    ),
                    dcc.Dropdown(
                        id="compare-partial-variable",
                        options=[],
                        placeholder="Select variable...",
                    ),
                    # Hidden button placeholder for removed Pred Intervals button (prevents callback errors)
                    dbc.Button(id="compare-view-intervals-btn", style={"display": "none"}),
                ],
                id="compare-scatter-partial-controls",
                style={"display": "none"},
            ),
        ],
        fluid=True,
        className="model-comparison-page",
    )

    return layout
