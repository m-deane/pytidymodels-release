"""Data Explorer page layout - Raw data tables with filtering."""

from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
import pandas as pd

from py_visualize.dash.utils.data_processing import (
    get_unique_values,
    get_model_unique_values,
)


def create_data_explorer_layout(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
) -> dbc.Container:
    """
    Create the Data Explorer page layout for viewing raw extract_outputs() data.

    Features:
    - Same filter bar as Model Comparison tab
    - Dataset selector (Outputs, Coefficients, Stats)
    - Full data table with all columns visible
    - Export to CSV/Excel functionality
    - Column visibility toggle

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs from extract_outputs()
    coefficients : pd.DataFrame
        Coefficients from extract_outputs()
    stats : pd.DataFrame
        Stats from extract_outputs()

    Returns
    -------
    dbc.Container
        Page layout container
    """
    # Get available options for filters
    wflow_options = []
    if "wflow_id" in outputs.columns:
        wflow_values = get_unique_values(outputs, "wflow_id")
        wflow_options = [{"label": w, "value": w} for w in wflow_values]

    model_group_options = []
    if "model_group_name" in outputs.columns:
        mg_values = get_unique_values(outputs, "model_group_name")
        model_group_options = [{"label": mg, "value": mg} for mg in mg_values]

    group_options = []
    if "group" in outputs.columns:
        group_values = get_unique_values(outputs, "group")
        group_options = [{"label": g, "value": g} for g in group_values]

    model_type_options = []
    if "model" in outputs.columns:
        model_values = get_unique_values(outputs, "model")
        model_type_options = [{"label": m, "value": m} for m in model_values]

    # Get model unique values for MODEL filter
    model_unique_values = get_model_unique_values(outputs)
    model_filter_options = [{"label": m, "value": m} for m in model_unique_values]
    total_models = len(model_unique_values)

    # Year options from date column
    year_options = []
    if "date" in outputs.columns:
        try:
            outputs_dates = pd.to_datetime(outputs["date"], errors="coerce")
            years = sorted(outputs_dates.dt.year.dropna().unique())
            year_options = [{"label": str(int(y)), "value": int(y)} for y in years]
        except Exception:
            pass

    # Get all column names for each dataset
    output_columns = list(outputs.columns) if not outputs.empty else []
    coef_columns = list(coefficients.columns) if not coefficients.empty else []
    stats_columns = list(stats.columns) if not stats.empty else []

    layout = dbc.Container(
        [
            # Page header
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.H5("Data Explorer", className="mb-0"),
                            html.Small(
                                "View and filter raw data from extract_outputs()",
                                style={"color": "#6c757d"},
                            ),
                        ]
                    ),
                ],
                className="mb-3",
            ),
            # Filter row - same as Model Comparison
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "WORKFLOW",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-wflow-filter",
                                options=wflow_options,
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
                                "MODEL GROUP",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-model-group-filter",
                                options=model_group_options,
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
                                "GROUP",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-group-filter",
                                options=group_options,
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
                            html.Label(
                                "MODEL",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-model-filter",
                                options=model_filter_options,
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
                                "MODEL TYPE",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-model-type-filter",
                                options=model_type_options,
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
                            html.Label(
                                "SPLIT",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-split-filter",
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
                            html.Label(
                                "YEAR",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-year-filter",
                                options=year_options,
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
                            html.Label(
                                "MONTH",
                                style={
                                    "fontSize": "10px",
                                    "fontWeight": "bold",
                                    "color": "#6c757d",
                                },
                            ),
                            dcc.Dropdown(
                                id="explorer-month-filter",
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
                                        id="explorer-filter-model-count",
                                        children=f"{total_models}",
                                        style={
                                            "fontSize": "11px",
                                            "fontWeight": "bold",
                                            "color": "#10b981",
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
                                id="explorer-reset-all-filters",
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
            # Dataset selector and controls row
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label("Dataset", style={"fontSize": "11px", "fontWeight": "bold"}),
                            dbc.RadioItems(
                                id="explorer-dataset-selector",
                                options=[
                                    {
                                        "label": f" Outputs ({len(outputs):,} rows)",
                                        "value": "outputs",
                                    },
                                    {
                                        "label": f" Coefficients ({len(coefficients):,} rows)",
                                        "value": "coefficients",
                                    },
                                    {"label": f" Stats ({len(stats):,} rows)", "value": "stats"},
                                ],
                                value="outputs",
                                inline=True,
                                style={"fontSize": "12px"},
                                input_style={"marginRight": "5px"},
                                label_style={"marginRight": "20px"},
                            ),
                        ],
                        width=6,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Rows per page", style={"fontSize": "11px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="explorer-rows-per-page",
                                options=[
                                    {"label": "10", "value": 10},
                                    {"label": "25", "value": 25},
                                    {"label": "50", "value": 50},
                                    {"label": "100", "value": 100},
                                ],
                                value=25,
                                clearable=False,
                                searchable=False,
                                style={"width": "80px", "fontSize": "11px"},
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Column Visibility",
                                style={"fontSize": "11px", "fontWeight": "bold"},
                            ),
                            dcc.Dropdown(
                                id="explorer-column-visibility",
                                options=[{"label": col, "value": col} for col in output_columns],
                                value=output_columns,  # All columns visible by default
                                multi=True,
                                placeholder="Select columns...",
                                style={"fontSize": "11px"},
                            ),
                        ],
                        width=3,
                    ),
                    dbc.Col(
                        [
                            html.Label("Export", style={"fontSize": "11px", "fontWeight": "bold"}),
                            html.Div(
                                [
                                    dbc.Button(
                                        [
                                            html.I(
                                                className="fas fa-download",
                                                style={"marginRight": "5px"},
                                            ),
                                            "CSV",
                                        ],
                                        id="explorer-export-csv",
                                        color="success",
                                        size="sm",
                                        outline=True,
                                        style={"fontSize": "11px", "marginRight": "5px"},
                                    ),
                                    dbc.Button(
                                        [
                                            html.I(
                                                className="fas fa-file-excel",
                                                style={"marginRight": "5px"},
                                            ),
                                            "Excel",
                                        ],
                                        id="explorer-export-excel",
                                        color="success",
                                        size="sm",
                                        outline=True,
                                        style={"fontSize": "11px"},
                                    ),
                                ]
                            ),
                        ],
                        width=2,
                    ),
                ],
                className="mb-3",
            ),
            # Download components
            dcc.Download(id="explorer-download-csv"),
            dcc.Download(id="explorer-download-excel"),
            # Data table container
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(
                                id="explorer-table-container",
                                children=[
                                    # Table info header
                                    html.Div(
                                        [
                                            html.Span(
                                                id="explorer-table-info",
                                                children="Showing outputs data",
                                                style={
                                                    "fontSize": "12px",
                                                    "color": "#10b981",
                                                    "fontWeight": "bold",
                                                },
                                            ),
                                        ],
                                        className="mb-2",
                                    ),
                                    # DataTable
                                    dash_table.DataTable(
                                        id="explorer-data-table",
                                        data=[],
                                        columns=[],
                                        page_size=25,
                                        page_action="native",
                                        page_current=0,
                                        sort_action="native",
                                        sort_mode="multi",
                                        filter_action="native",
                                        row_selectable=False,
                                        style_table={
                                            "overflowX": "auto",
                                            "minWidth": "100%",
                                        },
                                        style_cell={
                                            "textAlign": "left",
                                            "padding": "8px 12px",
                                            "fontSize": "11px",
                                            "fontFamily": "monospace",
                                            "minWidth": "80px",
                                            "maxWidth": "300px",
                                            "overflow": "hidden",
                                            "textOverflow": "ellipsis",
                                            "backgroundColor": "#1e293b",
                                            "color": "#e2e8f0",
                                            "border": "1px solid #334155",
                                        },
                                        style_header={
                                            "backgroundColor": "#0f172a",
                                            "fontWeight": "bold",
                                            "fontSize": "11px",
                                            "color": "#10b981",
                                            "border": "1px solid #334155",
                                            "textAlign": "left",
                                        },
                                        style_data_conditional=[
                                            {
                                                "if": {"row_index": "odd"},
                                                "backgroundColor": "#1a2332",
                                            },
                                            {
                                                "if": {"state": "active"},
                                                "backgroundColor": "#2d3748",
                                                "border": "1px solid #10b981",
                                            },
                                        ],
                                        style_filter={
                                            "backgroundColor": "#0f172a",
                                            "color": "#e2e8f0",
                                            "border": "1px solid #334155",
                                        },
                                        tooltip_delay=0,
                                        tooltip_duration=None,
                                        css=[
                                            {
                                                "selector": ".dash-table-tooltip",
                                                "rule": """
                                    background-color: #1e293b !important;
                                    color: #e2e8f0 !important;
                                    border: 1px solid #10b981 !important;
                                    border-radius: 4px !important;
                                    font-family: monospace !important;
                                    font-size: 11px !important;
                                    max-width: 500px !important;
                                """,
                                            }
                                        ],
                                    ),
                                ],
                            ),
                        ]
                    ),
                ]
            ),
            # Stores for column options per dataset
            dcc.Store(id="explorer-output-columns", data=output_columns),
            dcc.Store(id="explorer-coef-columns", data=coef_columns),
            dcc.Store(id="explorer-stats-columns", data=stats_columns),
            # Store filtered row count
            dcc.Store(id="explorer-filtered-count", data=0),
        ],
        fluid=True,
        className="px-4 py-3",
    )

    return layout
