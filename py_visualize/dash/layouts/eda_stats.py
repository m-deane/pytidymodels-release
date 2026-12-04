"""Statistical Tests sub-tab layout for EDA."""

from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
from typing import Optional, List


def get_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Get numeric column names from dataframe."""
    if df is None or df.empty:
        return []
    return df.select_dtypes(include=["number"]).columns.tolist()


def create_eda_stats_layout(
    processed_data: Optional[pd.DataFrame] = None,
) -> dbc.Container:
    """
    Create the Statistical Tests sub-tab layout.

    Features:
    - Variable selection (feature and optional target)
    - Test category selection checkboxes
    - Run Tests button
    - Traffic light summary cards
    - Detailed results table

    Parameters
    ----------
    processed_data : pd.DataFrame, optional
        Processed data for statistical analysis

    Returns
    -------
    dbc.Container
        Layout container
    """
    # Get column options
    numeric_cols = get_numeric_columns(processed_data) if processed_data is not None else []
    col_options = [{"label": col, "value": col} for col in numeric_cols]

    # Default selections
    default_feature = numeric_cols[0] if numeric_cols else None
    default_target = numeric_cols[1] if len(numeric_cols) > 1 else None

    # Data availability message
    if processed_data is None or processed_data.empty:
        data_status = dbc.Alert(
            [
                html.I(className="fas fa-info-circle me-2"),
                "No processed data available. Pass ",
                html.Code("processed_data"),
                " to ",
                html.Code("create_dashboard()"),
                " to enable Statistical Tests.",
            ],
            color="warning",
            className="mb-3",
        )
    else:
        data_status = dbc.Alert(
            [
                html.I(className="fas fa-check-circle me-2"),
                f"Data loaded: {len(processed_data):,} rows, {len(numeric_cols)} numeric columns",
            ],
            color="success",
            className="mb-3",
            dismissable=True,
        )

    layout = dbc.Container(
        [
            # Data status
            data_status,
            # Main content row
            dbc.Row(
                [
                    # Left panel - Controls
                    dbc.Col(
                        [
                            # Variable Selection Card
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Variable Selection",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                        ],
                                        className="card-header-green",
                                    ),
                                    dbc.CardBody(
                                        [
                                            # Feature variable
                                            html.Label(
                                                "Feature Variable", className="section-label"
                                            ),
                                            html.I(
                                                className="fas fa-info-circle ms-1",
                                                id="stats-feature-tooltip",
                                                style={
                                                    "fontSize": "10px",
                                                    "color": "#64748b",
                                                    "cursor": "help",
                                                },
                                            ),
                                            dbc.Tooltip(
                                                "The variable to run statistical tests on",
                                                target="stats-feature-tooltip",
                                                placement="right",
                                            ),
                                            dcc.Dropdown(
                                                id="stats-feature-variable",
                                                options=col_options,
                                                value=default_feature,
                                                clearable=False,
                                                placeholder="Select feature...",
                                                className="mb-3",
                                                style={"fontSize": "12px"},
                                            ),
                                            # Target variable (optional)
                                            html.Label(
                                                "Target Variable", className="section-label"
                                            ),
                                            html.Span(
                                                " (optional)",
                                                style={"fontSize": "10px", "color": "#64748b"},
                                            ),
                                            html.I(
                                                className="fas fa-info-circle ms-1",
                                                id="stats-target-tooltip",
                                                style={
                                                    "fontSize": "10px",
                                                    "color": "#64748b",
                                                    "cursor": "help",
                                                },
                                            ),
                                            dbc.Tooltip(
                                                "Required for correlation and Granger causality tests",
                                                target="stats-target-tooltip",
                                                placement="right",
                                            ),
                                            dcc.Dropdown(
                                                id="stats-target-variable",
                                                options=col_options,
                                                value=default_target,
                                                clearable=True,
                                                placeholder="Select target (optional)...",
                                                className="mb-3",
                                                style={"fontSize": "12px"},
                                            ),
                                            html.Hr(),
                                            # Test categories
                                            html.Label(
                                                "Test Categories", className="section-label mb-2"
                                            ),
                                            dbc.Checklist(
                                                id="stats-test-categories",
                                                options=[
                                                    {
                                                        "label": html.Span(
                                                            [
                                                                html.I(
                                                                    className="fas fa-chart-bar me-2"
                                                                ),
                                                                "Distribution",
                                                            ]
                                                        ),
                                                        "value": "distribution",
                                                    },
                                                    {
                                                        "label": html.Span(
                                                            [
                                                                html.I(
                                                                    className="fas fa-wave-square me-2"
                                                                ),
                                                                "Stationarity",
                                                            ]
                                                        ),
                                                        "value": "stationarity",
                                                    },
                                                    {
                                                        "label": html.Span(
                                                            [
                                                                html.I(
                                                                    className="fas fa-sync-alt me-2"
                                                                ),
                                                                "Autocorrelation",
                                                            ]
                                                        ),
                                                        "value": "autocorrelation",
                                                    },
                                                    {
                                                        "label": html.Span(
                                                            [
                                                                html.I(
                                                                    className="fas fa-project-diagram me-2"
                                                                ),
                                                                "Relationship",
                                                            ]
                                                        ),
                                                        "value": "relationship",
                                                    },
                                                    {
                                                        "label": html.Span(
                                                            [
                                                                html.I(
                                                                    className="fas fa-object-group me-2"
                                                                ),
                                                                "Multicollinearity",
                                                            ]
                                                        ),
                                                        "value": "multicollinearity",
                                                    },
                                                ],
                                                value=[
                                                    "distribution",
                                                    "stationarity",
                                                    "autocorrelation",
                                                ],
                                                className="stats-category-checklist",
                                                labelStyle={
                                                    "display": "block",
                                                    "marginBottom": "8px",
                                                    "fontSize": "12px",
                                                },
                                            ),
                                            html.Hr(),
                                            # Run button
                                            dbc.Button(
                                                [
                                                    html.I(className="fas fa-play me-2"),
                                                    "Run Tests",
                                                ],
                                                id="stats-run-tests-btn",
                                                color="success",
                                                className="w-100",
                                                size="lg",
                                            ),
                                        ]
                                    ),
                                ],
                                className="mb-3",
                            ),
                            # Test Reference Card
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Test Reference",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Show",
                                                        id="stats-reference-toggle",
                                                        color="link",
                                                        size="sm",
                                                        style={
                                                            "padding": "0",
                                                            "fontSize": "11px",
                                                            "color": "white",
                                                            "textDecoration": "none",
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
                                                html.Div(
                                                    [
                                                        html.H6(
                                                            "Distribution Tests",
                                                            className="text-success mb-2",
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("Shapiro-Wilk: "),
                                                                "Tests normality. p > 0.05 = normal.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "4px",
                                                            },
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("Skewness: "),
                                                                "|skew| < 0.5 = symmetric.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "4px",
                                                            },
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("Kurtosis: "),
                                                                "Measures tail heaviness. Normal = 3.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "8px",
                                                            },
                                                        ),
                                                        html.H6(
                                                            "Stationarity Tests",
                                                            className="text-success mb-2",
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("ADF: "),
                                                                "p < 0.05 = stationary.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "4px",
                                                            },
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("KPSS: "),
                                                                "p > 0.05 = stationary.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "8px",
                                                            },
                                                        ),
                                                        html.H6(
                                                            "Relationship Tests",
                                                            className="text-success mb-2",
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("Correlation: "),
                                                                "|r| > 0.7 = strong.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "4px",
                                                            },
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("Granger: "),
                                                                "p < 0.05 = predictive causality.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "4px",
                                                            },
                                                        ),
                                                        html.P(
                                                            [
                                                                html.Strong("VIF: "),
                                                                "< 5 = low multicollinearity.",
                                                            ],
                                                            style={
                                                                "fontSize": "11px",
                                                                "marginBottom": "4px",
                                                            },
                                                        ),
                                                    ]
                                                ),
                                            ]
                                        ),
                                        id="stats-reference-collapse",
                                        is_open=False,
                                    ),
                                ],
                                className="mb-3",
                            ),
                        ],
                        width=3,
                        className="left-column",
                    ),
                    # Right panel - Results
                    dbc.Col(
                        [
                            # Traffic Light Summary
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                id="stats-summary-title",
                                                children="Test Summary",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                id="stats-variable-badge",
                                                className="ms-2",
                                            ),
                                        ],
                                        className="card-header-green d-flex align-items-center",
                                    ),
                                    dbc.CardBody(
                                        [
                                            # Loading wrapper
                                            dcc.Loading(
                                                id="stats-loading",
                                                type="circle",
                                                color="#10b981",
                                                children=[
                                                    html.Div(
                                                        id="stats-traffic-lights",
                                                        children=[
                                                            html.P(
                                                                "Click 'Run Tests' to analyze the selected variable",
                                                                className="text-muted text-center",
                                                                style={"padding": "20px"},
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ]
                                    ),
                                ],
                                className="mb-3",
                            ),
                            # Detailed Results Table
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Detailed Results",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        [
                                                            html.I(
                                                                className="fas fa-download me-1"
                                                            ),
                                                            "Export",
                                                        ],
                                                        id="stats-export-btn",
                                                        color="link",
                                                        size="sm",
                                                        style={
                                                            "padding": "0",
                                                            "fontSize": "11px",
                                                            "color": "white",
                                                            "textDecoration": "none",
                                                        },
                                                    ),
                                                ],
                                                style={"marginLeft": "auto"},
                                            ),
                                        ],
                                        className="card-header-green d-flex align-items-center justify-content-between",
                                    ),
                                    dbc.CardBody(
                                        [
                                            html.Div(
                                                id="stats-results-table-container",
                                                children=[
                                                    dash_table.DataTable(
                                                        id="stats-results-table",
                                                        columns=[
                                                            {"name": "Category", "id": "category"},
                                                            {"name": "Test", "id": "test"},
                                                            {
                                                                "name": "Statistic",
                                                                "id": "statistic",
                                                                "type": "numeric",
                                                                "format": {"specifier": ".4f"},
                                                            },
                                                            {
                                                                "name": "P-Value",
                                                                "id": "p_value",
                                                                "type": "numeric",
                                                                "format": {"specifier": ".4f"},
                                                            },
                                                            {"name": "Result", "id": "result"},
                                                            {
                                                                "name": "Interpretation",
                                                                "id": "interpretation",
                                                            },
                                                        ],
                                                        data=[],
                                                        page_size=15,
                                                        style_table={
                                                            "overflowX": "auto",
                                                            "minWidth": "100%",
                                                        },
                                                        style_cell={
                                                            "textAlign": "left",
                                                            "padding": "10px 12px",
                                                            "fontSize": "12px",
                                                            "fontFamily": "monospace",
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
                                                        },
                                                        style_data_conditional=[
                                                            {
                                                                "if": {"row_index": "odd"},
                                                                "backgroundColor": "#1a2332",
                                                            },
                                                            {
                                                                "if": {
                                                                    "filter_query": '{result} = "🟢"',
                                                                },
                                                                "backgroundColor": "rgba(16, 185, 129, 0.1)",
                                                            },
                                                            {
                                                                "if": {
                                                                    "filter_query": '{result} = "🟡"',
                                                                },
                                                                "backgroundColor": "rgba(245, 158, 11, 0.1)",
                                                            },
                                                            {
                                                                "if": {
                                                                    "filter_query": '{result} = "🔴"',
                                                                },
                                                                "backgroundColor": "rgba(239, 68, 68, 0.1)",
                                                            },
                                                        ],
                                                        sort_action="native",
                                                        filter_action="native",
                                                    ),
                                                ],
                                            ),
                                        ]
                                    ),
                                ],
                                className="mb-3",
                            ),
                            # VIF All Features Card (conditional)
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "VIF Analysis (All Features)",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Calculate",
                                                        id="stats-vif-all-btn",
                                                        color="link",
                                                        size="sm",
                                                        style={
                                                            "padding": "0",
                                                            "fontSize": "11px",
                                                            "color": "white",
                                                            "textDecoration": "none",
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
                                                dcc.Loading(
                                                    id="stats-vif-loading",
                                                    type="circle",
                                                    color="#10b981",
                                                    children=[
                                                        html.Div(id="stats-vif-all-results"),
                                                    ],
                                                ),
                                            ]
                                        ),
                                        id="stats-vif-collapse",
                                        is_open=False,
                                    ),
                                ],
                                className="mb-3",
                            ),
                        ],
                        width=9,
                        className="right-column",
                    ),
                ]
            ),
            # Stores
            dcc.Store(id="stats-results-store", data=None),
            dcc.Store(id="stats-numeric-columns", data=numeric_cols),
            # Download component
            dcc.Download(id="stats-download-csv"),
        ],
        fluid=True,
        className="eda-stats-page",
    )

    return layout
