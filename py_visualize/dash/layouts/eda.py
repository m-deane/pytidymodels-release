"""Exploratory Data Analysis (EDA) tab layout."""

from dash import html, dcc
import dash_bootstrap_components as dbc
import pandas as pd
from typing import Optional, List

from py_visualize.dash.utils.eda_utils import (
    extract_datetime_features,
)
from py_visualize.dash.layouts.eda_stats import create_eda_stats_layout


def get_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Get numeric column names from dataframe."""
    if df is None or df.empty:
        return []
    return df.select_dtypes(include=["number"]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> List[str]:
    """Get categorical/object column names from dataframe."""
    if df is None or df.empty:
        return []
    return df.select_dtypes(include=["object", "category"]).columns.tolist()


def get_datetime_columns(df: pd.DataFrame) -> List[str]:
    """Get datetime column names from dataframe."""
    if df is None or df.empty:
        return []
    return df.select_dtypes(include=["datetime64"]).columns.tolist()


def create_eda_layout(
    processed_data: Optional[pd.DataFrame] = None,
) -> dbc.Container:
    """
    Create the EDA (Exploratory Data Analysis) page layout.

    This page allows users to explore data with:
    - Dynamic variable selection for X and Y axes
    - Beginner through expert-level plot types
    - Customizable plot options (color, size, facet)
    - DateTime derivative columns for temporal analysis
    - Data summary statistics

    Parameters
    ----------
    processed_data : pd.DataFrame, optional
        Processed data from recipe.bake() for feature exploration

    Returns
    -------
    dbc.Container
        Page layout container
    """
    # Extract datetime features if data available
    datetime_derivatives = []
    enhanced_data = processed_data

    if processed_data is not None and not processed_data.empty:
        datetime_cols = get_datetime_columns(processed_data)
        if datetime_cols:
            enhanced_data, datetime_derivatives = extract_datetime_features(
                processed_data, datetime_cols
            )

    # Get column lists for dropdowns
    numeric_cols = get_numeric_columns(enhanced_data) if enhanced_data is not None else []
    categorical_cols = get_categorical_columns(enhanced_data) if enhanced_data is not None else []
    datetime_cols = get_datetime_columns(enhanced_data) if enhanced_data is not None else []

    # Include datetime derivatives in categorical (they're strings)
    all_categorical = categorical_cols + datetime_derivatives
    all_cols = numeric_cols + categorical_cols + datetime_cols

    # Default selections
    default_x = numeric_cols[0] if numeric_cols else None
    default_y = (
        numeric_cols[1] if len(numeric_cols) > 1 else (numeric_cols[0] if numeric_cols else None)
    )

    # Build color/facet options with datetime derivatives
    color_options = []

    # Regular columns first
    if categorical_cols:
        color_options.append(
            {"label": "── Categorical ──", "value": "_header_cat", "disabled": True}
        )
        for col in categorical_cols:
            color_options.append({"label": f"  {col}", "value": col})

    if numeric_cols:
        color_options.append({"label": "── Numeric ──", "value": "_header_num", "disabled": True})
        for col in numeric_cols:
            color_options.append({"label": f"  {col}", "value": col})

    # Datetime derivatives
    if datetime_derivatives:
        color_options.append({"label": "── Date/Time ──", "value": "_header_dt", "disabled": True})
        for col in datetime_derivatives:
            # Clean up the label
            label = col.replace("_", " ").title()
            color_options.append({"label": f"  {label}", "value": col})

    # Facet options (categorical only)
    facet_options = []
    if all_categorical:
        for col in all_categorical:
            label = col.replace("_", " ").title() if col in datetime_derivatives else col
            facet_options.append({"label": label, "value": col})

    # Plot type options organized by skill level with descriptions
    beginner_plots = [
        {"label": "Histogram", "value": "histogram"},
        {"label": "Bar Chart", "value": "bar"},
        {"label": "Line Chart", "value": "line"},
        {"label": "Scatter Plot", "value": "scatter"},
        {"label": "Box Plot", "value": "box"},
    ]

    intermediate_plots = [
        {"label": "Violin Plot", "value": "violin"},
        {"label": "Density Plot (KDE)", "value": "density"},
        {"label": "Heatmap (Correlation)", "value": "heatmap"},
        {"label": "Pair Plot", "value": "pairplot"},
        {"label": "Strip Plot", "value": "strip"},
    ]

    advanced_plots = [
        {"label": "Regression Plot", "value": "regression"},
        {"label": "Residual Plot", "value": "residual"},
        {"label": "Q-Q Plot", "value": "qq"},
        {"label": "Joint Plot", "value": "joint"},
        {"label": "Contour Plot", "value": "contour"},
        {"label": "Hexbin Plot", "value": "hexbin"},
    ]

    # Data availability message
    if processed_data is None or processed_data.empty:
        data_status = dbc.Alert(
            [
                html.I(className="fas fa-info-circle me-2"),
                "No processed data available. Pass ",
                html.Code("processed_data"),
                " to ",
                html.Code("create_dashboard()"),
                " to enable EDA features.",
            ],
            color="warning",
            className="mb-3",
        )
    else:
        dt_info = f", {len(datetime_derivatives)} date features" if datetime_derivatives else ""
        data_status = dbc.Alert(
            [
                html.I(className="fas fa-check-circle me-2"),
                f"Data loaded: {len(processed_data):,} rows, {len(processed_data.columns)} columns{dt_info}",
            ],
            color="success",
            className="mb-3",
            dismissable=True,
        )

    # Create the plots content (original EDA content)
    plots_content = dbc.Container(
        [
            # Data status alert
            data_status,
            # Main control row
            dbc.Row(
                [
                    # Left panel - Plot controls
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Plot Configuration",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                        ],
                                        className="card-header-green",
                                    ),
                                    dbc.CardBody(
                                        [
                                            # Skill level tabs for plot type selection
                                            html.Label("Plot Type", className="section-label mb-2"),
                                            dbc.Tabs(
                                                [
                                                    dbc.Tab(
                                                        dbc.RadioItems(
                                                            id="eda-plot-type-beginner",
                                                            options=beginner_plots,
                                                            value="histogram",
                                                            className="plot-type-radio",
                                                            labelStyle={
                                                                "display": "block",
                                                                "marginBottom": "8px",
                                                                "fontSize": "12px",
                                                            },
                                                        ),
                                                        label="Beginner",
                                                        tab_id="tab-beginner",
                                                        className="nav-tab-sm",
                                                    ),
                                                    dbc.Tab(
                                                        dbc.RadioItems(
                                                            id="eda-plot-type-intermediate",
                                                            options=intermediate_plots,
                                                            value=None,
                                                            className="plot-type-radio",
                                                            labelStyle={
                                                                "display": "block",
                                                                "marginBottom": "8px",
                                                                "fontSize": "12px",
                                                            },
                                                        ),
                                                        label="Intermediate",
                                                        tab_id="tab-intermediate",
                                                        className="nav-tab-sm",
                                                    ),
                                                    dbc.Tab(
                                                        dbc.RadioItems(
                                                            id="eda-plot-type-advanced",
                                                            options=advanced_plots,
                                                            value=None,
                                                            className="plot-type-radio",
                                                            labelStyle={
                                                                "display": "block",
                                                                "marginBottom": "8px",
                                                                "fontSize": "12px",
                                                            },
                                                        ),
                                                        label="Advanced",
                                                        tab_id="tab-advanced",
                                                        className="nav-tab-sm",
                                                    ),
                                                ],
                                                id="eda-skill-tabs",
                                                active_tab="tab-beginner",
                                                className="nav-tabs-sm mb-3",
                                            ),
                                            # Plot description tooltip
                                            html.Div(
                                                id="eda-plot-description",
                                                className="text-muted mb-3",
                                                style={"fontSize": "11px", "fontStyle": "italic"},
                                            ),
                                            html.Hr(),
                                            # Variable selection
                                            html.Div(
                                                [
                                                    html.Label(
                                                        "X Variable", className="section-label"
                                                    ),
                                                    html.I(
                                                        className="fas fa-info-circle ms-1",
                                                        id="eda-x-tooltip",
                                                        style={
                                                            "fontSize": "10px",
                                                            "color": "#64748b",
                                                            "cursor": "help",
                                                        },
                                                    ),
                                                    dbc.Tooltip(
                                                        "Primary variable for the horizontal axis",
                                                        target="eda-x-tooltip",
                                                        placement="right",
                                                    ),
                                                ],
                                                className="d-flex align-items-center",
                                            ),
                                            dcc.Dropdown(
                                                id="eda-x-variable",
                                                options=[
                                                    {"label": col, "value": col} for col in all_cols
                                                ],
                                                value=default_x,
                                                clearable=True,
                                                placeholder="Select X variable...",
                                                className="mb-2",
                                                style={"fontSize": "12px"},
                                            ),
                                            html.Div(
                                                [
                                                    html.Label(
                                                        "Y Variable", className="section-label"
                                                    ),
                                                    html.I(
                                                        className="fas fa-info-circle ms-1",
                                                        id="eda-y-tooltip",
                                                        style={
                                                            "fontSize": "10px",
                                                            "color": "#64748b",
                                                            "cursor": "help",
                                                        },
                                                    ),
                                                    dbc.Tooltip(
                                                        "Secondary variable for the vertical axis",
                                                        target="eda-y-tooltip",
                                                        placement="right",
                                                    ),
                                                ],
                                                className="d-flex align-items-center",
                                            ),
                                            dcc.Dropdown(
                                                id="eda-y-variable",
                                                options=[
                                                    {"label": col, "value": col} for col in all_cols
                                                ],
                                                value=default_y,
                                                clearable=True,
                                                placeholder="Select Y variable...",
                                                className="mb-2",
                                                style={"fontSize": "12px"},
                                            ),
                                            html.Hr(),
                                            # Color/Group variable with capability indicator
                                            html.Div(
                                                [
                                                    html.Label(
                                                        "Color By", className="section-label"
                                                    ),
                                                    html.Span(
                                                        id="eda-color-badge",
                                                        className="ms-2",
                                                        style={"fontSize": "9px"},
                                                    ),
                                                ],
                                                className="d-flex align-items-center",
                                            ),
                                            dcc.Dropdown(
                                                id="eda-color-variable",
                                                options=color_options,
                                                value=None,
                                                clearable=True,
                                                placeholder="Select color variable...",
                                                className="mb-2",
                                                style={"fontSize": "12px"},
                                            ),
                                            # Facet variable with capability indicator
                                            html.Div(
                                                [
                                                    html.Label(
                                                        "Facet By", className="section-label"
                                                    ),
                                                    html.Span(
                                                        id="eda-facet-badge",
                                                        className="ms-2",
                                                        style={"fontSize": "9px"},
                                                    ),
                                                ],
                                                className="d-flex align-items-center",
                                            ),
                                            dcc.Dropdown(
                                                id="eda-facet-variable",
                                                options=facet_options,
                                                value=None,
                                                clearable=True,
                                                placeholder="Select facet variable...",
                                                className="mb-3",
                                                style={"fontSize": "12px"},
                                            ),
                                            html.Hr(),
                                            # Plot-specific options container (dynamic)
                                            html.Div(
                                                id="eda-plot-options",
                                                children=[
                                                    # Default options for histogram (uses pattern-matching ID)
                                                    html.Label(
                                                        "Number of Bins", className="section-label"
                                                    ),
                                                    dcc.Slider(
                                                        id={
                                                            "type": "eda-dynamic-option",
                                                            "id": "histogram-bins",
                                                        },
                                                        min=5,
                                                        max=100,
                                                        step=5,
                                                        value=30,
                                                        marks={
                                                            5: "5",
                                                            25: "25",
                                                            50: "50",
                                                            75: "75",
                                                            100: "100",
                                                        },
                                                        tooltip={
                                                            "placement": "bottom",
                                                            "always_visible": False,
                                                        },
                                                    ),
                                                ],
                                            ),
                                        ]
                                    ),
                                ],
                                className="mb-3",
                            ),
                            # Quick Actions card
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Quick Actions",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                        ],
                                        className="card-header-green",
                                    ),
                                    dbc.CardBody(
                                        [
                                            dbc.ButtonGroup(
                                                [
                                                    dbc.Button(
                                                        [
                                                            html.I(
                                                                className="fas fa-sync-alt me-1"
                                                            ),
                                                            "Reset",
                                                        ],
                                                        id="eda-reset-btn",
                                                        color="secondary",
                                                        size="sm",
                                                        outline=True,
                                                    ),
                                                    dbc.Button(
                                                        [
                                                            html.I(
                                                                className="fas fa-download me-1"
                                                            ),
                                                            "Export",
                                                        ],
                                                        id="eda-export-btn",
                                                        color="primary",
                                                        size="sm",
                                                        outline=True,
                                                    ),
                                                ],
                                                className="w-100",
                                            ),
                                        ]
                                    ),
                                ],
                                className="mb-3",
                            ),
                        ],
                        width=3,
                        className="left-column",
                    ),
                    # Right panel - Plot display
                    dbc.Col(
                        [
                            # Plot card
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                id="eda-plot-title",
                                                children="Histogram",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                id="eda-stats-badge",
                                                className="ms-2",
                                                style={"fontSize": "11px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        [
                                                            html.I(className="fas fa-expand me-1"),
                                                            "Fullscreen",
                                                        ],
                                                        id="eda-fullscreen-btn",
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
                                            # Sample size indicator
                                            html.Div(
                                                id="eda-sample-indicator",
                                                className="mb-2",
                                                style={"fontSize": "11px"},
                                            ),
                                            # Loading spinner wrapper
                                            dcc.Loading(
                                                id="eda-loading",
                                                type="circle",
                                                color="#10b981",
                                                children=[
                                                    dcc.Graph(
                                                        id="eda-main-plot",
                                                        config={
                                                            "displayModeBar": True,
                                                            "responsive": True,
                                                            "toImageButtonOptions": {
                                                                "format": "png",
                                                                "filename": "eda_plot",
                                                                "scale": 2,
                                                            },
                                                        },
                                                        style={"height": "520px"},
                                                    ),
                                                ],
                                            ),
                                        ]
                                    ),
                                ],
                                className="plot-card mb-3",
                            ),
                            # Data Summary card (collapsible)
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Data Summary",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Hide",
                                                        id="eda-summary-toggle",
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
                                                # Summary statistics for selected variables
                                                html.Div(id="eda-summary-stats"),
                                            ]
                                        ),
                                        id="eda-summary-collapse",
                                        is_open=True,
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
            # Store for selected plot type (unified across tabs)
            dcc.Store(id="eda-selected-plot-type", data="histogram"),
            # Store for processed data columns info (including datetime derivatives)
            dcc.Store(
                id="eda-column-info",
                data={
                    "numeric": numeric_cols,
                    "categorical": categorical_cols,
                    "datetime": datetime_cols,
                    "datetime_derivatives": datetime_derivatives,
                    "all_categorical": all_categorical,
                },
            ),
            # Store for enhanced data with datetime features
            dcc.Store(id="eda-has-datetime-features", data=len(datetime_derivatives) > 0),
        ],
        fluid=True,
        className="eda-plots-content",
    )

    # Create the statistical tests content
    stats_content = create_eda_stats_layout(processed_data)

    # Main layout with sub-tabs
    layout = dbc.Container(
        [
            # EDA Sub-tabs
            dbc.Tabs(
                [
                    dbc.Tab(
                        plots_content,
                        label="Plots",
                        tab_id="eda-tab-plots",
                        className="nav-tab",
                        label_style={"fontSize": "13px"},
                    ),
                    dbc.Tab(
                        stats_content,
                        label="Statistical Tests",
                        tab_id="eda-tab-stats",
                        className="nav-tab",
                        label_style={"fontSize": "13px"},
                    ),
                ],
                id="eda-sub-tabs",
                active_tab="eda-tab-plots",
                className="nav-tabs-dark mb-3",
            ),
        ],
        fluid=True,
        className="eda-page",
    )

    return layout
