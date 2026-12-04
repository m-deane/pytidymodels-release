"""Model Details page layout (Page 1)."""

from dash import html, dcc
import dash_bootstrap_components as dbc
import pandas as pd
from typing import Optional

from py_visualize.dash.components.filters import (
    create_filter_row,
)
from py_visualize.dash.components.tables import (
    create_train_test_info_table,
    create_metrics_table,
    create_coefficients_table,
    create_dynamic_table,
)
from py_visualize.dash.components.traffic_lights import create_traffic_light_table
from py_visualize.dash.components.plots import create_time_series_plot


def create_model_details_layout(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
) -> dbc.Container:
    """
    Create the Model Details page layout.

    This page is for single model deep-dive with:
    - Train/test date info
    - Metrics by split
    - Traffic light indicators for residual diagnostics
    - Coefficients table
    - Time series plot with actuals, fitted, residuals
    - Dynamic table with date aggregation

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
    # Get first model as default
    default_model = (
        outputs["model"].iloc[0] if "model" in outputs.columns and len(outputs) > 0 else None
    )

    layout = dbc.Container(
        [
            # Grouped Analysis toggle row (above filters)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(
                                [
                                    html.Span(
                                        "GROUPED ANALYSIS",
                                        style={
                                            "fontSize": "11px",
                                            "fontWeight": "bold",
                                            "color": "#94a3b8",  # slate-400
                                            "marginRight": "10px",
                                        },
                                    ),
                                    dbc.Checklist(
                                        id="details-grouped-analysis",
                                        options=[
                                            {"label": " ENABLE", "value": "enabled"},
                                        ],
                                        value=[],  # Default: disabled
                                        inline=True,
                                        style={"fontSize": "11px", "display": "inline-block"},
                                        input_style={"marginRight": "5px"},
                                        switch=True,
                                    ),
                                ],
                                style={
                                    "display": "flex",
                                    "alignItems": "center",
                                    "justifyContent": "flex-end",
                                },
                            ),
                        ],
                        width=12,
                    ),
                ],
                className="mb-2",
            ),
            # Filters row (full width, all filters on one line)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            create_filter_row(
                                outputs,
                                coefficients,
                                prefix="details-",
                                show_split=True,
                                show_date_filters=True,
                                multi_model=False,  # Single model selection only
                            ),
                        ],
                        width=12,
                    ),
                ],
                className="mb-3",
            ),
            # Warning for multiple models
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Alert(
                                "Please select only one model for detailed analysis.",
                                id="details-model-warning",
                                color="warning",
                                is_open=False,
                                dismissable=True,
                            )
                        ]
                    )
                ]
            ),
            # Main content row
            dbc.Row(
                [
                    # Left column - Info tables
                    dbc.Col(
                        [
                            # Model Info section (collapsible)
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Model Info",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Hide",
                                                        id="details-model-info-toggle",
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
                                        dbc.CardBody(html.Div(id="details-model-info")),
                                        id="details-model-info-collapse",
                                        is_open=True,
                                    ),
                                ],
                                className="mb-2",
                            ),
                            # Metrics section (collapsible)
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Metrics",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Hide",
                                                        id="details-metrics-toggle",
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
                                        dbc.CardBody(html.Div(id="details-metrics-table")),
                                        id="details-metrics-collapse",
                                        is_open=True,
                                    ),
                                ],
                                className="mb-2",
                            ),
                            # Coefficients section (collapsible)
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Coefficients",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Hide",
                                                        id="details-coefficients-toggle",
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
                                        dbc.CardBody(html.Div(id="details-coefficients-table")),
                                        id="details-coefficients-collapse",
                                        is_open=True,
                                    ),
                                ],
                                className="mb-2",
                            ),
                            # Residual Statistical Measures section (collapsible)
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Residual Statistical Measures",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    html.Span(
                                                        "AI",
                                                        style={
                                                            "backgroundColor": "rgba(255,255,255,0.2)",
                                                            "padding": "2px 8px",
                                                            "borderRadius": "4px",
                                                            "fontSize": "11px",
                                                            "marginRight": "6px",
                                                            "fontWeight": "500",
                                                        },
                                                    ),
                                                    html.Span(
                                                        "|",
                                                        style={
                                                            "marginRight": "6px",
                                                            "color": "rgba(255,255,255,0.5)",
                                                        },
                                                    ),
                                                    dbc.Button(
                                                        "Hide",
                                                        id="details-traffic-lights-toggle",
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
                                        dbc.CardBody(html.Div(id="details-traffic-lights")),
                                        id="details-traffic-lights-collapse",
                                        is_open=True,
                                    ),
                                ],
                                className="mb-2",
                            ),
                        ],
                        width=3,
                        className="left-column",
                    ),
                    # Right column - Plot and dynamic table
                    dbc.Col(
                        [
                            # Formula display (collapsible) - above plot
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Div(
                                                [
                                                    html.Span(
                                                        "Model Formula",
                                                        style={
                                                            "fontWeight": "bold",
                                                            "fontSize": "15px",
                                                        },
                                                    ),
                                                    html.Span(
                                                        " - ",
                                                        style={
                                                            "marginLeft": "5px",
                                                            "marginRight": "5px",
                                                            "color": "rgba(255,255,255,0.7)",
                                                        },
                                                    ),
                                                    html.Span(
                                                        id="details-model-id-display",
                                                        style={
                                                            "fontFamily": "monospace",
                                                            "fontSize": "11px",
                                                            "color": "#10b981",
                                                            "fontWeight": "bold",
                                                        },
                                                    ),
                                                ]
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Hide",
                                                        id="details-formula-toggle",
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
                                            html.Div(
                                                id="details-formula-display",
                                                className="formula-display",
                                                style={
                                                    "fontFamily": "monospace",
                                                    "fontSize": "10px",
                                                    "whiteSpace": "pre-wrap",
                                                    "wordBreak": "break-word",
                                                    "maxHeight": "200px",
                                                    "overflowY": "auto",
                                                    "padding": "10px",
                                                    "borderRadius": "4px",
                                                },
                                            ),
                                        ),
                                        id="details-formula-collapse",
                                        is_open=True,  # Start open so formula is visible
                                    ),
                                ],
                                className="formula-card mb-3",
                            ),
                            # Aggregation selector for plot
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Label(
                                                "Plot Aggregation:",
                                                className="section-label",
                                                style={"marginRight": "10px"},
                                            ),
                                        ],
                                        width="auto",
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.RadioItems(
                                                id="details-plot-agg",
                                                options=[
                                                    {"label": "Daily", "value": "D"},
                                                    {"label": "Weekly", "value": "W"},
                                                    {"label": "Monthly", "value": "M"},
                                                    {"label": "Quarterly", "value": "Q"},
                                                    {"label": "Yearly", "value": "Y"},
                                                    {"label": "Month Label", "value": "ML"},
                                                    {"label": "Split", "value": "S"},
                                                ],
                                                value="M",
                                                inline=True,
                                                className="aggregation-radio",
                                                labelStyle={
                                                    "fontSize": "10px",
                                                    "marginRight": "15px",
                                                },
                                            ),
                                        ]
                                    ),
                                ],
                                className="mb-2 align-items-center",
                            ),
                            # Actuals, Fitted and Forecast Over Time section (collapsible)
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        [
                                            html.Span(
                                                "Actuals, Fitted and Forecast over Time",
                                                style={"fontWeight": "bold", "fontSize": "15px"},
                                            ),
                                            html.Span(
                                                [
                                                    dbc.Button(
                                                        "Hide",
                                                        id="details-plot-toggle",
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
                                                # Model name display
                                                html.Div(
                                                    [
                                                        html.Span(
                                                            "Model: ",
                                                            style={
                                                                "color": "#64748b",
                                                                "fontSize": "13px",
                                                            },
                                                        ),  # slate-500
                                                        html.Span(
                                                            id="details-plot-model-name",
                                                            style={
                                                                "color": "#10b981",
                                                                "fontSize": "13px",
                                                                "fontFamily": "monospace",
                                                            },
                                                        ),  # emerald-500
                                                    ],
                                                    style={
                                                        "marginBottom": "12px",
                                                        "marginLeft": "8px",
                                                    },
                                                ),
                                                # Main time series plot - Actuals vs Fitted
                                                dcc.Graph(
                                                    id="details-time-series-plot",
                                                    config={
                                                        "displayModeBar": True,
                                                        "responsive": True,
                                                    },
                                                    style={"height": "500px"},
                                                ),
                                                html.Hr(style={"margin": "10px 0"}),
                                                # Separate Residuals plot
                                                html.Label(
                                                    "Residuals",
                                                    style={
                                                        "fontWeight": "bold",
                                                        "fontSize": "12px",
                                                    },
                                                ),
                                                dcc.Graph(
                                                    id="details-residuals-plot",
                                                    config={
                                                        "displayModeBar": True,
                                                        "responsive": True,
                                                    },
                                                    style={"height": "180px"},
                                                ),
                                            ]
                                        ),
                                        id="details-plot-collapse",
                                        is_open=True,
                                    ),
                                ],
                                className="plot-card mb-3",
                            ),
                            # Aggregation selector for table
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Label(
                                                "Table Aggregation:",
                                                className="section-label",
                                                style={"marginRight": "10px"},
                                            ),
                                        ],
                                        width="auto",
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.RadioItems(
                                                id="details-table-agg",
                                                options=[
                                                    {"label": "Daily", "value": "D"},
                                                    {"label": "Weekly", "value": "W"},
                                                    {"label": "Monthly", "value": "M"},
                                                    {"label": "Quarterly", "value": "Q"},
                                                    {"label": "Yearly", "value": "Y"},
                                                    {"label": "Month Label", "value": "ML"},
                                                    {"label": "Split", "value": "S"},
                                                ],
                                                value="M",
                                                inline=True,
                                                className="aggregation-radio",
                                                labelStyle={
                                                    "fontSize": "10px",
                                                    "marginRight": "15px",
                                                },
                                            ),
                                        ]
                                    ),
                                ],
                                className="mb-2 align-items-center",
                            ),
                            # Dynamic table
                            html.Div(id="details-dynamic-table"),
                            html.Br(),
                            # Dynamic Metrics section title
                            html.H6(
                                "Dynamic Metrics by Period",
                                style={
                                    "fontWeight": "bold",
                                    "marginTop": "15px",
                                    "marginBottom": "10px",
                                },
                            ),
                            # Metric selector row for dynamic metrics table
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Label(
                                                "Metric:",
                                                className="section-label",
                                                style={"marginRight": "10px"},
                                            ),
                                        ],
                                        width="auto",
                                    ),
                                    dbc.Col(
                                        [
                                            dcc.Dropdown(
                                                id="details-metrics-selector",
                                                options=[
                                                    {"label": "RMSE", "value": "rmse"},
                                                    {"label": "MAE", "value": "mae"},
                                                    {"label": "MAPE", "value": "mape"},
                                                    {"label": "SMAPE", "value": "smape"},
                                                    {"label": "R-squared", "value": "r_squared"},
                                                    {"label": "MDA", "value": "mda"},
                                                ],
                                                value="rmse",
                                                clearable=False,
                                                style={"width": "120px", "fontSize": "11px"},
                                            ),
                                        ],
                                        width="auto",
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label(
                                                "Format:",
                                                className="section-label",
                                                style={"marginRight": "10px", "marginLeft": "20px"},
                                            ),
                                        ],
                                        width="auto",
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.RadioItems(
                                                id="details-metrics-format",
                                                options=[
                                                    {"label": "Wide", "value": "wide"},
                                                    {"label": "Long", "value": "long"},
                                                ],
                                                value="wide",
                                                inline=True,
                                                className="format-radio",
                                                labelStyle={
                                                    "fontSize": "10px",
                                                    "marginRight": "10px",
                                                },
                                            ),
                                        ],
                                        width="auto",
                                    ),
                                ],
                                className="mb-2 align-items-center",
                            ),
                            # Dynamic metrics table for single model
                            html.Div(id="details-dynamic-metrics-table"),
                        ],
                        width=9,
                        className="right-column",
                    ),
                ]
            ),
            # Hidden elements for callback compatibility
            # These placeholders ensure callbacks work even when filters aren't rendered
            html.Div(
                [
                    dcc.Dropdown(
                        id="details-model-group-filter",
                        options=[],
                        value=None,
                        style={"display": "none"},
                    ),
                ],
                style={"display": "none"},
            ),
            # Store for selected model
            dcc.Store(id="details-selected-model", data=default_model),
        ],
        fluid=True,
        className="model-details-page",
    )

    return layout


def create_model_details_initial_content(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    model: Optional[str] = None,
) -> dict:
    """
    Create initial content for model details components.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    coefficients : pd.DataFrame
        Model coefficients
    stats : pd.DataFrame
        Model stats
    model : str, optional
        Selected model

    Returns
    -------
    dict
        Dictionary with component content
    """
    # Filter by model if specified
    if model is not None:
        filtered_outputs = (
            outputs[outputs["model"] == model] if "model" in outputs.columns else outputs
        )
        filtered_coefs = (
            coefficients[coefficients["model"] == model]
            if "model" in coefficients.columns
            else coefficients
        )
        filtered_stats = stats[stats["model"] == model] if "model" in stats.columns else stats
    else:
        filtered_outputs = outputs
        filtered_coefs = coefficients
        filtered_stats = stats

    return {
        "train_test_info": create_train_test_info_table(filtered_outputs),
        "metrics_table": create_metrics_table(filtered_stats, model),
        "traffic_lights": create_traffic_light_table(filtered_outputs, filtered_coefs, model),
        "coefficients_table": create_coefficients_table(filtered_coefs, model),
        "time_series_plot": create_time_series_plot(filtered_outputs, model),
        "dynamic_table": create_dynamic_table(filtered_outputs, model or "Unknown", "M"),
    }
