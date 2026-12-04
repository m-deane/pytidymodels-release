"""Traffic light indicator components for the dashboard."""

from dash import html
import dash_bootstrap_components as dbc
import pandas as pd
from typing import Dict, Any, Optional

from py_visualize.dash.utils.diagnostics import (
    calculate_traffic_lights,
    calculate_traffic_lights_for_models,
)

# Traffic light colors (emerald dark theme)
TRAFFIC_COLORS = {
    "green": "#10b981",  # emerald-500
    "yellow": "#f59e0b",  # amber-500
    "red": "#ef4444",  # red-500
    "gray": "#64748b",  # slate-500
}


def _format_metric_value(value, precision: int = 3) -> str:
    """Format a metric value for display."""
    if value is None:
        return "N/A"
    if isinstance(value, str):
        if value == "-" or value.lower() == "nan":
            return "N/A"
        return value
    if isinstance(value, float):
        if pd.isna(value):
            return "N/A"
        # Handle large values
        if abs(value) >= 1000:
            return f"{value:.0f}"
        elif abs(value) >= 100:
            return f"{value:.1f}"
        else:
            return f"{value:.{precision}f}"
    return str(value)


# Traffic light symbols (updated for new design)
TRAFFIC_SYMBOLS = {
    "green": "✓",  # Check mark
    "yellow": "⚠",  # Warning triangle
    "red": "×",  # X mark
    "gray": "○",  # Empty circle
}


def create_traffic_light_indicator(
    color: str,
    show_symbol: bool = True,
) -> html.Span:
    """
    Create a single traffic light indicator.

    Parameters
    ----------
    color : str
        Color: 'green', 'yellow', 'red', 'gray'
    show_symbol : bool
        Show symbol inside indicator

    Returns
    -------
    html.Span
        Traffic light span element
    """
    bg_color = TRAFFIC_COLORS.get(color, TRAFFIC_COLORS["gray"])
    symbol = TRAFFIC_SYMBOLS.get(color, "") if show_symbol else ""

    return html.Span(
        symbol,
        style={
            "display": "inline-block",
            "width": "20px",
            "height": "20px",
            "borderRadius": "50%",
            "backgroundColor": bg_color,
            "textAlign": "center",
            "lineHeight": "20px",
            "fontSize": "12px",
            "fontWeight": "bold",
            "color": "white" if color != "yellow" else "black",
        },
    )


def create_traffic_light_row(
    label: str,
    value: Any,
    color: str,
) -> html.Tr:
    """
    Create a table row with traffic light indicator.

    Parameters
    ----------
    label : str
        Metric label
    value : any
        Metric value to display
    color : str
        Traffic light color

    Returns
    -------
    html.Tr
        Table row element
    """
    # Format value - handle None, NaN, and numeric values
    if value is None:
        display_value = "-"
    elif isinstance(value, float) and (pd.isna(value) or str(value).lower() == "nan"):
        display_value = "-"
    elif isinstance(value, (int, float)):
        display_value = f"{value:.4f}" if isinstance(value, float) else str(value)
    else:
        str_value = str(value)
        display_value = "-" if str_value.lower() == "nan" else str_value

    # Determine value color based on status
    value_color = "#e2e8f0"  # Default slate-200
    if color == "red":
        value_color = "#fca5a5"  # red-300
    elif color == "yellow":
        value_color = "#fcd34d"  # amber-300

    return html.Tr(
        [
            html.Td(
                label,
                style={
                    "padding": "14px 16px",
                    "fontSize": "14px",
                    "color": "#e2e8f0",  # slate-200
                    "borderBottom": "1px solid #334155",  # slate-700
                },
            ),
            html.Td(
                create_traffic_light_indicator(color),
                style={
                    "padding": "14px 16px",
                    "textAlign": "center",
                    "borderBottom": "1px solid #334155",
                },
            ),
            html.Td(
                display_value,
                style={
                    "padding": "14px 16px",
                    "textAlign": "right",
                    "fontSize": "14px",
                    "color": value_color,
                    "borderBottom": "1px solid #334155",
                },
            ),
        ],
        style={"backgroundColor": "#1e293b"},
    )  # slate-800


def create_traffic_light_table(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    model: Optional[str] = None,
) -> html.Div:
    """
    Create traffic light table for residual statistical measures.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    coefficients : pd.DataFrame
        Model coefficients
    model : str, optional
        Filter by model

    Returns
    -------
    html.Div
        Div with traffic light table (no Card wrapper - layout handles Card)
    """
    # Calculate traffic lights
    lights = calculate_traffic_lights(outputs, coefficients, model)

    rows = []
    for key, data in lights.items():
        rows.append(
            create_traffic_light_row(
                label=data.get("label", key),
                value=data.get("value"),
                color=data.get("color", "gray"),
            )
        )

    return html.Table(
        [
            html.Thead(
                [
                    html.Tr(
                        [
                            html.Th(
                                "Measure",
                                style={
                                    "width": "50%",
                                    "padding": "12px 16px",
                                    "fontSize": "12px",
                                    "fontWeight": "500",
                                    "color": "#94a3b8",  # slate-400
                                    "textAlign": "left",
                                    "borderBottom": "1px solid #334155",  # slate-700
                                },
                            ),
                            html.Th(
                                "Status",
                                style={
                                    "width": "25%",
                                    "padding": "12px 16px",
                                    "fontSize": "12px",
                                    "fontWeight": "500",
                                    "color": "#94a3b8",  # slate-400
                                    "textAlign": "center",
                                    "borderBottom": "1px solid #334155",
                                },
                            ),
                            html.Th(
                                "Value",
                                style={
                                    "width": "25%",
                                    "padding": "12px 16px",
                                    "fontSize": "12px",
                                    "fontWeight": "500",
                                    "color": "#94a3b8",  # slate-400
                                    "textAlign": "right",
                                    "borderBottom": "1px solid #334155",
                                },
                            ),
                        ],
                        style={"backgroundColor": "#1e293b"},
                    )  # slate-800
                ]
            ),
            html.Tbody(rows, style={"backgroundColor": "#1e293b"}),  # slate-800
        ],
        className="traffic-light-table",
        style={
            "width": "100%",
            "borderCollapse": "collapse",
            "backgroundColor": "#1e293b",  # slate-800
            "borderRadius": "0 0 8px 8px",
        },
    )


def create_multi_model_traffic_light_table(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
) -> dbc.Card:
    """
    Create traffic light table for multiple models.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    coefficients : pd.DataFrame
        Model coefficients

    Returns
    -------
    dbc.Card
        Card with multi-model traffic light table
    """
    # Calculate traffic lights for all models
    lights_df = calculate_traffic_lights_for_models(outputs, coefficients)

    if lights_df.empty:
        return dbc.Card(
            [
                dbc.CardHeader("Residual Statistical Measures", className="card-header-green"),
                dbc.CardBody("No data available"),
            ]
        )

    # Create table header with tooltips
    header_row = html.Tr(
        [
            html.Th("Model"),
            html.Th(
                "Autocorr",
                style={"textAlign": "center"},
                title="Durbin-Watson test for autocorrelation in residuals",
            ),
            html.Th(
                "Multicoll",
                style={"textAlign": "center"},
                title="Variance Inflation Factor (VIF) for multicollinearity",
            ),
            html.Th(
                "Normality",
                style={"textAlign": "center"},
                title="Shapiro-Wilk test for normality of residuals",
            ),
            html.Th(
                "P Values",
                style={"textAlign": "center"},
                title="Statistical significance of coefficients (p < 0.05)",
            ),
            html.Th(
                [
                    "Max P",
                    html.Span(
                        " ⓘ",
                        style={"cursor": "help", "color": "#6c757d"},
                        title="Maximum p-value among all coefficients. Values > 0.05 indicate statistically insignificant variables.",
                    ),
                ],
                style={"textAlign": "right"},
            ),
            html.Th(
                "DW", style={"textAlign": "right"}, title="Durbin-Watson statistic (ideal: ~2.0)"
            ),
        ]
    )

    # Create data rows
    data_rows = []
    for _, row in lights_df.iterrows():
        data_rows.append(
            html.Tr(
                [
                    html.Td(
                        row["model"][:30] + "..." if len(str(row["model"])) > 30 else row["model"]
                    ),
                    html.Td(
                        create_traffic_light_indicator(row.get("autocorrelation_color", "gray")),
                        style={"textAlign": "center"},
                    ),
                    html.Td(
                        create_traffic_light_indicator(row.get("multicollinearity_color", "gray")),
                        style={"textAlign": "center"},
                    ),
                    html.Td(
                        create_traffic_light_indicator(row.get("normality_color", "gray")),
                        style={"textAlign": "center"},
                    ),
                    html.Td(
                        create_traffic_light_indicator(row.get("p_values_color", "gray")),
                        style={"textAlign": "center"},
                    ),
                    html.Td(
                        _format_metric_value(row.get("max_p_value_value"), precision=3),
                        style={"textAlign": "right", "fontSize": "10px"},
                    ),
                    html.Td(
                        _format_metric_value(row.get("autocorrelation_value"), precision=2),
                        style={"textAlign": "right", "fontSize": "10px"},
                        title="Durbin-Watson statistic for this model",
                    ),
                ]
            )
        )

    # Add total row
    total_row = html.Tr(
        [
            html.Td("Total", style={"fontWeight": "bold"}),
            html.Td(
                (
                    create_traffic_light_indicator(
                        "green"
                        if (lights_df["autocorrelation_color"] == "green").all()
                        else (
                            "red"
                            if (lights_df["autocorrelation_color"] == "red").any()
                            else "yellow"
                        )
                    )
                    if "autocorrelation_color" in lights_df.columns
                    else "-"
                ),
                style={"textAlign": "center"},
            ),
            html.Td(
                (
                    create_traffic_light_indicator(
                        "green"
                        if (lights_df["multicollinearity_color"] == "green").all()
                        else (
                            "red"
                            if (lights_df["multicollinearity_color"] == "red").any()
                            else "yellow"
                        )
                    )
                    if "multicollinearity_color" in lights_df.columns
                    else "-"
                ),
                style={"textAlign": "center"},
            ),
            html.Td(
                (
                    create_traffic_light_indicator(
                        "green"
                        if (lights_df["normality_color"] == "green").all()
                        else "red" if (lights_df["normality_color"] == "red").any() else "yellow"
                    )
                    if "normality_color" in lights_df.columns
                    else "-"
                ),
                style={"textAlign": "center"},
            ),
            html.Td(
                (
                    create_traffic_light_indicator(
                        "green"
                        if (lights_df["p_values_color"] == "green").all()
                        else "red" if (lights_df["p_values_color"] == "red").any() else "yellow"
                    )
                    if "p_values_color" in lights_df.columns
                    else "-"
                ),
                style={"textAlign": "center"},
            ),
            html.Td(
                (
                    _format_metric_value(lights_df["max_p_value_value"].max(), precision=3)
                    if "max_p_value_value" in lights_df.columns
                    else "N/A"
                ),
                style={"textAlign": "right", "fontSize": "10px"},
            ),
            html.Td(
                (
                    _format_metric_value(lights_df["autocorrelation_value"].mean(), precision=2)
                    if "autocorrelation_value" in lights_df.columns
                    else "N/A"
                ),
                style={"textAlign": "right", "fontSize": "10px"},
            ),
        ],
        style={"backgroundColor": "#334155"},
    )  # slate-700 for emerald dark theme

    data_rows.append(total_row)

    return dbc.Card(
        [
            dbc.CardHeader("Residual Statistical Measures", className="card-header-green"),
            dbc.CardBody(
                [
                    html.Div(
                        [
                            html.Table(
                                [html.Thead(header_row), html.Tbody(data_rows)],
                                className="traffic-light-table multi-model",
                                style={"width": "100%", "fontSize": "11px"},
                            )
                        ],
                        style={"maxHeight": "300px", "overflowY": "auto"},
                    )
                ]
            ),
        ],
        className="traffic-light-card",
    )


def create_compact_traffic_lights(
    lights: Dict[str, Dict[str, Any]],
) -> html.Div:
    """
    Create compact inline traffic light indicators.

    Parameters
    ----------
    lights : dict
        Dictionary with traffic light data

    Returns
    -------
    html.Div
        Div with inline indicators
    """
    indicators = []
    for key, data in lights.items():
        indicators.append(
            html.Span(
                [
                    html.Span(
                        data.get("label", key)[:10], style={"fontSize": "9px", "marginRight": "3px"}
                    ),
                    create_traffic_light_indicator(data.get("color", "gray"), show_symbol=False),
                ],
                style={"marginRight": "10px"},
            )
        )

    return html.Div(indicators, style={"display": "flex", "alignItems": "center"})
