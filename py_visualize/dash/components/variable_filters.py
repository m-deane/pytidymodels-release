"""
Variable filter panel component for model comparison.

Provides UI components for filtering models by formula variables.
"""

from dash import html, dcc
import dash_bootstrap_components as dbc
from typing import Dict, List


def create_variable_filter_panel(
    variables_by_model: Dict[str, List[str]],
    variable_counts: Dict[str, int],
    prefix: str = "compare-",
) -> html.Div:
    """
    Create the variable filter panel with all sub-components.

    Provides interface for filtering models by:
    - Include variables (ANY or ALL logic)
    - Exclude variables
    - Quick filters by variable count (1-3, 4-6, 7+ vars)

    Parameters
    ----------
    variables_by_model : Dict[str, List[str]]
        Mapping of model_id to list of variables
    variable_counts : Dict[str, int]
        Count of models per variable (for badges)
    prefix : str, default "compare-"
        ID prefix for component IDs

    Returns
    -------
    html.Div
        Complete variable filter panel

    Examples
    --------
    >>> panel = create_variable_filter_panel(
    ...     variables_by_model={'m1': ['x1', 'x2'], 'm2': ['x1', 'x3']},
    ...     variable_counts={'x1': 2, 'x2': 1, 'x3': 1},
    ...     prefix="compare-"
    ... )
    """
    # Build variable options with counts for dropdowns
    all_variables = sorted(variable_counts.keys())
    variable_options = [
        {"label": f"{var} ({variable_counts[var]})", "value": var}  # e.g., "brent (150)"
        for var in all_variables
    ]

    total_vars = len(all_variables)

    return html.Div(
        [
            # Row 1: Include Variables dropdown
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "Include Variables:",
                                className="section-label",
                                style={"marginBottom": "4px"},
                            ),
                            dcc.Dropdown(
                                id=f"{prefix}variable-include",
                                options=variable_options,
                                multi=True,
                                value=[],
                                placeholder=f"Select from {total_vars} variables...",
                                style={"fontSize": "11px"},
                                className="variable-filter-dropdown",
                            ),
                        ],
                        width=10,
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                "Clear",
                                id=f"{prefix}variable-include-clear",
                                color="secondary",
                                outline=True,
                                size="sm",
                                style={"fontSize": "10px", "marginTop": "20px"},
                            ),
                        ],
                        width=2,
                    ),
                ],
                className="mb-2",
            ),
            # Row 2: Include Logic Toggle (ANY vs ALL)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "Include Logic:",
                                className="section-label",
                                style={"marginBottom": "4px", "marginRight": "10px"},
                            ),
                            dbc.RadioItems(
                                id=f"{prefix}variable-include-logic",
                                options=[
                                    {"label": " ANY (at least one variable)", "value": "ANY"},
                                    {"label": " ALL (all selected variables)", "value": "ALL"},
                                ],
                                value="ANY",
                                inline=True,
                                style={"fontSize": "10px"},
                                input_style={"marginRight": "5px"},
                                className="variable-logic-radio",
                            ),
                        ],
                        width=12,
                    ),
                ],
                className="mb-2",
            ),
            # Row 3: Exclude Variables dropdown
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "Exclude Variables:",
                                className="section-label",
                                style={"marginBottom": "4px"},
                            ),
                            dcc.Dropdown(
                                id=f"{prefix}variable-exclude",
                                options=variable_options,
                                multi=True,
                                value=[],
                                placeholder="Select variables to exclude...",
                                style={"fontSize": "11px"},
                                className="variable-filter-dropdown",
                            ),
                        ],
                        width=10,
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                "Clear",
                                id=f"{prefix}variable-exclude-clear",
                                color="secondary",
                                outline=True,
                                size="sm",
                                style={"fontSize": "10px", "marginTop": "20px"},
                            ),
                        ],
                        width=2,
                    ),
                ],
                className="mb-2",
            ),
            # Row 4: Contains Filters (compact text inputs for partial matching)
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "Include Contains:",
                                className="section-label",
                                style={"marginBottom": "4px", "fontSize": "10px"},
                            ),
                            dcc.Input(
                                id=f"{prefix}variable-include-contains",
                                type="text",
                                value="",
                                placeholder="e.g., brent, dubai",
                                debounce=True,
                                style={
                                    "fontSize": "10px",
                                    "width": "100%",
                                    "padding": "4px 8px",
                                    "backgroundColor": "#1e293b",
                                    "color": "#e2e8f0",
                                    "border": "1px solid #475569",
                                    "borderRadius": "4px",
                                },
                            ),
                            html.Div(
                                "Comma-separated patterns",
                                style={"fontSize": "9px", "color": "#64748b", "marginTop": "2px"},
                            ),
                        ],
                        width=6,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Exclude Contains:",
                                className="section-label",
                                style={"marginBottom": "4px", "fontSize": "10px"},
                            ),
                            dcc.Input(
                                id=f"{prefix}variable-exclude-contains",
                                type="text",
                                value="",
                                placeholder="e.g., lag_, diff_",
                                debounce=True,
                                style={
                                    "fontSize": "10px",
                                    "width": "100%",
                                    "padding": "4px 8px",
                                    "backgroundColor": "#1e293b",
                                    "color": "#e2e8f0",
                                    "border": "1px solid #475569",
                                    "borderRadius": "4px",
                                },
                            ),
                            html.Div(
                                "Comma-separated patterns",
                                style={"fontSize": "9px", "color": "#64748b", "marginTop": "2px"},
                            ),
                        ],
                        width=6,
                    ),
                ],
                className="mb-2",
            ),
            # Row 5: Results Counter
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(
                                [
                                    html.Span(
                                        "Matching: ",
                                        style={
                                            "fontSize": "10px",
                                            "color": "#94a3b8",  # slate-400
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.05em",
                                        },
                                    ),
                                    html.Span(
                                        id=f"{prefix}variable-filter-count",
                                        children="–",
                                        style={
                                            "fontSize": "14px",
                                            "fontWeight": "600",
                                            "color": "#10b981",  # emerald-500
                                            "fontFamily": "ui-monospace, monospace",
                                        },
                                    ),
                                    html.Span(
                                        " models",
                                        style={
                                            "fontSize": "10px",
                                            "color": "#94a3b8",  # slate-400
                                        },
                                    ),
                                ],
                                style={"textAlign": "right"},
                            ),
                        ],
                        width=12,
                    ),
                ]
            ),
        ],
        style={
            "padding": "10px",
            "borderRadius": "6px",
            "backgroundColor": "rgba(30, 41, 59, 0.4)",  # slate-800/40
            "border": "1px solid rgba(51, 65, 85, 0.5)",  # slate-700/50
        },
    )


def create_variable_filter_loading_placeholder(prefix: str = "compare-") -> html.Div:
    """
    Create placeholder shown while variable index is loading.

    Parameters
    ----------
    prefix : str, default "compare-"
        ID prefix for component IDs

    Returns
    -------
    html.Div
        Loading placeholder
    """
    return html.Div(
        [
            html.Div(
                [
                    html.I(className="fas fa-spinner fa-spin", style={"marginRight": "8px"}),
                    html.Span("Loading variables from formulas..."),
                ],
                style={
                    "fontSize": "11px",
                    "color": "#94a3b8",  # slate-400
                    "textAlign": "center",
                    "padding": "20px",
                },
            )
        ]
    )


def create_variable_filter_empty_state(prefix: str = "compare-") -> html.Div:
    """
    Create empty state shown when no variables available.

    Parameters
    ----------
    prefix : str, default "compare-"
        ID prefix for component IDs

    Returns
    -------
    html.Div
        Empty state message
    """
    return html.Div(
        [
            html.Div(
                [
                    html.I(
                        className="fas fa-info-circle",
                        style={"marginRight": "8px", "color": "#94a3b8"},
                    ),
                    html.Span("No predictor variables found in selected models."),
                ],
                style={
                    "fontSize": "11px",
                    "color": "#94a3b8",  # slate-400
                    "textAlign": "center",
                    "padding": "20px",
                },
            )
        ]
    )
