"""Filter components for the dashboard."""

from dash import html, dcc
import dash_bootstrap_components as dbc
from typing import List, Optional, Dict, Any
import pandas as pd

from py_visualize.dash.utils.data_processing import get_unique_values, get_model_unique_values


def create_dropdown(
    id: str,
    label: str,
    options: List[Any],
    value: Optional[Any] = None,
    multi: bool = False,
    include_all: bool = True,
    width: str = "150px",
) -> dbc.Col:
    """
    Create a dropdown filter component.

    Parameters
    ----------
    id : str
        Component ID
    label : str
        Label text
    options : list
        List of options
    value : any, optional
        Default value
    multi : bool
        Allow multiple selection
    include_all : bool
        Include 'All' option
    width : str
        Width of dropdown

    Returns
    -------
    dbc.Col
        Dropdown column component
    """
    dropdown_options = []

    if include_all:
        dropdown_options.append({"label": "All", "value": "All", "title": "All"})

    for opt in options:
        opt_str = str(opt)
        dropdown_options.append({"label": opt_str, "value": opt, "title": opt_str})

    default_value = (
        value
        if value is not None
        else ("All" if include_all else (options[0] if options else None))
    )

    return dbc.Col(
        [
            html.Label(
                label,
                className="filter-label",
                style={
                    "whiteSpace": "nowrap",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                    "fontSize": "11px",
                    "marginBottom": "2px",
                },
            ),
            dcc.Dropdown(
                id=id,
                options=dropdown_options,
                value=default_value,
                multi=multi,
                clearable=False,
                className="filter-dropdown",
                style={"width": width, "minWidth": "80px"},
                optionHeight=50,  # Taller options to fit longer text
            ),
        ],
        width="auto",
        className="filter-col",
        style={"padding": "0 5px"},
    )


def create_filter_row(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    prefix: str = "",
    show_split: bool = True,
    show_date_filters: bool = True,
    multi_model: bool = False,
    show_wflow: bool = True,
) -> dbc.Row:
    """
    Create a row of filter dropdowns.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    coefficients : pd.DataFrame
        Model coefficients
    prefix : str
        ID prefix for components
    show_split : bool
        Show split filter
    show_date_filters : bool
        Show month/year filters
    multi_model : bool
        Allow multiple model selection
    show_wflow : bool
        Show workflow-based model unique filter (wflow_id | model)

    Returns
    -------
    dbc.Row
        Row of filter components
    """
    filters = []

    # Workflow ID - added first, to the left of Model Group
    wflow_ids = get_unique_values(outputs, "wflow_id")
    if wflow_ids:
        filters.append(
            create_dropdown(
                id=f"{prefix}wflow-filter",
                label="Workflow",
                options=wflow_ids,
                width="270px",  # 50% wider (was 180px)
            )
        )

    # Model Group Name
    model_groups = get_unique_values(outputs, "model_group_name")
    if model_groups:
        filters.append(
            create_dropdown(
                id=f"{prefix}model-group-filter",
                label="Model Group",
                options=model_groups,
                width="270px",  # 50% wider (was 180px)
            )
        )

    # Group
    groups = get_unique_values(outputs, "group")
    if groups:
        filters.append(
            create_dropdown(
                id=f"{prefix}group-filter",
                label="Group",
                options=groups,
                width="225px",  # 50% wider (was 150px)
            )
        )

    # Model - unique ID (wflow_id | group | model) if wflow_id exists, else just model
    model_unique_values = get_model_unique_values(outputs)
    if model_unique_values:
        filters.append(
            create_dropdown(
                id=f"{prefix}model-filter",
                label="Model",
                options=model_unique_values,
                multi=multi_model,
                width="610px",  # 35% wider to accommodate longer model_unique IDs (was 450px)
            )
        )

    # Model Type - original model column (for filtering by model type across workflows)
    model_types = get_unique_values(outputs, "model")
    if model_types:
        filters.append(
            create_dropdown(
                id=f"{prefix}model-type-filter",
                label="Model Type",
                options=model_types,
                width="200px",
            )
        )

    # Split
    if show_split:
        splits = get_unique_values(outputs, "split")
        if splits:
            filters.append(
                create_dropdown(
                    id=f"{prefix}split-filter",
                    label="Split",
                    options=splits,
                    width="120px",
                )
            )

    # Date filters (multi-select for flexible filtering)
    if show_date_filters and "date" in outputs.columns:
        outputs["date"] = pd.to_datetime(outputs["date"])

        # Year (multi-select) - filter out NaN values
        years = outputs["date"].dt.year.dropna().unique()
        years = sorted([int(y) for y in years])
        filters.append(
            create_dropdown(
                id=f"{prefix}year-filter",
                label="Year",
                options=years,
                multi=True,  # Enable multi-select
                include_all=False,  # No 'All' option for multi-select, empty = all
                value=[],  # Default: empty = all years
                width="120px",
            )
        )

        # Month (multi-select)
        months = list(range(1, 13))
        filters.append(
            create_dropdown(
                id=f"{prefix}month-filter",
                label="Month",
                options=months,
                multi=True,  # Enable multi-select
                include_all=False,  # No 'All' option for multi-select, empty = all
                value=[],  # Default: empty = all months
                width="120px",
            )
        )

    return dbc.Row(
        filters,
        className="filter-row g-2 mb-3",
        justify="start",
    )


def create_metric_sliders(
    stats: pd.DataFrame,
    prefix: str = "",
) -> dbc.Row:
    """
    Create metric range sliders for filtering models.

    Parameters
    ----------
    stats : pd.DataFrame
        Model statistics
    prefix : str
        ID prefix for components

    Returns
    -------
    dbc.Row
        Row of slider components
    """
    sliders = []

    # Define metrics to create sliders for
    slider_metrics = [
        ("train_smape", "Train SMAPE"),
        ("test_smape", "Test SMAPE"),
        ("cv_smape", "CV SMAPE"),
        ("r_squared", "R-squared"),
        ("durbin_watson", "Durbin-Watson"),
    ]

    for metric_key, label in slider_metrics:
        # Find matching metric in stats
        metric_col = None
        for col in stats.columns:
            if metric_key.lower() in col.lower():
                metric_col = col
                break

        if metric_col is None:
            continue

        values = stats[metric_col].dropna()
        if len(values) == 0:
            continue

        min_val = float(values.min())
        max_val = float(values.max())

        if min_val == max_val:
            continue

        slider = dbc.Col(
            [
                html.Label(label, className="slider-label", style={"fontSize": "10px"}),
                dcc.RangeSlider(
                    id=f"{prefix}{metric_key}-slider",
                    min=min_val,
                    max=max_val,
                    value=[min_val, max_val],
                    marks={
                        min_val: {"label": f"{min_val:.2f}", "style": {"fontSize": "8px"}},
                        max_val: {"label": f"{max_val:.2f}", "style": {"fontSize": "8px"}},
                    },
                    tooltip={"placement": "bottom", "always_visible": False},
                    className="metric-slider",
                ),
            ],
            width=2,
            className="slider-col",
        )

        sliders.append(slider)

    if not sliders:
        return html.Div()

    return dbc.Row(sliders, className="slider-row g-2 mb-2")


def create_date_aggregation_selector(
    id: str,
    default: str = "M",
) -> dbc.Col:
    """
    Create date aggregation selector.

    Parameters
    ----------
    id : str
        Component ID
    default : str
        Default aggregation level

    Returns
    -------
    dbc.Col
        Selector component
    """
    options = [
        {"label": "Day", "value": "D"},
        {"label": "Week", "value": "W"},
        {"label": "Month", "value": "M"},
        {"label": "Quarter", "value": "Q"},
        {"label": "Year", "value": "Y"},
    ]

    return dbc.Col(
        [
            html.Label("Aggregation", className="filter-label"),
            dcc.Dropdown(
                id=id,
                options=options,
                value=default,
                clearable=False,
                className="filter-dropdown",
                style={"width": "100px"},
            ),
        ],
        width="auto",
        className="filter-col",
    )


def create_metric_selector(
    id: str,
    default: str = "rmse",
) -> dbc.Col:
    """
    Create metric selector dropdown.

    Parameters
    ----------
    id : str
        Component ID
    default : str
        Default metric

    Returns
    -------
    dbc.Col
        Selector component
    """
    from py_visualize.dash.utils.metrics import AVAILABLE_METRICS

    options = [{"label": info["name"], "value": key} for key, info in AVAILABLE_METRICS.items()]

    return dbc.Col(
        [
            html.Label("Metric", className="filter-label"),
            dcc.Dropdown(
                id=id,
                options=options,
                value=default,
                clearable=False,
                className="filter-dropdown",
                style={"width": "120px"},
            ),
        ],
        width="auto",
        className="filter-col",
    )


def create_variable_selector(
    id: str,
    processed_data: pd.DataFrame,
    label: str = "Variable",
    exclude_columns: Optional[List[str]] = None,
) -> dbc.Col:
    """
    Create variable selector from processed data.

    Parameters
    ----------
    id : str
        Component ID
    processed_data : pd.DataFrame
        Processed training/test data
    label : str
        Label text
    exclude_columns : list, optional
        Columns to exclude from options

    Returns
    -------
    dbc.Col
        Selector component
    """
    if exclude_columns is None:
        exclude_columns = ["date", "split", "model", "model_group_name", "group"]

    # Get numeric columns
    numeric_cols = processed_data.select_dtypes(include=["number"]).columns.tolist()
    variables = [col for col in numeric_cols if col not in exclude_columns]

    options = [{"label": var, "value": var} for var in sorted(variables)]
    default = variables[0] if variables else None

    return dbc.Col(
        [
            html.Label(label, className="filter-label"),
            dcc.Dropdown(
                id=id,
                options=options,
                value=default,
                clearable=False,
                className="filter-dropdown",
                style={"width": "200px"},
            ),
        ],
        width="auto",
        className="filter-col",
    )


def create_view_selector(
    id: str,
    options: List[Dict[str, str]],
    default: str,
) -> dbc.ButtonGroup:
    """
    Create view selector buttons (like Power BI bookmarks).

    Parameters
    ----------
    id : str
        Component ID
    options : list
        List of {'label': ..., 'value': ...} dicts
    default : str
        Default selected value

    Returns
    -------
    dbc.ButtonGroup
        Button group component
    """
    buttons = []
    for opt in options:
        buttons.append(
            dbc.Button(
                opt["label"],
                id={"type": f"{id}-btn", "index": opt["value"]},
                color="success" if opt["value"] == default else "secondary",
                outline=opt["value"] != default,
                size="sm",
                className="view-btn",
            )
        )

    return html.Div(
        [
            dcc.Store(id=f"{id}-store", data=default),
            dbc.ButtonGroup(buttons, className="view-selector"),
        ]
    )
