"""Utility modules for the dashboard."""

from py_visualize.dash.utils.data_processing import (
    aggregate_by_date,
    pivot_outputs_to_wide,
    filter_data,
    get_unique_values,
)
from py_visualize.dash.utils.metrics import (
    calculate_metric,
    calculate_dynamic_metrics,
    AVAILABLE_METRICS,
)
from py_visualize.dash.utils.diagnostics import (
    calculate_durbin_watson,
    calculate_shapiro_wilk,
    calculate_traffic_lights,
    get_traffic_light_color,
)

__all__ = [
    "aggregate_by_date",
    "pivot_outputs_to_wide",
    "filter_data",
    "get_unique_values",
    "calculate_metric",
    "calculate_dynamic_metrics",
    "AVAILABLE_METRICS",
    "calculate_durbin_watson",
    "calculate_shapiro_wilk",
    "calculate_traffic_lights",
    "get_traffic_light_color",
]
