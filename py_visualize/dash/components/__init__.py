"""Reusable component modules for the dashboard.

Imports are lazy (PEP 562): the ``filters``, ``tables`` and ``traffic_lights``
submodules pull in ``dash`` / ``dash_bootstrap_components`` (the optional
``[dashboard]`` extra), but the ``plots`` submodule (theme helpers used by
``py_visualize.forecast`` et al.) is dash-free. Resolving each public name on
first access keeps ``import py_visualize`` working on a base install while
deferring the heavy ``dash`` import until a dashboard component is requested.
"""

# Map each public name to the submodule that defines it. Only the listed
# submodule is imported when a name is accessed -- so reaching for a theme
# helper (in `plots`, dash-free) never triggers the dash-dependent submodules.
_NAME_TO_MODULE = {
    # filters (dash)
    "create_filter_row": "filters",
    "create_metric_sliders": "filters",
    # tables (dash)
    "create_metrics_table": "tables",
    "create_coefficients_table": "tables",
    "create_dynamic_table": "tables",
    "create_static_metrics_table": "tables",
    "create_dynamic_metrics_table": "tables",
    # plots (dash-free)
    "create_time_series_plot": "plots",
    "create_multi_model_plot": "plots",
    "create_residual_diagnostic_plots": "plots",
    "create_cv_plot": "plots",
    "create_scatterplot": "plots",
    "create_partial_residual_plot": "plots",
    "apply_theme": "plots",
    "apply_emerald_dark_theme": "plots",
    "apply_emerald_light_theme": "plots",
    "get_theme_colors": "plots",
    "get_model_colors": "plots",
    "get_plotly_template": "plots",
    "THEME_EMERALD_DARK": "plots",
    "THEME_EMERALD_LIGHT": "plots",
    "COLORS": "plots",
    "MODEL_COLORS": "plots",
    "MODEL_COLORS_LIGHT": "plots",
    # traffic_lights (dash)
    "create_traffic_light_table": "traffic_lights",
}

__all__ = list(_NAME_TO_MODULE)


def __getattr__(name):
    module_name = _NAME_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f"{__name__}.{module_name}")
    return getattr(module, name)
