"""
py-tidymodels Model Health Check Dashboard

A Plotly Dash application for model comparison and performance evaluation.

The ``dash`` / ``dash_bootstrap_components`` libraries (the optional
``[dashboard]`` extra) are imported lazily: importing this package -- which
``py_visualize.forecast`` does transitively to reach the dash-free
``components.plots`` theme helpers -- must work on a base install without the
extra. ``create_dashboard`` / ``run_dashboard`` are resolved on first attribute
access (PEP 562), so the heavy ``dash`` import only fires when the dashboard is
actually used.
"""

__all__ = ["create_dashboard", "run_dashboard"]


def __getattr__(name):
    if name in __all__:
        from py_visualize.dash.app import create_dashboard, run_dashboard

        return {"create_dashboard": create_dashboard, "run_dashboard": run_dashboard}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
