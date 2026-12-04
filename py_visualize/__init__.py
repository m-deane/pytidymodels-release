"""
py_visualize: Interactive visualization functions for py-tidymodels

Provides Plotly-based interactive visualizations for model analysis and comparison.
"""

from .forecast import plot_forecast, plot_forecast_multi
from .residuals import plot_residuals, plot_acf, plot_pacf, plot_quantile_scatter
from .comparison import plot_model_comparison
from .tuning import plot_tune_results
from .decomposition import plot_decomposition, plot_forecast_components
from .correlation import plot_correlation, plot_correlation_pairs
from .panel import plot_panel_eda, plot_panel_acf, plot_series_with_events
from .feature_coverage import plot_lag_coverage
from .resampling import plot_cv_splits
from .fact_sheet import chart_fact_sheet
from .calibration import plot_calibration


def create_dashboard(*args, **kwargs):
    """Create the Model Health Check Dashboard (requires the [dashboard] extra).

    Thin lazy wrapper: ``dash`` / ``dash_bootstrap_components`` are only pulled
    in when this function is actually called, so ``import py_visualize`` (and the
    plotting functions above) work on a base install without the optional
    dashboard dependencies. See :func:`py_visualize.dash.app.create_dashboard`.
    """
    try:
        from .dash.app import create_dashboard as _create_dashboard
    except ImportError as exc:
        raise ImportError(
            "create_dashboard requires the [dashboard] extra: "
            "pip install py-tidymodels[dashboard]"
        ) from exc
    return _create_dashboard(*args, **kwargs)


def run_dashboard(*args, **kwargs):
    """Run the Model Health Check Dashboard (requires the [dashboard] extra).

    Thin lazy wrapper: ``dash`` / ``dash_bootstrap_components`` are only pulled
    in when this function is actually called. See
    :func:`py_visualize.dash.app.run_dashboard`.
    """
    try:
        from .dash.app import run_dashboard as _run_dashboard
    except ImportError as exc:
        raise ImportError(
            "run_dashboard requires the [dashboard] extra: " "pip install py-tidymodels[dashboard]"
        ) from exc
    return _run_dashboard(*args, **kwargs)


from .curves import (
    plot_rec,
    plot_rroc,
    plot_halfnormal,
    plot_pr,
    plot_gain,
    plot_lift,
    plot_ecdf_residuals,
)

from .influence import plot_influence
from .parity_plots import (
    plot_prediction,
    plot_residual_lag1,
    plot_residual_boxplot,
    plot_residual_density,
)

__all__ = [
    "chart_fact_sheet",
    "plot_forecast",
    "plot_forecast_multi",
    "plot_residuals",
    "plot_acf",
    "plot_calibration",
    "plot_pacf",
    "plot_quantile_scatter",
    "plot_model_comparison",
    "plot_tune_results",
    "plot_decomposition",
    "plot_forecast_components",
    "plot_correlation",
    "plot_correlation_pairs",
    "plot_panel_eda",
    "plot_panel_acf",
    "plot_series_with_events",
    "plot_lag_coverage",
    "plot_cv_splits",
    "create_dashboard",
    "run_dashboard",
    "plot_rec",
    "plot_rroc",
    "plot_halfnormal",
    "plot_pr",
    "plot_gain",
    "plot_lift",
    "plot_ecdf_residuals",
    "plot_influence",
    "plot_prediction",
    "plot_residual_lag1",
    "plot_residual_boxplot",
    "plot_residual_density",
]

__version__ = "1.1.0"
