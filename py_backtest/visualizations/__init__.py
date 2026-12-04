"""
Visualization tools for backtesting results.

Provides plotting functions for analyzing backtest performance across vintages,
forecast horizons, and workflows.
"""

from py_backtest.visualizations.backtest_plots import (
    plot_accuracy_over_time,
    plot_horizon_comparison,
    plot_horizon_error_timeline,
    plot_horizon_model_comparison,
    plot_vintage_drift,
    plot_revision_impact,
    plot_residual_diagnostics,
    plot_forecast_vs_actual,
    plot_model_comparison_matrix,
    plot_confidence_intervals,
    plot_vintage_cv_folds,
)

__all__ = [
    "plot_accuracy_over_time",
    "plot_horizon_comparison",
    "plot_horizon_error_timeline",
    "plot_horizon_model_comparison",
    "plot_vintage_drift",
    "plot_revision_impact",
    "plot_residual_diagnostics",
    "plot_forecast_vs_actual",
    "plot_model_comparison_matrix",
    "plot_confidence_intervals",
    "plot_vintage_cv_folds",
]
