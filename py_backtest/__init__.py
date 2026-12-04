"""
Backtesting with data vintages for time series forecasting.

Provides vintage cross-validation and backtest analysis tools for evaluating
forecast accuracy using point-in-time data that simulates production conditions.

Main Components:
    - VintageCV: Create vintage-aware cross-validation splits
    - VintageSplit/VintageRSplit: Vintage-aware train/test splits
    - BacktestResults: Analyze backtest performance across vintages
    - Utility functions: select_vintage, create_vintage_data, validate_vintage_data

Example:
    >>> from py_backtest import VintageCV, create_vintage_data
    >>> from py_workflowsets import WorkflowSet
    >>> from py_yardstick import metric_set, rmse, mae
    >>>
    >>> # Create synthetic vintage data
    >>> vintage_df = create_vintage_data(
    ...     final_data=df,
    ...     date_column="date",
    ...     n_revisions=3,
    ...     revision_std=0.05
    ... )
    >>>
    >>> # Create vintage CV
    >>> vintage_cv = VintageCV(
    ...     data=vintage_df,
    ...     as_of_col="as_of_date",
    ...     date_column="date",
    ...     initial="2 years",
    ...     assess="3 months"
    ... )
    >>>
    >>> # Backtest workflows
    >>> results = wf_set.fit_backtests(
    ...     vintage_cv,
    ...     metrics=metric_set(rmse, mae)
    ... )
    >>>
    >>> # Analyze results
    >>> top_models = results.rank_results("rmse", n=5)
    >>> drift = results.analyze_vintage_drift("rmse")
"""

from py_backtest.vintage_utils import (
    select_vintage,
    create_vintage_data,
    validate_vintage_data,
    get_latest_vintage_data,
    final_revision_metrics,
)

from py_backtest.vintage_split import (
    VintageSplit,
    VintageRSplit,
    audit_point_in_time,
)

from py_backtest.vintage_cv import (
    VintageCV,
    vintage_cv,
)

from py_backtest.backtest_results import (
    BacktestResults,
)

from py_backtest.backtest_results_grouped import (
    BacktestResultsGrouped,
)

from py_backtest.visualizations import (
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

__version__ = "1.1.0"

__all__ = [
    # Utility functions
    "select_vintage",
    "create_vintage_data",
    "validate_vintage_data",
    "get_latest_vintage_data",
    "final_revision_metrics",
    # Split classes
    "VintageSplit",
    "VintageRSplit",
    "audit_point_in_time",
    # CV classes
    "VintageCV",
    "vintage_cv",
    # Results
    "BacktestResults",
    "BacktestResultsGrouped",
    # Visualizations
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
