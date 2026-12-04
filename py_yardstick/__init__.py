"""
py-yardstick: Performance metrics for model evaluation

Provides tidymodels-style metric functions for evaluating model performance.
All metrics return standardized DataFrames with columns: metric, value.
"""

from .directions import (
    BUILTIN_METRIC_DIRECTIONS,
    DIAGNOSTIC_METRICS,
    TARGET_VALUED_METRICS,
    get_metric_direction,
    register_metric_direction,
    resolve_metric_direction,
)
from .influence import influence_diagnostics
from .metrics import (
    # Time Series Metrics
    rmse,
    mse,
    mae,
    mape,
    smape,
    mase,
    r_squared,
    rsq_trad,
    # Residual Diagnostic Tests
    durbin_watson,
    ljung_box,
    runs_test,
    shapiro_wilk,
    adf_test,
    # Classification Metrics
    accuracy,
    precision,
    recall,
    f_meas,
    roc_auc,
    specificity,
    bal_accuracy,
    mcc,
    log_loss,
    brier_score,
    expected_calibration_error,
    # Additional Regression Metrics
    mda,
    adjusted_r_squared,
    rse,
    rmsse,
    gini,
    wape,
    # Probabilistic Forecast Metrics
    crps,
    pinball_loss,
    quantile_score,
    # Interval Calibration
    interval_coverage,
    interval_width,
    winkler_score,
    weighted_interval_score,
    # Information Criteria
    aic,
    bic,
    hqic,
    # Rank information coefficient (Spearman)
    rank_ic,
    # Metric Set Composer
    metric_set,
)

# Importing the strategy-metric adapter registers Sharpe, Sortino, Calmar,
# deflated Sharpe / DSR, and PBO directions. The functions themselves return
# floats with the Strategy Lab signatures.
from .strategy_metrics import (  # noqa: E402
    calmar,
    compute_pbo,
    deflated_sharpe_from_returns,
    deflated_sharpe_ratio,
    sharpe,
    sortino,
)

from .forecast_eval import (
    dm_test,
    crps_from_quantiles,
    quantile_score_grid,
    newsvendor_cost,
    bias,
    tracking_signal,
    pit_values,
    pit_histogram,
    reliability_data,
)

from .subpopulation import (
    group_evaluate,
    slice_by_time,
    slice_by_numeric,
    AssertionSet,
)

from .curves import (
    rec_curve,
    rec_aoc,
    rroc_curve,
    rroc_aoc,
    halfnormal,
    roc_curve,
    pr_curve,
    auprc,
    pr_auc,
    gain_curve,
    lift_curve,
    trend_score,
    ecdf_residuals,
)

from .residual_stats import (
    residual_trend_score,
    residual_lag1,
    cross_model_residual_correlation,
    cross_model_residual_pca,
)

__all__ = [
    "register_metric_direction",
    "get_metric_direction",
    "resolve_metric_direction",
    "BUILTIN_METRIC_DIRECTIONS",
    "TARGET_VALUED_METRICS",
    "DIAGNOSTIC_METRICS",
    "dm_test",
    "crps_from_quantiles",
    "quantile_score_grid",
    "newsvendor_cost",
    "bias",
    "tracking_signal",
    "pit_values",
    "pit_histogram",
    "reliability_data",
    # Time Series Metrics
    "rmse",
    "mse",
    "mae",
    "mape",
    "smape",
    "mase",
    "r_squared",
    "rsq_trad",
    # Residual Diagnostic Tests
    "durbin_watson",
    "ljung_box",
    "runs_test",
    # Influence diagnostics (leverage, Cook's distance, studentized residuals)
    "influence_diagnostics",
    "shapiro_wilk",
    "adf_test",
    # Classification Metrics
    "accuracy",
    "precision",
    "recall",
    "f_meas",
    "roc_auc",
    "specificity",
    "bal_accuracy",
    "mcc",
    "log_loss",
    "brier_score",
    "expected_calibration_error",
    # Additional Regression Metrics
    "mda",
    "adjusted_r_squared",
    "rse",
    "rmsse",
    "gini",
    "wape",
    # Interval Calibration
    "interval_coverage",
    "interval_width",
    "winkler_score",
    "weighted_interval_score",
    # Probabilistic Forecast Metrics
    "crps",
    "pinball_loss",
    "quantile_score",
    # Information Criteria
    "aic",
    "bic",
    "hqic",
    # Rank information coefficient (Spearman)
    "rank_ic",
    # Strategy-return metrics (QS-Omega formulas; float return values)
    "sharpe",
    "sortino",
    "calmar",
    "deflated_sharpe_ratio",
    "deflated_sharpe_from_returns",
    "compute_pbo",
    # Metric Set Composer
    "metric_set",
    # Subpopulation Analysis
    "group_evaluate",
    "slice_by_time",
    "slice_by_numeric",
    "AssertionSet",
    "rec_curve",
    "rec_aoc",
    "rroc_curve",
    "rroc_aoc",
    "halfnormal",
    "roc_curve",
    "pr_curve",
    "auprc",
    "pr_auc",
    "gain_curve",
    "lift_curve",
    "trend_score",
    "ecdf_residuals",
    "residual_trend_score",
    "residual_lag1",
    "cross_model_residual_correlation",
    "cross_model_residual_pca",
]

__version__ = "1.1.0"
