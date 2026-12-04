"""Visualization modules for divergence analysis and EDA."""

from py_signals.visualization.advanced import (
    plot_divergence_return_scatter,
    plot_horizon_comparison,
    plot_panel_summary,
    plot_rolling_metrics,
    plot_vintage_audit,
)
from py_signals.visualization.assessment import (
    plot_assessment_scorecard,
    plot_calibration_curve,
    plot_convergence_outcomes,
    plot_signal_evolution,
)
from py_signals.visualization.cohorts import (
    plot_cohort_comparison,
    plot_cohort_paths,
    plot_convergence_by_quantile,
    plot_funnel,
)
from py_signals.visualization.config import (
    CONFIDENCE_BAND_ALPHA,
    HORIZON_PALETTE,
    PlotConfig,
    apply_style,
    check_backend,
    create_figure,
    get_band_alpha,
    get_config,
    get_horizon_color,
    get_outcome_color,
    reset_config,
    set_config,
)
from py_signals.visualization.distribution import (
    plot_divergence_boxplot,
    plot_divergence_distribution,
    plot_seasonal_divergence,
)
from py_signals.visualization.heatmaps import (
    plot_coverage_heatmap,
    plot_divergence_heatmap,
    plot_timing_heatmap,
)
from py_signals.visualization.timeseries import (
    plot_divergence_by_target,
    plot_divergence_timeseries,
)
from py_signals.visualization.waterfall import (
    plot_feature_importance,
    plot_waterfall,
)

__all__ = [
    # Config
    "PlotConfig",
    "get_config",
    "set_config",
    "reset_config",
    "apply_style",
    "check_backend",
    "create_figure",
    # Color utilities
    "HORIZON_PALETTE",
    "CONFIDENCE_BAND_ALPHA",
    "get_horizon_color",
    "get_outcome_color",
    "get_band_alpha",
    # Time series plots
    "plot_divergence_timeseries",
    "plot_divergence_by_target",
    # Distribution plots
    "plot_divergence_distribution",
    "plot_divergence_boxplot",
    "plot_seasonal_divergence",
    # Heatmap plots
    "plot_divergence_heatmap",
    "plot_coverage_heatmap",
    "plot_timing_heatmap",
    # Cohort plots
    "plot_cohort_paths",
    "plot_funnel",
    "plot_cohort_comparison",
    "plot_convergence_by_quantile",
    # Explanation plots
    "plot_waterfall",
    "plot_feature_importance",
    # Advanced plots
    "plot_divergence_return_scatter",
    "plot_horizon_comparison",
    "plot_rolling_metrics",
    "plot_panel_summary",
    "plot_vintage_audit",
    # Assessment / Bayesian plots
    "plot_assessment_scorecard",
    "plot_convergence_outcomes",
    "plot_signal_evolution",
    "plot_calibration_curve",
]
