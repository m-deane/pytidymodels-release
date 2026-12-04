"""Analysis modules for convergence, timing, and validation."""

from py_signals.analysis.bayesian import (
    BetaPosterior,
    CalibrationReport,
    ConvergenceTrial,
    HierarchicalPosterior,
    calibration_report,
    collect_convergence_trials,
    hierarchical_convergence_probability,
    posterior_convergence_probability,
)
from py_signals.analysis.carry import carry_adjusted_divergence
from py_signals.analysis.convergence import (
    ConvergenceAnalysis,
    HorizonMetrics,
    analyze_convergence,
    convergence_by_quantile,
    detect_convergence_failures,
    detect_regime_breaks,
)
from py_signals.analysis.inference import (
    auto_maxlags,
    block_bootstrap_ci,
    block_bootstrap_pvalue,
    effective_sample_size,
    hac_slope_test,
    stationary_block_bootstrap,
)
from py_signals.analysis.mean_reversion import (
    HalfLifeEstimate,
    estimate_half_life,
    half_life_by_target,
)
from py_signals.analysis.timing import (
    ConvergenceEstimate,
    HorizonTiming,
    TimingAnalysis,
    TimingObjective,
    expected_convergence,
    optimal_timing,
)
from py_signals.analysis.validation import (
    ConclusionEnum,
    OverallVerdict,
    TestConclusion,
    ValidationConfidence,
    ValidationResult,
    ValidationTestResult,
    predictive_power_by_horizon,
    rolling_predictive_power,
    signal_divergence_autocorrelation,
    signal_rank_autocorrelation,
    test_cointegration,
    test_hac_slope,
    test_predictive_power,
    test_stability,
    validate_signal,
    walk_forward_test,
)

__all__ = [
    # Bayesian
    "BetaPosterior",
    "posterior_convergence_probability",
    "HierarchicalPosterior",
    "hierarchical_convergence_probability",
    "CalibrationReport",
    "calibration_report",
    "ConvergenceTrial",
    "collect_convergence_trials",
    # Carry (term-structure-adjusted divergence)
    "carry_adjusted_divergence",
    # Inference (overlapping-aware: HAC + block bootstrap)
    "auto_maxlags",
    "hac_slope_test",
    "stationary_block_bootstrap",
    "block_bootstrap_ci",
    "block_bootstrap_pvalue",
    "effective_sample_size",
    # Mean reversion (OU / AR(1) half-life)
    "HalfLifeEstimate",
    "estimate_half_life",
    "half_life_by_target",
    # Convergence
    "ConvergenceAnalysis",
    "HorizonMetrics",
    "analyze_convergence",
    "convergence_by_quantile",
    # Timing
    "TimingAnalysis",
    "TimingObjective",
    "HorizonTiming",
    "ConvergenceEstimate",
    "optimal_timing",
    "expected_convergence",
    # Validation
    "ValidationResult",
    "ValidationTestResult",
    "ConclusionEnum",
    "TestConclusion",  # backward compat alias
    "OverallVerdict",
    "ValidationConfidence",
    "validate_signal",
    "test_cointegration",
    "test_hac_slope",
    "test_predictive_power",
    "test_stability",
    "walk_forward_test",
    "rolling_predictive_power",
    "predictive_power_by_horizon",
    "signal_rank_autocorrelation",
    "signal_divergence_autocorrelation",
    # Convergence (continued)
    "detect_convergence_failures",
    "detect_regime_breaks",
]
