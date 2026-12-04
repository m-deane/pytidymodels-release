# Analysis Module

Statistical analysis functions for convergence patterns, timing optimization, and signal validation.

## Point-in-time views

The 18 functions in this module whose first argument is `panel` analyse the panel they are given. Take a point-in-time view first with `panel.as_of(d)`, or pass the keyword-only `as_of=d`: `f(panel, as_of=d)` gives the same result as `f(panel.as_of(d))`, and `as_of=None` (the default) changes nothing. `panel.as_of` is not the only convention: `assess_signal(..., as_of=)` / `SignalAssessor` score one target period as seen on a date, and `split_as_of_dates(panel)` cuts the as-of dates into a tuning slice and a holdout for the trade simulator.

## Convergence Analysis

### analyze_convergence()

::: py_signals.analysis.convergence.analyze_convergence
    options:
      show_root_heading: true

### ConvergenceAnalysis

::: py_signals.analysis.convergence.ConvergenceAnalysis
    options:
      members_order: source
      show_root_heading: true

### HorizonMetrics

::: py_signals.analysis.convergence.HorizonMetrics
    options:
      show_root_heading: true

### convergence_by_quantile()

::: py_signals.analysis.convergence.convergence_by_quantile
    options:
      show_root_heading: true

### detect_regime_breaks()

::: py_signals.analysis.convergence.detect_regime_breaks
    options:
      show_root_heading: true

### ConvergenceAnalysis.compare_horizons()

::: py_signals.analysis.convergence.ConvergenceAnalysis.compare_horizons
    options:
      show_root_heading: true

---

## Timing Optimization

### optimal_timing()

::: py_signals.analysis.timing.optimal_timing
    options:
      show_root_heading: true

### expected_convergence()

::: py_signals.analysis.timing.expected_convergence
    options:
      show_root_heading: true

### TimingAnalysis

::: py_signals.analysis.timing.TimingAnalysis
    options:
      members_order: source
      show_root_heading: true

### HorizonTiming

::: py_signals.analysis.timing.HorizonTiming
    options:
      show_root_heading: true

### ConvergenceEstimate

::: py_signals.analysis.timing.ConvergenceEstimate
    options:
      show_root_heading: true

### TimingObjective

::: py_signals.analysis.timing.TimingObjective
    options:
      show_root_heading: true

---

## Signal Validation

### validate_signal()

::: py_signals.analysis.validation.validate_signal
    options:
      show_root_heading: true

### test_cointegration()

::: py_signals.analysis.validation.test_cointegration
    options:
      show_root_heading: true

### test_predictive_power()

::: py_signals.analysis.validation.test_predictive_power
    options:
      show_root_heading: true

### test_stability()

::: py_signals.analysis.validation.test_stability
    options:
      show_root_heading: true

### walk_forward_test()

::: py_signals.analysis.validation.walk_forward_test
    options:
      show_root_heading: true

### test_hac_slope()

Optional Newey–West HAC slope test. Available via
`validate_signal(tests=["hac_slope", ...])`. **Not** in the default four-test
battery. Import as `test_hac_slope as run_hac_slope` in pytest files.

::: py_signals.analysis.validation.test_hac_slope
    options:
      show_root_heading: true

### rolling_predictive_power()

::: py_signals.analysis.validation.rolling_predictive_power
    options:
      show_root_heading: true

### predictive_power_by_horizon()

::: py_signals.analysis.validation.predictive_power_by_horizon
    options:
      show_root_heading: true

### signal_rank_autocorrelation()

::: py_signals.analysis.validation.signal_rank_autocorrelation
    options:
      show_root_heading: true

### signal_divergence_autocorrelation()

::: py_signals.analysis.validation.signal_divergence_autocorrelation
    options:
      show_root_heading: true

### ValidationResult

::: py_signals.analysis.validation.ValidationResult
    options:
      show_root_heading: true

### ValidationTestResult

::: py_signals.analysis.validation.ValidationTestResult
    options:
      show_root_heading: true

### ConclusionEnum

::: py_signals.analysis.validation.ConclusionEnum
    options:
      show_root_heading: true

### OverallVerdict

::: py_signals.analysis.validation.OverallVerdict
    options:
      show_root_heading: true

### ValidationConfidence

::: py_signals.analysis.validation.ValidationConfidence
    options:
      show_root_heading: true

---

## Bayesian Analysis

### posterior_convergence_probability()

::: py_signals.analysis.bayesian.posterior_convergence_probability
    options:
      show_root_heading: true

### BetaPosterior

::: py_signals.analysis.bayesian.BetaPosterior
    options:
      members_order: source
      show_root_heading: true

### collect_convergence_trials()

Settlement-gated Bernoulli trials. Requires M+0 / `settlement_value`; nearer-horizon
proxies and near-zero entries are censored.

::: py_signals.analysis.bayesian.collect_convergence_trials
    options:
      show_root_heading: true

### ConvergenceTrial

::: py_signals.analysis.bayesian.ConvergenceTrial
    options:
      show_root_heading: true

### hierarchical_convergence_probability()

::: py_signals.analysis.bayesian.hierarchical_convergence_probability
    options:
      show_root_heading: true

### HierarchicalPosterior

::: py_signals.analysis.bayesian.HierarchicalPosterior
    options:
      members_order: source
      show_root_heading: true

### calibration_report()

::: py_signals.analysis.bayesian.calibration_report
    options:
      show_root_heading: true

### CalibrationReport

::: py_signals.analysis.bayesian.CalibrationReport
    options:
      show_root_heading: true

---

## Overlapping-aware inference

### hac_slope_test()

::: py_signals.analysis.inference.hac_slope_test
    options:
      show_root_heading: true

### stationary_block_bootstrap()

::: py_signals.analysis.inference.stationary_block_bootstrap
    options:
      show_root_heading: true

---

## Mean reversion

### estimate_half_life()

::: py_signals.analysis.mean_reversion.estimate_half_life
    options:
      show_root_heading: true

### HalfLifeEstimate

::: py_signals.analysis.mean_reversion.HalfLifeEstimate
    options:
      show_root_heading: true

---

## Carry adjustment

### carry_adjusted_divergence()

Diagnostic only. `day_count` cancels under the monthly-horizon approximation
(documented accept).

::: py_signals.analysis.carry.carry_adjusted_divergence
    options:
      show_root_heading: true
