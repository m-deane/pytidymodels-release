# Visualization Module

23 plot functions with dual matplotlib/plotly backend support. All functions accept `backend="matplotlib"` (default) or `backend="plotly"` for interactive output. These are EDA / signal-assessment plots — not an ops monitoring dashboard.

## Configuration

### PlotConfig

::: py_signals.visualization.config.PlotConfig
    options:
      show_root_heading: true

### set_config()

::: py_signals.visualization.config.set_config
    options:
      show_root_heading: true

### get_config()

::: py_signals.visualization.config.get_config
    options:
      show_root_heading: true

### reset_config()

::: py_signals.visualization.config.reset_config
    options:
      show_root_heading: true

---

## Time Series Plots

### plot_divergence_timeseries()

::: py_signals.visualization.timeseries.plot_divergence_timeseries
    options:
      show_root_heading: true

### plot_divergence_by_target()

::: py_signals.visualization.timeseries.plot_divergence_by_target
    options:
      show_root_heading: true

---

## Distribution Plots

### plot_divergence_distribution()

::: py_signals.visualization.distribution.plot_divergence_distribution
    options:
      show_root_heading: true

### plot_divergence_boxplot()

::: py_signals.visualization.distribution.plot_divergence_boxplot
    options:
      show_root_heading: true

### plot_seasonal_divergence()

::: py_signals.visualization.distribution.plot_seasonal_divergence
    options:
      show_root_heading: true

---

## Heatmaps

### plot_divergence_heatmap()

::: py_signals.visualization.heatmaps.plot_divergence_heatmap
    options:
      show_root_heading: true

### plot_coverage_heatmap()

::: py_signals.visualization.heatmaps.plot_coverage_heatmap

### plot_timing_heatmap()

::: py_signals.visualization.heatmaps.plot_timing_heatmap
    options:
      show_root_heading: true

---

## Cohort Plots

### plot_cohort_paths()

::: py_signals.visualization.cohorts.plot_cohort_paths
    options:
      show_root_heading: true

### plot_funnel()

::: py_signals.visualization.cohorts.plot_funnel
    options:
      show_root_heading: true

### plot_cohort_comparison()

::: py_signals.visualization.cohorts.plot_cohort_comparison
    options:
      show_root_heading: true

### plot_convergence_by_quantile()

::: py_signals.visualization.cohorts.plot_convergence_by_quantile
    options:
      show_root_heading: true

---

## SHAP Explanation Plots

### plot_waterfall()

::: py_signals.visualization.waterfall.plot_waterfall
    options:
      show_root_heading: true

### plot_feature_importance()

::: py_signals.visualization.waterfall.plot_feature_importance
    options:
      show_root_heading: true

---

## Advanced Analysis Plots

### plot_divergence_return_scatter()

::: py_signals.visualization.advanced.plot_divergence_return_scatter
    options:
      show_root_heading: true

### plot_rolling_metrics()

::: py_signals.visualization.advanced.plot_rolling_metrics
    options:
      show_root_heading: true

### plot_panel_summary()

::: py_signals.visualization.advanced.plot_panel_summary
    options:
      show_root_heading: true

### plot_vintage_audit()

::: py_signals.visualization.advanced.plot_vintage_audit
    options:
      show_root_heading: true

### plot_horizon_comparison()

::: py_signals.visualization.advanced.plot_horizon_comparison
    options:
      show_root_heading: true

---

## Assessment Visualization

### plot_assessment_scorecard()

::: py_signals.visualization.assessment.plot_assessment_scorecard
    options:
      show_root_heading: true

### plot_signal_evolution()

::: py_signals.visualization.assessment.plot_signal_evolution
    options:
      show_root_heading: true

### plot_convergence_outcomes()

::: py_signals.visualization.assessment.plot_convergence_outcomes
    options:
      show_root_heading: true

### plot_calibration_curve()

::: py_signals.visualization.assessment.plot_calibration_curve
    options:
      show_root_heading: true
