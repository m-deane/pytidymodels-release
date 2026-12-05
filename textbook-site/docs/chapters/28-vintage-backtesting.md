# Chapter 52: Vintage Backtesting

## Learning Objectives

- Understand data vintages and point-in-time analysis
- Create vintage-aware cross-validation splits with VintageCV
- Analyze backtest results across vintages and forecast horizons
- Detect data revision drift and performance degradation
- Visualize backtest results with 11 specialized plot functions
- Integrate vintage backtesting with WorkflowSet for multi-model comparison

![Style A: as-of VintageCV → refit that vintage → score a later revision.](../images/style-a/sa_ch28_vintage.png)

## 28.1 Why Vintages Matter

Standard backtesting uses the final, revised version of historical data. But in production, models never see revised data --- they see the data *as it existed at the time of the forecast*. Economic indicators get revised months after initial release. Sales figures are updated as returns are processed. Sensor data is recalibrated.

This creates a gap between how models are evaluated offline (with revised data) and how they perform online (with preliminary data). Vintage backtesting closes that gap by simulating point-in-time conditions.

Consider GDP forecasting: the Bureau of Economic Analysis releases an "advance" estimate 30 days after a quarter ends, a "second" estimate at 60 days, and a "third" estimate at 90 days. The advance estimate can differ from the final value by several percentage points. A model trained on final values will appear more accurate than it can possibly be in production, where it must forecast using the advance estimate.

> **py-tidymodels Extra:** The `py_backtest` package provides vintage-aware cross-validation that respects the temporal structure of data revisions. It tracks two time dimensions: the *observation date* (what period the data describes) and the *vintage date* (when the snapshot was taken).

```mermaid
graph LR
    subgraph "Observation: Q1 2024 GDP"
        V1[Day 30<br/>Advance Estimate<br/>2.1%]
        V2[Day 60<br/>First Revision<br/>2.3%]
        V3[Day 90<br/>Final<br/>2.4%]
        V1 --> V2 --> V3
    end
    style V1 fill:#43222E,stroke:#F07178,color:#E6EDF7
    style V2 fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style V3 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

## 28.2 Vintage Data Structure

Vintage data requires two date columns:

- **Observation date** (`date_column`): The period the data point refers to (e.g., "January 2024 GDP")
- **Vintage date** (`as_of_col`): When the data was published or snapshot was taken (e.g., "March 2024 release")

Each observation-vintage pair holds a specific value that was known at a specific time. The same observation date may appear multiple times as revisions arrive.

```python
import numpy as np
import pandas as pd
from py_backtest import create_vintage_data

# Synthetic final (revised) monthly macro data, seed 28: 96 months from 2016-01
rng = np.random.default_rng(28)
n = 96
df = pd.DataFrame({
    "date": pd.date_range("2016-01-01", periods=n, freq="MS"),
    "unemployment": 5 + np.cumsum(rng.normal(0, 0.1, n)),
    "inflation": 2 + np.cumsum(rng.normal(0, 0.08, n)),
    "interest_rate": 1 + np.cumsum(rng.normal(0, 0.05, n)),
    "consumer_conf": 100 + np.cumsum(rng.normal(0, 1, n)),
})
df["gdp"] = (2.0 - 0.3 * df["unemployment"] + 0.2 * df["inflation"]
             + 0.01 * df["consumer_conf"] + rng.normal(0, 0.1, n))

# Create synthetic vintage data from the final data
vintage_df = create_vintage_data(
    final_data=df,
    date_column="date",
    n_revisions=3,           # 3 vintages per observation
    revision_std=0.05,       # 5% revision noise
    seed=28,                 # reproducible revisions
)

# The result has multiple rows per observation date
print(vintage_df[["date", "as_of_date", "gdp"]].head(9).round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date as_of_date    gdp
0 2016-01-01 2016-01-01  1.840
1 2016-01-01 2016-01-31  1.785
2 2016-01-01 2016-03-01  1.813
3 2016-02-01 2016-02-01  2.510
4 2016-02-01 2016-03-02  2.307
5 2016-02-01 2016-04-01  2.312
6 2016-03-01 2016-03-01  2.051
7 2016-03-01 2016-03-31  2.076
8 2016-03-01 2016-04-30  1.983</div>

You can also work with real vintage data directly. Many organizations maintain data warehouses with snapshot tables that naturally contain vintage data --- each ETL run creates a new vintage. Central banks and statistical agencies publish vintage datasets explicitly (e.g., the Federal Reserve Bank of Philadelphia's Real-Time Data Research Center).

The key requirement is that `validate_vintage_data()` passes:

```python
from py_backtest import validate_vintage_data

validate_vintage_data(vintage_df, as_of_col="as_of_date", date_column="date")
# Raises ValueError if structure is invalid
```

For working with existing vintage datasets, you can also select specific vintages:

```python
from py_backtest import select_vintage, get_latest_vintage_data

# Get data as it was known on a specific date
# NOTE: the forecast-date argument is `vintage_date`, not `as_of_date`;
# `date_column` names the observation-date column (the deprecated alias
# is `date_col`, which still works but warns). `group_col` replaces
# `group_by` the same way.
snapshot = select_vintage(
    vintage_df,
    as_of_col="as_of_date",
    date_column="date",
    vintage_date=pd.Timestamp("2023-06-01"),
)
# For each observation date, returns the single row known as of the
# most recent vintage <= vintage_date (vintage_selection="latest", the
# default). Pass vintage_selection="exact" to require an exact
# as_of_date match instead of a most-recent-available lookup.

# Get latest available data for each observation
latest = get_latest_vintage_data(vintage_df, as_of_col="as_of_date", date_column="date")
```

```mermaid
graph TD
    subgraph "VintageCV Folds"
        direction TB
        F1["Fold 1: Train on data as of Jan 2023 → Predict Feb-Mar"]
        F2["Fold 2: Train on data as of Apr 2023 → Predict May-Jun"]
        F3["Fold 3: Train on data as of Jul 2023 → Predict Aug-Sep"]
    end
    F1 --> COMPARE[Compare Forecasts<br/>Across Vintages]
    F2 --> COMPARE
    F3 --> COMPARE
    COMPARE --> DRIFT[Detect Model<br/>Drift Over Time]
    style DRIFT fill:#43222E,stroke:#F07178,color:#E6EDF7
```

## 28.3 VintageCV: Point-in-Time Cross-Validation

`VintageCV` creates rolling forecast splits that respect vintage boundaries. At each fold, the training data consists only of observations available at the vintage date --- no future revisions leak in.

```python
from py_backtest import VintageCV

vintage_cv = VintageCV(
    data=vintage_df,
    as_of_col="as_of_date",
    date_column="date",
    initial="2 years",          # Training window size
    assess="3 months",          # Test/forecast window size
    skip=0,                     # Gap between consecutive folds
    lag=0,                      # Gap between train and test periods
    vintage_selection="latest",  # Use most recent vintage at forecast time
    slice_limit=None,           # Max number of folds (None = all)
    outcome_col="gdp",          # scored against the realised value
    future_predictors="persistence",  # fill unpublished test-window predictors (Chapter 57)
)

print(f"Number of folds: {len(vintage_cv)}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Number of folds: 24</div>

### Time Parameters

The `initial`, `assess`, `skip`, and `lag` parameters accept flexible formats:

| Format | Example | Description |
|--------|---------|-------------|
| String | `"2 years"` | Human-readable period |
| Integer | `24` | Number of unique observation dates |
| Timedelta | `pd.Timedelta(days=730)` | Pandas Timedelta |

### Vintage Selection Strategies

- **`"latest"`** (default): At each forecast point, use the most recent vintage available. This simulates a forecaster who always uses the best data available at decision time. For example, if the forecast date is March 15 and vintages exist for March 1 and April 1, the March 1 vintage is selected.
- **`"exact"`**: Require an exact vintage date match. Use this when you need precise point-in-time reconstruction, such as regulatory backtesting where the exact information set must be documented.

The `slice_limit` parameter caps the number of folds, which is useful for expensive models or initial exploratory analysis.

### Iterating Over Folds

```python
for i, rsplit in enumerate(vintage_cv):
    train = rsplit.training()
    test = rsplit.testing()
    info = rsplit.get_vintage_info()

    print(f"Fold {i}: train={len(train)}, test={len(test)}, "
          f"vintage={info['vintage_date']}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Fold 0: train=24, test=3, vintage=2017-12-01 00:00:00
Fold 1: train=24, test=3, vintage=2018-03-01 00:00:00
Fold 2: train=24, test=3, vintage=2018-06-01 00:00:00
Fold 3: train=24, test=3, vintage=2018-09-01 00:00:00
Fold 4: train=24, test=3, vintage=2018-12-01 00:00:00
Fold 5: train=24, test=3, vintage=2019-03-01 00:00:00
Fold 6: train=24, test=3, vintage=2019-06-01 00:00:00
Fold 7: train=24, test=3, vintage=2019-09-01 00:00:00
Fold 8: train=24, test=3, vintage=2019-12-01 00:00:00
Fold 9: train=24, test=3, vintage=2020-03-01 00:00:00
Fold 10: train=24, test=3, vintage=2020-06-01 00:00:00
Fold 11: train=24, test=3, vintage=2020-09-01 00:00:00
Fold 12: train=24, test=3, vintage=2020-12-01 00:00:00
Fold 13: train=24, test=3, vintage=2021-03-01 00:00:00
Fold 14: train=24, test=3, vintage=2021-06-01 00:00:00
Fold 15: train=24, test=3, vintage=2021-09-01 00:00:00
Fold 16: train=24, test=3, vintage=2021-12-01 00:00:00
Fold 17: train=24, test=3, vintage=2022-03-01 00:00:00
Fold 18: train=24, test=3, vintage=2022-06-01 00:00:00
Fold 19: train=24, test=3, vintage=2022-09-01 00:00:00
Fold 20: train=24, test=3, vintage=2022-12-01 00:00:00
Fold 21: train=24, test=3, vintage=2023-03-01 00:00:00
Fold 22: train=24, test=3, vintage=2023-06-01 00:00:00
Fold 23: train=24, test=3, vintage=2023-09-01 00:00:00</div>

## 28.4 VintageSplit and VintageRSplit

Each fold in the `VintageCV` is represented by a `VintageRSplit`, which wraps a `VintageSplit` dataclass.

`VintageSplit` is a frozen dataclass extending the base `Split` class with vintage-specific metadata:

```python
from py_backtest import VintageSplit

# VintageSplit attributes:
# - data: Original vintage DataFrame
# - in_id / out_id: Training / testing indices (numpy arrays)
# - id: Split identifier (e.g., "Vintage001")
# - vintage_date: pd.Timestamp - date of data vintage used
# - training_start / training_end: Training period boundaries
# - test_start / test_end: Test period boundaries
# - as_of_col / date_column: Column names
# - vintage_selection: Strategy used ("latest" or "exact")
```

`VintageRSplit` provides the familiar `training()` and `testing()` methods that return DataFrames, plus `get_vintage_info()` for metadata:

```python
rsplit = vintage_cv[0]  # First fold
info = rsplit.get_vintage_info()
print(info)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'vintage_date': Timestamp('2017-12-01 00:00:00'), 'training_start': Timestamp('2016-01-01 00:00:00'), 'training_end': Timestamp('2017-12-01 00:00:00'), 'test_start': Timestamp('2018-01-01 00:00:00'), 'test_end': Timestamp('2018-03-01 00:00:00'), 'n_train_obs': 24, 'n_test_obs': 3, 'lead_time': Timedelta('31 days 00:00:00'), 'test_window_span': Timedelta('59 days 00:00:00'), 'forecast_horizon': Timedelta('31 days 00:00:00')}</div>

## 28.5 BacktestResults: Analyzing Performance

After running backtests through a `WorkflowSet`, the results are collected in a `BacktestResults` object.

```python
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.boost_tree import boost_tree
from py_workflowsets.workflowset import WorkflowSet
from py_yardstick.metrics import metric_set, rmse, mae, r_squared

formula = "gdp ~ unemployment + inflation + interest_rate + consumer_conf"

# Create workflows
wf_set = WorkflowSet.from_cross(
    preproc={"base": formula},
    models={"linear": linear_reg(), "boosted": boost_tree(trees=100)}
)

# Run backtests
results = wf_set.fit_backtests(
    vintage_cv,
    metrics=metric_set(rmse, mae, r_squared)
)
```

On **stacked panel** vintage data, date-only `idxmax` collapses multiple
groups that share an as-of date. `WorkflowSet.fit_backtests_grouped` rebuilds
the `VintageCV` with `group_col=` so each series keeps its own vintages:

```python
# Needs a stacked panel table with a "store" column (the monthly frame above is one series)
results = wf_set.fit_backtests_grouped(
    vintage_cv,
    group_col="store",
    metrics=metric_set(rmse, mae, r_squared),
)
```

`final_revision_metrics` (in `py_backtest.vintage_utils`) summarizes the last
revision per observation, which is useful after a grouped run. The dashboard's
**Backtest** tab calls the pooled `fit_backtests` path and refuses a table with
several series (a 422), so use the library method when the panel would
otherwise collapse. Chapter 54 runs a grouped backtest end to end.

### Collecting Metrics

```python
# Per-vintage metrics
metrics = results.collect_metrics(by_vintage=True)
print(metrics.head())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      metric     value     wflow_id vintage_date  n_obs forecast_horizon
0       rmse  0.044402  base_linear   2017-12-01      3          31 days
1        mae  0.032380  base_linear   2017-12-01      3          31 days
2  r_squared -0.353058  base_linear   2017-12-01      3          31 days
3       rmse  0.027621  base_linear   2018-03-01      3          31 days
4        mae  0.020720  base_linear   2018-03-01      3          31 days</div>

```python

# Averaged across vintages
avg_metrics = results.collect_metrics(by_vintage=False)

# With summary statistics
summary = results.collect_metrics(by_vintage=True, summarize=True)
```

### Ranking Models

```python
top_models = results.rank_results("rmse", n=5)
best_id, best_row = results.extract_best_workflow("rmse")
print(f"Best workflow: {best_id}")
print(top_models.round(4).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Best workflow: base_linear
 rank     wflow_id  mean_rmse  std_rmse  n_vintages
    1  base_linear     0.1060    0.0561          24
    2 base_boosted     0.1397    0.0888          24</div>

`rank_results()` averages the specified metric across all vintage folds and ranks workflows from best to worst. `extract_best_workflow()` returns a tuple: the workflow ID with the best average performance and its summary row.

The direction comes from the metric name: `rmse` and `mae` rank lowest first, `r_squared` ranks highest first (resolved by `py_yardstick.resolve_metric_direction`; an unrecognised name is treated as lower-is-better with a `UserWarning`). Pass `maximize=True` or `maximize=False` to override it. The same inference applies to `detect_performance_degradation()`, where for `r_squared` a *fall* is the degradation.

### Horizon Analysis

```python
# Metrics broken down by forecast horizon
horizon_metrics = results.analyze_forecast_horizon(metric="rmse")

# Predictions by horizon for detailed inspection
horizon_preds = results.collect_predictions_by_horizon()
```

### Drift and Revision Analysis

```python
# Detect performance degradation over time
drift = results.analyze_vintage_drift(metric="rmse")

# A fit_resamples run on the final (unrevised) data, for the revision comparison below
from py_rsample import time_series_cv
final_cv = time_series_cv(df, date_column="date", initial=24, assess=3, skip=0, cumulative=True)
final_results = wf_set.fit_resamples(final_cv, metrics=metric_set(rmse, mae, r_squared))

# Measure impact of data revisions: final_results is a fit_resamples run on
# the final data (without it the final columns are NaN)
revision_impact = results.compare_vintage_vs_final(metric="rmse", final_results=final_results)

# Identify outlier revisions (needs the vintage table itself)
outliers = results.detect_revision_outliers(
    vintage_data=vintage_df, as_of_col="as_of_date", date_column="date"
)

# Statistical significance of model differences: name both workflows.
# Prefer the per-prediction Diebold-Mariano test (Chapter 55).
significance = results.test_model_significance("base_linear", "base_boosted", metric="rmse")
dm = results.diebold_mariano_test("base_linear", "base_boosted")
```

### Performance Monitoring

These methods go beyond static metrics to detect *trends* in model performance:

```python
# Detect degradation trends
degradation = results.detect_performance_degradation(
    metric="rmse",
    window=3  # Rolling window of vintages
)

# Coverage analysis (for models with prediction intervals)
coverage = results.analyze_coverage(alpha=0.05)

# Confidence intervals around metrics
ci = results.compute_confidence_intervals(metric="rmse", confidence=0.95)
```

`detect_performance_degradation()` applies a rolling window across vintage folds to identify whether model accuracy is systematically worsening over time. This is an early warning system: if RMSE is trending upward across recent vintages, the model may need retraining before production performance deteriorates further.

### Collecting Raw Predictions

```python
# Get all predictions across all folds
all_preds = results.collect_predictions()
print(all_preds.columns)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Index(['.pred', 'actual', 'residual', 'date', 'wflow_id', 'vintage_date'], dtype='object')</div>

This provides access to the raw prediction-actual pairs, useful for custom analysis not covered by the built-in methods.

## 28.6 Backtest Visualizations

The `py_backtest` package includes 11 visualization functions, all available both as standalone functions and as methods on `BacktestResults`.

### Accuracy Over Time

```python
fig = results.plot_accuracy_over_time(
    metric="rmse",
    by_workflow=True,
    workflows=None,   # None = all workflows
    show=True,
    figsize=(12, 6)
)
```

![Accuracy Over Time: RMSE tracked across vintage dates for multiple models](../images/ch28_code_accuracy_over_time.png)

Shows how each model's accuracy evolves across vintage dates. Upward trends in RMSE indicate performance degradation.

![Forecast Accuracy Over Time by Vintage](../images/ch28_accuracy_over_time.png)

The line chart tracks RMSE across vintage dates for two models. Both show degrading accuracy over time, with Linear Regression deteriorating faster than XGBoost. The annotated arrow marks the upward drift --- an early warning that the model may need retraining as the data distribution shifts.

### Horizon Comparison

```python
from py_backtest import plot_horizon_comparison

fig = plot_horizon_comparison(results, metric="rmse")
```

![Horizon Comparison: Grouped bar chart of RMSE across forecast horizons for three models](../images/ch28_code_horizon_comparison.png)

Compares error across different forecast horizons. Typically, longer horizons produce larger errors, but the rate of degradation varies by model.

![Error by Forecast Horizon](../images/ch28_horizon.png)

The grouped bar chart compares RMSE across four forecast horizons (1-step through 12-step) for three models. Error grows with horizon length for all models, but at different rates: ARIMA holds the advantage at short horizons while XGBoost is more competitive at longer horizons where complex feature interactions become important.

### Horizon Error Timeline

```python
from py_backtest import plot_horizon_error_timeline

fig = plot_horizon_error_timeline(results, metric="rmse")
```

![Horizon Error Timeline: RMSE at each horizon tracked over vintage dates](../images/ch28_code_horizon_error_timeline.png)

Combines time and horizon dimensions: shows how forecast error at each horizon changes over time.

### Horizon Model Comparison

```python
from py_backtest import plot_horizon_model_comparison

fig = plot_horizon_model_comparison(results, metric="rmse")
```

![Horizon Model Comparison: Faceted bar charts showing which model wins at each horizon](../images/ch28_code_horizon_model_comparison.png)

Which model is best at 1-month horizons? 3-month? 6-month? This plot reveals that the best model may differ by horizon.

### Vintage Drift

```python
from py_backtest import plot_vintage_drift

fig = plot_vintage_drift(results, metric="rmse")
```

![Vintage Drift: Revision magnitude and drift trend across vintage dates](../images/ch28_code_vintage_drift.png)

Visualizes data drift by showing how revision magnitude and performance metrics shift across vintage dates.

### Revision Impact

```python
from py_backtest import plot_revision_impact

fig = plot_revision_impact(results)
```

![Revision Impact: Scatter plot of revision magnitude vs forecast error](../images/ch28_code_revision_impact.png)

Quantifies how much data revisions affect forecast accuracy, helping teams decide whether to invest in nowcasting or wait for revised data.

![Data Revision Impact on Forecast Accuracy](../images/ch28_revision.png)

The scatter plot reveals the relationship between data revision magnitude and forecast error. Each point is one observation; the color scale indicates revision size. The dashed trend line confirms a positive relationship: larger revisions between initial and final data releases produce larger forecast errors, quantifying the cost of using preliminary data.

### Residual Diagnostics

```python
from py_backtest import plot_residual_diagnostics

# `workflow` is a workflow id from the set, e.g. "base_linear" (preproc name + model name)
fig = plot_residual_diagnostics(results, workflow="base_linear")
```

![Backtest Residual Diagnostics: 4-panel histogram, Q-Q, fitted vs residuals, and time series](../images/ch28_code_residual_diagnostics.png)

Standard residual diagnostic plots (histogram, Q-Q, fitted vs residuals, time series) applied to backtest residuals.

### Forecast vs Actual

```python
from py_backtest import plot_forecast_vs_actual

fig = plot_forecast_vs_actual(results, workflow="base_linear")
```

![Forecast vs Actual: Forecasted and actual values overlaid across vintage folds](../images/ch28_code_forecast_vs_actual.png)

Overlays forecasted values against actuals across all vintage folds. This is the easiest visualization to read for stakeholders: "Here is what the model predicted at each vintage date, and here is what actually happened."

### Model Comparison Matrix

```python
from py_backtest import plot_model_comparison_matrix

fig = plot_model_comparison_matrix(results)
```

![Model Comparison Matrix: Heatmap of all models across all metrics](../images/ch28_code_model_comparison_matrix.png)

A heatmap of all models across all metrics, providing a dense comparison view.

### Confidence Intervals

```python
from py_backtest import plot_confidence_intervals

fig = plot_confidence_intervals(results)
```

![Confidence Intervals: Prediction intervals with empirical coverage and outlier markers](../images/ch28_code_confidence_intervals.png)

Visualizes prediction intervals and their empirical coverage across vintages.

### Vintage CV Folds

```python
from py_backtest import plot_vintage_cv_folds

fig = plot_vintage_cv_folds(vintage_cv, target_col="gdp")  # target_col defaults to "target"
```

![Vintage CV Folds: Timeline showing training and test windows at each vintage date](../images/ch28_code_vintage_cv_folds.png)

A timeline visualization of the CV fold structure, showing training and test windows at each vintage date.

## 28.7 Practical Example: Economic Indicator Forecasting

```python
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_workflows.workflow import workflow
from py_workflowsets.workflowset import WorkflowSet
from py_yardstick.metrics import metric_set, rmse, mae, r_squared

# Simulate vintage economic data
final_data = df  # the synthetic monthly frame built in 28.2
vintage_df = create_vintage_data(
    final_data=final_data,
    date_column="date",
    n_revisions=4,        # Initial + 3 revisions
    revision_std=0.03,    # 3% revision noise
    seed=28,
)

# Create vintage CV
vcv = VintageCV(
    data=vintage_df,
    as_of_col="as_of_date",
    date_column="date",
    initial="5 years",
    assess="1 year",
    skip="3 months",
    lag=0,
    vintage_selection="latest",
    outcome_col="gdp",
    future_predictors="persistence",
)

print(f"Created {len(vcv)} backtest folds")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Created 2 backtest folds</div>

```python
# Define competing models
formula = "gdp ~ unemployment + inflation + interest_rate + consumer_conf"
models = {
    "linear": linear_reg(),
    "boosted": boost_tree(trees=150, tree_depth=3),
}

wf_set = WorkflowSet.from_cross(
    preproc={"base": formula},
    models=models
)

# Run vintage backtests
metrics = metric_set(rmse, mae, r_squared)
results = wf_set.fit_backtests(vcv, metrics=metrics)

# Analyze
print("\n--- Top Models by RMSE ---")
print(results.rank_results("rmse", n=5))

print("\n--- Vintage Drift ---")
drift = results.analyze_vintage_drift("rmse")
print(drift)

print("\n--- Revision Impact ---")
revision = results.compare_vintage_vs_final()
print(revision)

# Visualize
results.plot_accuracy_over_time(metric="rmse", by_workflow=True)
results.plot_horizon_comparison(metric="rmse")
results.plot_vintage_drift(metric="rmse")
results.plot_revision_impact()
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">
--- Top Models by RMSE ---
   rank      wflow_id  mean_rmse  std_rmse  n_vintages
1     1   base_linear   0.148835  0.081627           2
0     2  base_boosted   0.188245  0.134468           2

--- Vintage Drift ---
       wflow_id vintage_date  metric_value  drift_from_start   drift_pct
0   base_linear   2020-12-01      0.091116          0.000000    0.000000
1   base_linear   2022-03-01      0.206554          0.115438  126.693747
2  base_boosted   2020-12-01      0.093162          0.000000    0.000000
3  base_boosted   2022-03-01      0.283328          0.190166  204.124832

--- Revision Impact ---
       wflow_id  vintage_rmse  ...  revision_impact_pct  is_improvement
2  base_boosted      0.188245  ...                  NaN             NaN
5   base_linear      0.148835  ...                  NaN             NaN

[2 rows x 6 columns]</div>

On this 96-month synthetic frame the 5-year initial window leaves room for only two folds, so the numbers are a demonstration of the calls, not a result: the linear model is better on average (mean RMSE 0.149 against 0.188), and both models' RMSE rises between the two vintages (127 percent and 204 percent). The `Revision Impact` percentages are NaN because no final-data run was passed to `compare_vintage_vs_final()`. The four plots below come from an earlier run on different data and show the same views; they do not reproduce the two-fold numbers above.

![Vintage Backtest Accuracy Over Time](../images/ch28_code_practical_accuracy.png)

![Horizon Comparison for Vintage Backtest](../images/ch28_code_practical_horizon.png)

![Vintage Drift Analysis](../images/ch28_code_practical_drift.png)

![Revision Impact Analysis](../images/ch28_code_practical_revision.png)

## Fold-Aware Feature Selection in Vintage Backtests

Standard feature selection steps assume a single, stable training set. In vintage backtesting, that assumption breaks down in three distinct ways, and ignoring it produces selection decisions that are poorly calibrated to the actual training data available at each forecast date.

### The Problem: Three Sources of Miscalibration

**Unequal training history across folds.** Early vintage folds have shorter training histories than late folds. A permutation-importance step calibrated to select the top 15 predictors from 300 observations may behave very differently when only 60 observations are available. With limited data, importance estimates are noisier, and a fixed selection threshold will either admit too many spurious predictors (overfitting the noise) or discard useful ones. The selection step needs to know how much data it has relative to the full backtest span, so it can adapt accordingly.

**Holdout boundaries must respect the vintage date.** Many feature selection methods partition training data into a calibration set and a holdout set used to evaluate candidate features. In vintage mode, using a fixed `holdout_frac=0.2` can silently include observations from after the as-of date, because the hold-out is computed as a tail slice of whatever training data the fold provides. The holdout boundary should instead be anchored at the vintage's as-of date, so that importance is evaluated only on data that would really have been available at forecast time.

**Identical treatment of all folds is incorrect.** Without fold-position awareness, selection steps behave identically across all folds. They apply the same threshold, the same block size, and the same stability criterion regardless of whether the fold is the first in a backtest of ten or the last. This is incorrect even when the raw training lengths happen to be equal, because the as-of date still differs between folds and determines the legitimate holdout window.

### The FoldContext Mechanism

`FoldContext` is a lightweight dataclass that travels with each fold through the backtest execution pipeline. It carries four fields: `fold_index` (0-based position in the backtest), `n_folds` (total number of folds), `as_of_date` (the vintage date for this fold, as a `pd.Timestamp` or `None`), and `extra` (a dict that holds a `VintageContext` under the key `"vintage"` when running in vintage mode).

The mechanism is automatic. `_fit_single_workflow_backtest` constructs a `FoldContext` from the `VintageSplit` metadata for each fold and passes it to `Workflow.fit(_fold_context=fold_ctx)`. The workflow forwards it to `Recipe.prep()`, which stores it on the DataFrame attribute `_fold_context` before calling each step's `prep()` method. A fold-aware step retrieves it with `X.attrs.get('_fold_context')`. Steps that do not inspect this attribute continue to behave exactly as before, so the mechanism is fully backward-compatible.

### Three Fold-Aware Steps

#### step_select_fold_aware_importance

This step wraps permutation importance with vintage-date-aware holdout logic. When `as_of_date` is present in the `FoldContext` and the training DataFrame has a `DatetimeIndex`, the step locates the last row whose index falls at or before the vintage date and uses that as the calibration/holdout split point. The `holdout_frac` parameter is a fallback when no as-of date is available, for example when running outside a vintage backtest.

```python
from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance
from py_recipes import recipe

rec = (
    recipe("gdp ~ .", df)
    .step_select_fold_aware_importance(
        outcome="gdp",
        n_features_to_select=15,
        guard='holdout',
        holdout_frac=0.2,   # used as fallback if no as_of_date
    )
)
# In a vintage backtest, holdout_frac is ignored — the boundary comes
# from the vintage split's as_of_date via FoldContext
```

#### step_select_ts_stability

Stability selection runs a base selection step repeatedly on bootstrap subsamples of the training data and keeps only predictors that appear in at least `frequency_threshold` proportion of runs. For early folds with limited data, the base step's importance estimates are more variable, so raw stability frequencies are less reliable at the standard threshold. This step automatically tightens the threshold for early folds using a linear ramp: at fold 0 of 10 the effective threshold rises toward 0.85; by the final fold it equals the configured `frequency_threshold`.

```python
from py_recipes.steps.ts_stability_selection import StepSelectTsStability
from py_recipes import recipe

rec = (
    recipe("gdp ~ .", df)
    .step_select_ts_stability(
        outcome="gdp",
        base_step=StepSelectFoldAwareImportance(outcome="gdp", n_features_to_select=3),
        frequency_threshold=0.7,
    )
)
# At fold 0 of 10: effective threshold ~0.85 (early fold, less data)
# At fold 9 of 10: effective threshold = 0.70 (full data, no adjustment)
```

#### step_select_block_permutation

Block permutation importance preserves autocorrelation structure by permuting contiguous blocks of observations rather than individual rows. The correct block size depends on the length of the training set: blocks that are appropriate for 200 observations are too coarse for 50. This step scales `block_size` proportionally to the fold's training length relative to the full dataset length, using the fold position embedded in `FoldContext`.

```python
from py_recipes.steps.block_permutation import StepSelectBlockPermutation
from py_recipes import recipe

rec = (
    recipe("gdp ~ .", df)
    .step_select_block_permutation(
        outcome="gdp",
        n_features_to_select=10,
        block_size=20,  # calibrated to full dataset
    )
)
# At fold 0 (50 obs / 200 total): effective_block_size = max(1, round(20 * 0.25)) = 5
# At fold 4 (200 obs / 200 total): effective_block_size = 20 (unchanged)
```

### End-to-End Example

The three steps compose naturally with `WorkflowSet.fit_backtests()`. No special configuration is needed to activate fold-context passing; it happens automatically whenever `VintageCV` is the resampler.

```python
from py_workflowsets import WorkflowSet
from py_backtest.vintage_cv import VintageCV
from py_recipes import recipe
from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance
from py_parsnip import linear_reg
from py_workflows.workflow import workflow
from py_recipes import all_numeric_predictors
import pandas as pd

# Build vintage-aware recipe on the monthly frame from 28.2
rec = (
    recipe("gdp ~ .", df)
    .step_select_fold_aware_importance(outcome="gdp", n_features_to_select=3, guard='holdout')
    .step_normalize(all_numeric_predictors())
)

wf_set = WorkflowSet.from_cross(recipes={"select": rec}, models={"linear": linear_reg()})

vcv = VintageCV(
    data=vintage_df, as_of_col="as_of_date", date_column="date",
    initial="2 years", assess="6 months",
    outcome_col="gdp", future_predictors="persistence",
)

# FoldContext with as_of_date is automatically constructed for each fold
results = wf_set.fit_backtests(vcv)
print(len(vcv), "folds |", results.collect_metrics(by_vintage=False).round(3).to_string(index=False))
```

```text
12 folds |      wflow_id    metric  value
select_linear       mae  0.101
select_linear r_squared -2.283
select_linear      rmse  0.116
```

Each fold's recipe prep receives a `FoldContext` containing the fold's as-of date. The importance step sets its holdout boundary at that date, and the block size adapts to the fold's training length. The resulting feature sets may differ across folds. That is the correct behavior, because the optimal predictor set differs depending on how much historical data is available.

### Advanced: Writing a Custom Fold-Aware Step

Any recipe step can read the fold context. The pattern is a single `attrs` lookup at the start of `prep()`.

```python
# Custom step that reads fold context:
def prep(self, X, y=None, training=True):
    fold_ctx = X.attrs.get('_fold_context')
    if fold_ctx is not None:
        as_of = fold_ctx.as_of_date       # pd.Timestamp or None
        fold_n = fold_ctx.fold_index       # 0-based
        n_folds = fold_ctx.n_folds         # total folds
        vintage = fold_ctx.extra.get('vintage')  # VintageContext
```

Steps that do not call `X.attrs.get('_fold_context')` are completely unaffected. The context is passed by attribute rather than by argument so that no existing step signatures need to change.

## Strides, tidy frames and all-failed handling

The sections above build the folds and read the results. Four smaller APIs make a backtest easier to script: a stride you set directly, broom-style result frames, a best-value shortcut, and control over what happens when every fit fails. This section uses real data: daily gas demand and weather for Austria from `_md/__data/european_gas_demand_weather_data.csv`, averaged to months. `create_vintage_data` adds three revisions per month, as in section 28.2, so the revisions are simulated and the demand and weather are not. Predictors for the test window are held at their last published value (`future_predictors="persistence"`), which needs `outcome_col`.

```python
import warnings
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

raw = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
austria = raw[raw["country"] == "Austria"].set_index("date")
monthly = austria[["gas_demand", "temperature", "wind_speed"]].resample("MS").mean().reset_index()
vint = create_vintage_data(monthly, date_column="date", n_revisions=3, revision_std=0.02,
                           revision_lag="1 month", seed=28)
print("months:", len(monthly), "| vintage rows:", len(vint))

def make_cv(step=None, policy="persistence"):
    return VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=72, assess=6,
                     expanding=True, outcome_col="gas_demand", future_predictors=policy, step=step)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">months: 133 | vintage rows: 399</div>

### Setting the stride with step

By default consecutive forecast dates are `skip + assess` observation dates apart, so with `assess=6` and `skip=0` a new fold starts every six months. `step=` sets that stride directly, in observation dates, and accepts the same formats as `assess`. It replaces `skip`: setting both to non-default values raises `ValueError`. The stride is `VintageCV`'s own; it is unrelated to `py_rsample.sliding`.

```python
for step in [None, 12, 3]:
    cv = make_cv(step)
    ends = [fold.get_vintage_info()["vintage_date"].strftime("%Y-%m") for fold in cv]
    print(f"step={step!s:>4}: {len(cv):2d} folds, forecast dates {ends[0]} ... {ends[-1]}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">step=None: 10 folds, forecast dates 2018-12 ... 2023-06
step=  12:  5 folds, forecast dates 2018-12 ... 2022-12
step=   3: 19 folds, forecast dates 2018-12 ... 2023-06</div>

Leaving `step` unset gives ten folds spaced six months apart. `step=12` keeps one forecast per year, and `step=3` overlaps the six-month test windows so that each month is scored by two folds. Smaller strides cost more fits and give correlated folds, so standard errors computed across them look tighter than the evidence supports.

### tidy(), glance() and best_value()

`tidy()` returns the per-vintage metrics as one long frame with a fixed column order, the same rows as `collect_metrics(by_vintage=True)`. It is the shape to hand to a plotting or joining step.

```python
ws = WorkflowSet.from_cross(formulas=["gas_demand ~ temperature", "gas_demand ~ temperature + wind_speed"],
                            models=[linear_reg()])
results = ws.fit_backtests(make_cv(step=12), metrics=metric_set(rmse, mae))
print(results.tidy().head(6).round(0).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">            wflow_id vintage_date metric  value  n_obs forecast_horizon
formula_1_linear_reg   2018-12-01   rmse 4446.0      6          31 days
formula_1_linear_reg   2018-12-01    mae 3557.0      6          31 days
formula_1_linear_reg   2019-12-01   rmse 5391.0      6          31 days
formula_1_linear_reg   2019-12-01    mae 4749.0      6          31 days
formula_1_linear_reg   2020-12-01   rmse 5071.0      6          31 days
formula_1_linear_reg   2020-12-01    mae 4552.0      6          31 days</div>

`glance()` gives one row per workflow, with the number of vintages scored and the number of errors. A workflow that failed to fit still appears, with `n_vintages=0` and `n_errors=1`, so a missing model is visible instead of silently absent. `best_value(metric)` returns the mean of the top-ranked workflow, with the direction taken from the metric name as in `rank_results`.

```python
print(results.glance().to_string(index=False))
print("best mean RMSE:", round(results.best_value("rmse"), 1))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">            wflow_id  n_vintages  n_errors date_col
formula_1_linear_reg           5         0     date
formula_2_linear_reg           5         0     date
best mean RMSE: 4747.9</div>

### Ranking in long form

`rank_results(..., type="long")` returns `rank, wflow_id, metric, mean, std_err, n`, where `std_err` is the standard deviation across vintages divided by the square root of `n`. With `by_vintage=True` it returns the winner at each forecast date instead.

```python
print(results.rank_results("rmse", type="long").round(1).to_string(index=False))
print(results.rank_results("rmse", by_vintage=True, n=1, type="long").round(1).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;"> rank             wflow_id metric   mean  std_err  n
    1 formula_2_linear_reg   rmse 4747.9    140.0  5
    2 formula_1_linear_reg   rmse 4967.7    270.7  5
 rank             wflow_id vintage_date metric  value
    1 formula_2_linear_reg   2018-12-01   rmse 4440.3
    1 formula_2_linear_reg   2019-12-01   rmse 4909.4
    1 formula_2_linear_reg   2020-12-01   rmse 4413.1
    1 formula_1_linear_reg   2021-12-01   rmse 4256.9
    1 formula_2_linear_reg   2022-12-01   rmse 5135.9</div>

The second workflow, which adds wind speed, leads on average by about 220 RMSE units, but the standard errors are 140 and 271 on five folds, and the per-vintage table shows the other formula winning in 2021. Read this as a small edge that five folds cannot confirm.

### When every fit fails

A partial failure never raises: the failed workflow goes into `.errors` and the rest are scored. When every fit fails, `on_all_failed` decides what you see. `None` (the default) warns and returns an empty result, and adds a `FutureWarning` that the default will become `"raise"`. `"warn"` keeps the current behaviour without the `FutureWarning`. `"raise"` stops with a `ValueError` carrying the failure count and the first error. Below, `future_predictors="unavailable"` blanks the test predictors, which a linear model cannot take, so every fit fails.

```python
only_temp = WorkflowSet.from_cross(formulas=["gas_demand ~ temperature"], models=[linear_reg()])
for mode in [None, "warn", "raise"]:
    strict = make_cv(step=12, policy="unavailable")      # NaN predictors: every fit fails
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = only_temp.fit_backtests(strict, metrics=metric_set(rmse), on_all_failed=mode)
            outcome = f"returned, {len(out.errors)} error(s) kept"
        except ValueError as err:
            outcome = "ValueError"
    kinds = sorted({w.category.__name__ for w in caught if "backtest" in str(w.message)})
    print(f"on_all_failed={mode!s:>5}: {outcome:<28} warnings: {kinds}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">on_all_failed= None: returned, 1 error(s) kept    warnings: ['FutureWarning', 'UserWarning']
on_all_failed= warn: returned, 1 error(s) kept    warnings: ['UserWarning']
on_all_failed=raise: ValueError                   warnings: []</div>

Pass `"raise"` in scripts and CI, where an empty result should stop the run. `fit_backtests_grouped` takes the same argument.

## The dashboard's Backtest tab and the Data tab's as-of card

The React dashboard runs this chapter's workflow from two places. The **Data** tab's **As-of date** card (vintage column, as-of date, `Latest known` or `Exact vintage`) produces the snapshot a model is fitted on, through `select_vintage`. The **Backtest** tab (`/dashboard/backtest`) refits one model of the run on each vintage with `VintageCV` and shows Summary Metrics (with "Std across folds" and a CV column), a **Drift Summary** card from `detect_performance_degradation`, and the Accuracy Over Time, Horizon Comparison, Vintage Drift and Revision Impact plots. Its **Future predictors** select maps to `future_predictors` (`Last known value` = `persistence`, `First release (not point-in-time)`, `Leave blank (strict)` = `unavailable`). The tab is held back with a sentence when the data has no as-of column. Chapters 53, 54, 55 and 57 give the field-by-field mapping. No screenshot of the Backtest tab is available: no bundled example dataset has a vintage column.

## Deep dives

- [Chapter 53](140-vintage-data-and-vintagecv-folds.md): vintage data, `select_vintage` and every `VintageCV` argument
- [Chapter 54](141-running-backtests-and-reading-results.md): `fit_backtests`, horizon metrics, grouped backtests
- [Chapter 55](142-judging-a-backtest.md): Diebold-Mariano, drift, revisions, importance over vintages
- [Chapter 57](143-point-in-time-policies-and-sensitivity.md): policies, `known_in_advance`, sensitivity on kept fits

## Summary

Vintage backtesting simulates real production conditions by respecting the temporal structure of data revisions. `VintageCV` creates point-in-time splits where models only see data that was available at the forecast date. `BacktestResults` provides analysis tools including drift detection, revision impact measurement, and performance degradation monitoring. The 11 visualization functions cover accuracy evolution, horizon analysis, model comparison, and data quality assessment.

The key insight is that models evaluated on revised data may appear more accurate than they will be in production. Vintage backtesting gives a realistic estimate of expected production performance.

## Exercises

1. **Vintage Data Creation**: Take a time series dataset and create synthetic vintage data with `create_vintage_data()` using different `revision_std` values (0.01, 0.05, 0.10). How does revision magnitude affect the gap between standard backtesting and vintage backtesting results?

2. **Vintage Selection Strategies**: Create a `VintageCV` with `vintage_selection="latest"` and another with `"exact"`. Compare the number of folds and the training data sizes. When would `"exact"` be preferred?

3. **Horizon Analysis**: Using at least two models, run vintage backtests with `assess="6 months"`. Use `plot_horizon_model_comparison()` to determine whether the best model changes at different forecast horizons. What model properties explain the differences?

4. **Drift Detection**: Generate vintage data with non-stationary revision patterns (increasing `revision_std` over time). Run backtests and use `analyze_vintage_drift()` and `detect_performance_degradation()` to detect the drift. How early can the methods detect the change?

5. **Full Pipeline**: Combine vintage backtesting with the model storytelling from Chapter 152. Run `fit_backtests()`, identify the best model, then create a `ModelStory` for it. Does the vintage-aware evaluation change which model you would recommend to stakeholders?
