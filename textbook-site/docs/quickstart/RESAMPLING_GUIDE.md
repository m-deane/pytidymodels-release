# Resampling Guide: Cross-Validation and Train/Test Splits

**Last Updated:** 2026-03-16
**Version:** py-tidymodels v1.1.0
**Status:** Production Ready (45+ resampling tests passing)
**Audience:** Intermediate users learning model evaluation
**Estimated Reading Time:** 30 minutes

---

## Table of Contents

1. [Overview](#overview)
2. [Why Resampling Matters](#why-resampling-matters)
3. [Train/Test Splits](#traintest-splits)
4. [Cross-Validation Fundamentals](#cross-validation-fundamentals)
5. [Standard Cross-Validation](#standard-cross-validation)
6. [Time Series Cross-Validation](#time-series-cross-validation)
7. [Group-Aware Cross-Validation](#group-aware-cross-validation)
8. [Choosing the Right Strategy](#choosing-the-right-strategy)
9. [Best Practices](#best-practices)
10. [Common Pitfalls](#common-pitfalls)
11. [Advanced Techniques](#advanced-techniques)
12. [Troubleshooting](#troubleshooting)

---

## Overview

**Resampling** is the process of creating multiple training/testing splits to evaluate model performance more reliably than a single train/test split.

### Key Resampling Methods in py-tidymodels

| Method | Use Case | Function |
|--------|----------|----------|
| Train/Test Split | Single evaluation | `initial_split()`, `initial_time_split()` |
| K-Fold CV | General ML | `vfold_cv()` |
| Group K-Fold CV | Grouped ML | `group_vfold_cv()` |
| Time Series CV | Forecasting | `time_series_cv()` |
| Nested CV (Time Series) | Grouped forecasting | `time_series_nested_cv()` |
| Global CV (Time Series) | Global models | `time_series_global_cv()` |
| Repeated CV | Reduce variance | `vfold_cv(repeats=3)` |

---

## Why Resampling Matters

### Problem: Single Split Can Be Misleading

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from sklearn.model_selection import train_test_split

# Single split
train, test = train_test_split(data, test_size=0.2, random_state=42)

# Model achieves 95% accuracy
# But is it truly 95% or just lucky split?
```

**Issues with single split:**
- High variance in performance estimates
- May select easy/hard test samples by chance
- Can't assess model stability
- Overfitting to test set if you tune based on it

### Solution: Multiple Splits via Cross-Validation

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_yardstick import metric_set, rmse, mae

# 5-fold cross-validation
folds = vfold_cv(data, v=5)

# Evaluate across all folds
results = fit_resamples(workflow, resamples=folds, metrics=metric_set(rmse, mae))

# Aggregate metrics (mean and std across folds)
metrics = results.collect_metrics()
print(metrics)
```

**Benefits:**
- More reliable performance estimates
- Can detect overfitting
- Assesses model stability
- Better hyperparameter selection

---

## Train/Test Splits

### Basic Train/Test Split

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import initial_split

# 80/20 split
split = initial_split(data, prop=0.8)

# Extract training and testing sets
train = split.training()
test = split.testing()

print(f"Train size: {len(train)}, Test size: {len(test)}")
```

### Stratified Split (Classification)

For classification, stratify by outcome to maintain class proportions:

```python title="Illustrative: NameError. NameError: name 'initial_split' is not defined"
split = initial_split(data, prop=0.75, strata='species')

train = split.training()
test = split.testing()

# Both train and test have same class proportions
print(train['species'].value_counts(normalize=True))
print(test['species'].value_counts(normalize=True))
```

### Time-Based Split

For time series, use chronological splits:

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import initial_time_split

# Split at specific time point
split = initial_time_split(data, prop=0.8)

train = split.training()  # Earlier 80%
test = split.testing()    # Later 20%
```

**Critical:** Always use chronological splits for time series (never random)!

#### NaN Target Handling

When your data has NaN values in the target column (common with trailing future rows or scattered gaps), use the `target` and `drop_na_target` parameters:

```python title="Illustrative: NameError. NameError: name 'initial_time_split' is not defined"
# Drop rows where target is NaN before splitting
split = initial_time_split(data, prop=0.8, target='demand', drop_na_target=True)

# Also works with time_series_cv and vfold_cv
folds = time_series_cv(data, date_column='date', initial='2 years',
                       assess='3 months', target='demand', drop_na_target=True)
```

These parameters are available on `initial_time_split()`, `time_series_cv()`, `time_series_nested_cv()`, `time_series_global_cv()`, and `vfold_cv()`.

---

## Cross-Validation Fundamentals

### What is Cross-Validation?

Cross-validation (CV) divides data into multiple training/testing **folds**, evaluating the model on each fold.

**5-Fold CV Example:**
```
Fold 1: [Test][Train][Train][Train][Train]
Fold 2: [Train][Test][Train][Train][Train]
Fold 3: [Train][Train][Test][Train][Train]
Fold 4: [Train][Train][Train][Test][Train]
Fold 5: [Train][Train][Train][Train][Test]
```

Each fold:
1. Train model on 4/5 of data
2. Test on remaining 1/5
3. Record performance metrics

Finally: Average metrics across all 5 folds.

### Metrics from Cross-Validation

```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
from py_tune import fit_resamples
from py_yardstick import metric_set, rmse, r_squared

results = fit_resamples(workflow, resamples=folds, metrics=metric_set(rmse, r_squared))

# Collect aggregated metrics
metrics = results.collect_metrics()
print(metrics)
```

**Output:**
```
  metric      mean       std
0   rmse  12.45     1.23      # Mean RMSE across folds ± std
1   r_squared  0.85  0.03
```

**Interpretation:**
- **mean:** Average performance across folds
- **std:** Stability of performance (lower = more stable)

---

## Standard Cross-Validation

### V-Fold Cross-Validation

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import vfold_cv

# 10-fold CV
folds = vfold_cv(data, v=10)

# 5-fold CV (common default)
folds = vfold_cv(data, v=5)

# Leave-one-out CV (v = n_samples)
folds = vfold_cv(data, v=len(data))  # Expensive!
```

**Typical values:**
- **v=5:** Faster, higher bias
- **v=10:** Good balance (most common)
- **v=20:** Lower bias, slower
- **v=n:** Leave-one-out, very expensive

### Stratified V-Fold CV

For classification with imbalanced classes:

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=10, strata='outcome')

# Ensures each fold has similar class proportions
```

### Repeated V-Fold CV

Reduce variance by repeating CV multiple times:

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# 5-fold CV repeated 3 times = 15 total fits
folds = vfold_cv(data, v=5, repeats=3)

results = fit_resamples(workflow, resamples=folds, metrics=metrics)

# Metrics averaged across 15 evaluations
metrics = results.collect_metrics()
```

**When to use:**
- Small datasets (high variance in single CV)
- Critical applications (need precise estimates)
- Hyperparameter tuning (reduce noise)

**Trade-off:** 3x computational cost for lower variance.

### Complete Example

```python
from py_rsample import vfold_cv
from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg
from py_tune import fit_resamples
from py_yardstick import metric_set, rmse, mae, r_squared
import pandas as pd

# Sample data
data = pd.DataFrame({
    'x1': range(100),
    'x2': range(100, 200),
    'y': [i * 2 + 5 for i in range(100)]
})

# Define workflow
rec = recipe().step_normalize()
wf = workflow().add_recipe(rec).add_model(linear_reg())

# 10-fold CV
folds = vfold_cv(data, v=10)

# Evaluate
results = fit_resamples(
    wf,
    resamples=folds,
    metrics=metric_set(rmse, mae, r_squared)
)

# View results
print(results.collect_metrics())
```

---

## Time Series Cross-Validation

### Why Time Series CV is Different

**Standard CV (WRONG for time series):**
```
Fold 1: [Test][Train][Train][Train][Train]
         ^^^^^ Uses future data to predict past!
```

**Time Series CV (CORRECT):**
```
Fold 1: [Train      ][Test]
Fold 2: [Train           ][Test]
Fold 3: [Train                ][Test]
         Always predict future from past!
```

### Rolling Window CV

Each fold uses fixed-size training window:

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import time_series_cv

folds = time_series_cv(
    data,
    date_column='date',
    initial='2 years',      # First training window: 2 years
    assess='3 months',      # Test window size: 3 months
    skip='1 month',         # Skip 1 month between folds
    cumulative=False        # Rolling window (not expanding)
)
```

**Example splits:**
```
Fold 1: Train [2020-01 to 2021-12], Test [2022-01 to 2022-03]
Fold 2: Train [2020-02 to 2022-01], Test [2022-02 to 2022-04]
Fold 3: Train [2020-03 to 2022-02], Test [2022-03 to 2022-05]
```

### Expanding Window CV

Training window grows with each fold:

```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(
    data,
    date_column='date',
    initial='2 years',
    assess='3 months',
    skip='1 month',
    cumulative=True         # Expanding window
)
```

**Example splits:**
```
Fold 1: Train [2020-01 to 2021-12], Test [2022-01 to 2022-03]
Fold 2: Train [2020-01 to 2022-01], Test [2022-02 to 2022-04]  # Train grows!
Fold 3: Train [2020-01 to 2022-02], Test [2022-03 to 2022-05]  # Train grows!
```

**When to use:**
- **Rolling:** Recent data most relevant (concept drift)
- **Expanding:** More training data improves model

### Period Parsing

Supports human-readable period strings:

```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(
    data,
    date_column='date',
    initial='18 months',
    assess='6 weeks',
    skip='2 weeks'
)

# Also supports:
# '2 years', '3 days', '4 hours', '5 quarters'
```

### Complete Example

```python title="Illustrative: ValueError. ValueError: All arrays must be of the same length"
from py_rsample import time_series_cv
from py_workflows import workflow
from py_parsnip import prophet_reg
from py_tune import fit_resamples
from py_yardstick import metric_set, rmse, mae
import pandas as pd

# Time series data
data = pd.DataFrame({
    'date': pd.date_range('2020-01-01', periods=730, freq='D'),
    'sales': [...],  # 730 daily sales values
    'temperature': [...]  # 730 temperature values
})

# Prophet workflow
wf = workflow().add_formula('sales ~ date + temperature').add_model(prophet_reg())

# Time series CV
folds = time_series_cv(
    data,
    date_column='date',
    initial='1 year',
    assess='1 month',
    skip='1 week',
    cumulative=False
)

# Evaluate
results = fit_resamples(wf, resamples=folds, metrics=metric_set(rmse, mae))

# Results
print(results.collect_metrics())
```

---

## Group-Aware Cross-Validation

For panel/grouped time series (e.g., sales across multiple stores):

### Nested CV (Per-Group Models)

Each group gets independent CV splits:

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_rsample import time_series_nested_cv

# Create per-group CV folds
cv_folds = time_series_nested_cv(
    train_data,
    group_col='store_id',
    date_column='date',
    initial='18 months',
    assess='3 months',
    skip='2 months',
    cumulative=False
)

# Returns dict: {'Store_A': cv_A, 'Store_B': cv_B, ...}
print(f"Groups: {list(cv_folds.keys())}")
```

**Use with WorkflowSet:**
```python title="Illustrative: NameError. NameError: name 'cv_folds' is not defined"
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest
from py_yardstick import metric_set, rmse, mae

# Define multiple workflows
models = [linear_reg(), rand_forest(trees=100).set_mode('regression')]
formulas = ['sales ~ price + temperature']

wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Evaluate all workflows on all groups with CV
results = wf_set.fit_nested_resamples(
    resamples=cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae)
)

# Metrics per group
metrics_by_group = results.collect_metrics(by_group=True, summarize=True)

# Overall ranking
ranked = results.rank_results('rmse', by_group=False, n=5)
```

### Global CV (Global Models)

All groups share same CV splits:

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_rsample import time_series_global_cv

# Create global CV folds (same for all groups)
cv_folds = time_series_global_cv(
    train_data,
    group_col='store_id',
    date_column='date',
    initial='18 months',
    assess='3 months',
    skip='2 months',
    cumulative=False
)

# Returns dict: {'Store_A': cv_global, 'Store_B': cv_global, ...}
# All values point to SAME TimeSeriesCV object

# Use with WorkflowSet
results = wf_set.fit_global_resamples(
    data=train_data,
    resamples=cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae)
)
```

**Difference:**
- **Nested CV:** Different splits per group (for per-group models)
- **Global CV:** Same splits for all groups (for global models)

### Performance Tip: `pre_prep_recipes` in `fit_nested_resamples`

`WorkflowSet.fit_nested_resamples(resamples, group_col, metrics=None, n_jobs=None, flatten_folds=False, pre_prep_recipes=False, ...)` takes `pre_prep_recipes` (checked with `inspect.signature` against the installed library). When it is `True`, each fold's recipe is prepped up front in the parent process, on that fold's own training rows with its `FoldContext` (nothing is shared across folds, so there is no later-fold leakage); the workers then skip prep. It only affects workflows with `Recipe` preprocessors and takes effect only with `flatten_folds=True`. The default is `False`.

```python title="Not executed: needs a fitted WorkflowSet and per-group resamples (wf_set, cv_folds)"
results = wf_set.fit_nested_resamples(
    resamples=cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae),
    flatten_folds=True,
    pre_prep_recipes=True,   # prep each fold's recipe once, in the parent process
)
```

`fit_global_resamples(data, resamples, group_col, metrics=None, n_jobs=None, verbose=False, show_progress=False, suppress_warnings=False)` has no `pre_prep_recipes` argument.

**When to use `pre_prep_recipes=True`:**
- Many workers fitting the same recipe on the same fold (prep happens once per fold, not once per worker task)
- Recipes whose prep is expensive relative to the model fit

---

## Choosing the Right Strategy

### Decision Tree

```
Is your data time series?
├─ YES
│  ├─ Multiple groups (stores, regions)?
│  │  ├─ YES → Per-group models?
│  │  │  ├─ YES → time_series_nested_cv()
│  │  │  └─ NO (global model) → time_series_global_cv()
│  │  └─ NO (single entity) → time_series_cv()
│  └─ Need simple split? → initial_time_split()
│
└─ NO (general ML)
   ├─ Classification with imbalanced classes?
   │  ├─ YES → vfold_cv(strata='outcome')
   │  └─ NO → vfold_cv()
   ├─ Small dataset (need low variance)?
   │  └─ YES → vfold_cv(repeats=3)
   └─ Need simple split? → initial_split()
```

### Guidelines

**Use initial_split() / initial_time_split() when:**
- Quick model assessment
- Final model evaluation after tuning
- Large datasets where CV is too expensive

**Use vfold_cv() when:**
- General ML (not time series)
- Want reliable performance estimates
- Hyperparameter tuning
- Model comparison

**Use time_series_cv() when:**
- Single time series forecasting
- Need to respect temporal ordering
- Hyperparameter tuning for forecasting models

**Use time_series_nested_cv() when:**
- Multiple time series (grouped/panel data)
- Fitting separate model per group
- Each group has different patterns

**Use time_series_global_cv() when:**
- Multiple time series (grouped/panel data)
- Fitting single global model
- Groups share similar patterns

---

## Best Practices

### Practice 1: Never Use Random Splits for Time Series

**Wrong:**
```python title="Illustrative: NameError. NameError: name 'initial_split' is not defined"
# NEVER do this for time series!
split = initial_split(time_series_data, prop=0.8)  # Random!
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'initial_time_split' is not defined"
split = initial_time_split(time_series_data, prop=0.8)  # Chronological
```

### Practice 2: Use Enough Folds

**Too few (high variance):**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=2)  # Only 2 folds
```

**Good:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=10)  # 10 folds (common)
```

**Rule of thumb:** v=10 for most datasets, v=5 for very large datasets.

### Practice 3: Match Assessment Period to Forecast Horizon

For forecasting, assessment period should match your actual forecast needs:

```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
# If you need 3-month forecasts:
folds = time_series_cv(
    data,
    date_column='date',
    initial='2 years',
    assess='3 months',  # Match your forecast horizon!
    skip='1 month'
)
```

### Practice 4: Use Sufficient Training Data

**Too little training:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, initial='1 month', assess='1 week', date_column='date')
# Only 1 month of training data!
```

**Better:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, initial='2 years', assess='3 months', date_column='date')
# 2 years of training data
```

**Rule of thumb:** At least 10-20x more training than assessment.

### Practice 5: Don't Overfit to CV Results

**Wrong:**
```python
# Tuning hyperparameters to maximize CV performance
# Then reporting CV performance as final result
# This overfits to CV splits!
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'tune_results' is not defined"
# 1. Use CV to select best hyperparameters
best_params = tune_results.select_best('rmse')

# 2. Fit on full training data
final_wf = finalize_workflow(wf, best_params)
final_fit = final_wf.fit(train)

# 3. Evaluate on held-out test set (never used in CV!)
evaluated = final_fit.evaluate(test)
```

### Practice 6: Stratify Imbalanced Classification

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check class balance
print(data['outcome'].value_counts())
# Class A: 900, Class B: 100 (imbalanced!)

# Use stratified CV
folds = vfold_cv(data, v=10, strata='outcome')
# Each fold has 90% Class A, 10% Class B
```

### Practice 7: Use Repeats for Critical Decisions

When model selection is critical:

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# 10-fold CV repeated 5 times = 50 evaluations
folds = vfold_cv(data, v=10, repeats=5)

results = fit_resamples(wf, resamples=folds, metrics=metrics)

# More reliable estimates (lower variance)
metrics = results.collect_metrics()
```

---

## Common Pitfalls

### Pitfall 1: Using Standard CV for Time Series

**Wrong:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Random splits for time series
folds = vfold_cv(time_series_data, v=5)
# Uses future to predict past!
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(time_series_data, date_column='date', initial='2 years', assess='3 months')
```

### Pitfall 2: Too Few Folds

**Wrong:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=2)  # High variance
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=10)  # Lower variance
```

### Pitfall 3: Reporting CV Performance as Final

**Wrong:**
```python title="Illustrative: NameError. NameError: name 'fit_resamples' is not defined"
cv_results = fit_resamples(wf, folds, metrics)
cv_metrics = cv_results.collect_metrics()

print(f"Final RMSE: {cv_metrics.iloc[0]['mean']}")  # ❌ This is CV performance!
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'fit_resamples' is not defined"
# CV for model selection
cv_results = fit_resamples(wf, folds, metrics)

# Fit on full train
final_fit = wf.fit(train)

# Evaluate on test
evaluated = final_fit.evaluate(test)
outputs, coeffs, stats = evaluated.extract_outputs()

# Report test performance
print(f"Final RMSE: {stats[stats['split']=='test']['rmse'].values[0]}")
```

### Pitfall 4: Insufficient Training Data

**Wrong:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, initial='1 week', assess='1 day', date_column='date')
# Only 7 days of training!
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, initial='6 months', assess='1 week', date_column='date')
# 26 weeks of training
```

### Pitfall 5: Ignoring Data Leakage

**Wrong:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Normalize before CV
data_normalized = (data - data.mean()) / data.std()  # Uses ALL data!
folds = vfold_cv(data_normalized, v=5)
# Test folds contaminated by training statistics
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Normalize INSIDE CV (via recipe)
rec = recipe().step_normalize()
wf = workflow().add_recipe(rec).add_model(linear_reg())

folds = vfold_cv(data, v=5)
results = fit_resamples(wf, folds, metrics)
# Each fold normalizes independently
```

### Pitfall 6: Not Accounting for Group Structure

**Wrong:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Panel data: multiple time series per store
folds = vfold_cv(panel_data, v=5)
# May split same store across train/test!
```

**Correct:**
```python title="Illustrative: NameError. NameError: name 'time_series_nested_cv' is not defined"
# Use group-aware CV
cv_folds = time_series_nested_cv(
    panel_data,
    group_col='store_id',
    date_column='date',
    initial='1 year',
    assess='1 month'
)
```

### Pitfall 7: Overfitting to CV Results

**Wrong:**
```python
# Try 100 different hyperparameter configs
# Report best CV score
# This overfits to CV splits!
```

**Correct:**
```python
# Use nested CV or separate validation set
# Or: Use CV for selection, test set for final evaluation
```

---

## Advanced Techniques

### Technique 1: Nested Cross-Validation

For hyperparameter tuning AND performance estimation, the tuning has to be
repeated inside every outer fold. Calling `tune_grid()` once on the outer folds
is **not** nested CV: it is single-level CV, and the best configuration's mean
score from it is optimistically biased, because the same folds both chose the
configuration and scored it. `tune_grid()` does not build inner resamples for
you; build them from each outer analysis set yourself:

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_rsample import vfold_cv
from py_tune import finalize_workflow, tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, rmse

spec = rand_forest(trees=tune("trees"), min_n=tune("min_n")).set_mode("regression")
wf = workflow().add_formula("y ~ .").add_model(spec)
grid = pd.DataFrame({"trees": [50, 100, 200, 50], "min_n": [2, 5, 10, 20]})
metrics = metric_set(rmse)

# Outer CV: performance estimation only
outer_folds = vfold_cv(data, v=5, seed=1)

outer_scores = []
for i, outer_split in enumerate(outer_folds):
    # Inner CV: built from the outer ANALYSIS set only, used for selection
    inner_folds = vfold_cv(outer_split.analysis(), v=5, seed=100 + i)
    inner_results = tune_grid(wf, resamples=inner_folds, grid=grid, metrics=metrics)
    best = inner_results.select_best("rmse", maximize=False)

    # Refit the winner on the outer analysis set, score the untouched assessment set
    final_fit = finalize_workflow(wf, best).fit(outer_split.analysis())
    assess = outer_split.assessment()
    preds = final_fit.predict(assess)
    score = rmse(assess["y"].reset_index(drop=True), preds[".pred"].reset_index(drop=True))
    outer_scores.append({"fold": i + 1, **best, "rmse": score["value"].iloc[0]})

outer_scores = pd.DataFrame(outer_scores)
print(outer_scores)  # the selected parameters can differ between outer folds
print(outer_scores["rmse"].mean(), outer_scores["rmse"].std() / np.sqrt(len(outer_scores)))
```

The mean (and standard error) of the outer-fold scores estimates how well the
whole procedure, tuning included, performs on new data. It does not describe
one fixed configuration: to get the model you deploy, tune once more on all of
`data` and fit the winner. For time series, build both levels with
`time_series_cv()` (`initial=`, `assess=`, `slice_limit=`) so every inner
assessment window stays inside its outer analysis window.

### Technique 2: Time Series with Gaps

Handle missing time periods:

```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
# Data with gaps
data = pd.DataFrame({
    'date': pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-05', '2020-01-06']),  # Missing Jan 3-4
    'sales': [100, 105, 110, 115]
})

# time_series_cv handles gaps automatically
folds = time_series_cv(
    data,
    date_column='date',
    initial='2 days',
    assess='1 day'
)
# Works correctly despite gaps
```

### Technique 3: Custom Resampling Strategies

Create custom folds for specific needs:

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import Split, RSplit

# Manual fold creation
custom_folds = []

# Fold 1: Train on Jan, test on Feb
train_idx_1 = data[data['month'] == 'Jan'].index
test_idx_1 = data[data['month'] == 'Feb'].index
custom_folds.append(RSplit(Split(data, train_idx_1, test_idx_1, id='Fold01')))

# Fold 2: Train on Feb, test on Mar
train_idx_2 = data[data['month'] == 'Feb'].index
test_idx_2 = data[data['month'] == 'Mar'].index
custom_folds.append(RSplit(Split(data, train_idx_2, test_idx_2, id='Fold02')))

# Use custom folds
results = fit_resamples(wf, resamples=custom_folds, metrics=metrics)
```

### Technique 4: Monte Carlo CV

Repeated random subsampling:

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Similar to repeated CV but with random sampling
folds = vfold_cv(data, v=10, repeats=10)  # 100 evaluations

# Or use bootstrap (with replacement)
from py_rsample import Split, RSplit
import numpy as np
boot = RSplit(
    Split(data, np.array([0, 0, 1]), np.array([2]), id="Boot01"),
    split_args={"kind": "boot_split"},
)

results = fit_resamples(wf, resamples=[boot], metrics=metrics)
```

### Technique 5: Blocking for Correlated Data

For spatial or temporal correlation:

```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
# Block time series into chunks
# Ensure autocorrelation doesn't inflate performance

folds = time_series_cv(
    data,
    date_column='date',
    initial='6 months',
    assess='1 month',
    skip='2 weeks'  # Skip reduces correlation between train/test
)
```

---

## Troubleshooting

### Issue 1: "Not enough data for resampling"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, initial='5 years', assess='1 year', date_column='date')
# Error: Not enough data
```

**Cause:** Dataset too small for specified periods.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check data size
print(f"Date range: {data['date'].min()} to {data['date'].max()}")

# Reduce periods
folds = time_series_cv(data, initial='1 year', assess='3 months', date_column='date')
```

### Issue 2: "No folds created"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, initial='2 years', assess='1 year', skip='5 years', date_column='date')
# No folds returned
```

**Cause:** Skip period too large.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
# Reduce skip
folds = time_series_cv(data, initial='2 years', assess='1 year', skip='1 month', date_column='date')
```

### Issue 3: CV Results Worse Than Train/Test

**Symptom:**
```python
# Train/test: RMSE = 10
# CV: RMSE = 20 (much worse!)
```

**Cause:** May indicate overfitting or lucky train/test split.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# CV is more reliable! Trust it over single split.
# Investigate overfitting:
from py_workflowsets import WorkflowSet

# Compare train vs CV performance
train_results = wf_set.fit_nested(train, group_col='group')
_, _, train_stats = train_results.extract_outputs()

cv_results = wf_set.fit_nested_resamples(cv_folds, group_col='group', metrics=metrics)

comparison = cv_results.compare_train_cv(train_stats)
print(comparison[['workflow', 'rmse_train', 'rmse_cv', 'rmse_overfit_ratio']])
```

### Issue 4: CV Takes Too Long

**Symptom:**
```python
# 10-fold CV with 100 hyperparameter configs = 1000 fits
# Takes hours...
```

**Solution:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Option 1: Reduce folds
folds = vfold_cv(data, v=5)  # Instead of v=10

# Option 2: Reduce grid size
grid = grid_regular(params, levels=3)  # Instead of levels=5

# Option 3: Use random search
grid = grid_random(params, size=20)  # Only 20 configs

# Option 4: Parallel processing (loky backend)
results = tune_grid(wf, folds, grid=grid, n_jobs=-1)  # Use all CPU cores
# Warning: avoid n_jobs=-1 with 120+ groups (can OOM); use n_jobs=-2 instead
```

### Issue 5: Imbalanced Folds

**Symptom:**
```python
# Some folds have all Class A, others all Class B
```

**Cause:** Not using stratification.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=10, strata='outcome')
```

### Issue 6: Date Column Not Recognized

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, date_column='date', initial='1 year', assess='1 month')
# Error: date column not datetime
```

**Cause:** Date column not parsed as datetime.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
# Convert to datetime
data['date'] = pd.to_datetime(data['date'])

# Then create folds
folds = time_series_cv(data, date_column='date', initial='1 year', assess='1 month')
```

---

## Summary

You've learned:

✓ **Why resampling matters** - More reliable than single splits
✓ **Train/test splits** - Simple evaluation with initial_split() and initial_time_split()
✓ **CV fundamentals** - Multiple folds for robust estimates
✓ **Standard CV** - vfold_cv() for general ML
✓ **Time series CV** - time_series_cv() with rolling/expanding windows
✓ **Group-aware CV** - time_series_nested_cv() and time_series_global_cv()
✓ **Choosing strategies** - Decision tree for method selection
✓ **Best practices** - 7 guidelines for effective resampling
✓ **Common pitfalls** - 7 mistakes to avoid
✓ **Advanced techniques** - Nested CV, custom folds, blocking
✓ **Troubleshooting** - 6 common issues with solutions

**Next Guide:** TROUBLESHOOTING_GUIDE.md - Common issues and solutions across all components

---

**Resampling Statistics:**
- **Tests Passing:** 45+ resampling tests (time series CV, vfold CV, splits)
- **Methods Available:** 7 resampling strategies (initial_split, initial_time_split, vfold_cv, group_vfold_cv, time_series_cv, time_series_nested_cv, time_series_global_cv)
- **Time Series Support:** Full chronological CV with period parsing
- **Group-Aware CV:** Per-group and global strategies
- **NaN Target Handling:** All split functions accept `drop_na_target=True`

**Code References:**
- Train/test splits: `py_rsample/initial_split.py`
- Time series CV: `py_rsample/time_series_cv.py`
- V-fold CV: `py_rsample/vfold_cv.py`
- Split classes: `py_rsample/split.py`
- Group-aware CV: `py_rsample/time_series_cv.py:time_series_nested_cv(), time_series_global_cv()`
- Tests: `tests/test_rsample/` (45+ tests)

**Related Guides:**
- GETTING_STARTED_GUIDE.md - Basic CV examples
- COMPLETE_TUNING_REFERENCE.md - Using CV for hyperparameter tuning
- COMPLETE_PANEL_GROUPED_GUIDE.md - Group-aware CV deep dive
- FORECASTING_GROUPED_ANALYSIS.md - Time series forecasting strategies
- TROUBLESHOOTING_GUIDE.md - Debugging resampling issues
