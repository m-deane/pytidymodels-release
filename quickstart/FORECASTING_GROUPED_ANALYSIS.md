# Grouped Time Series Forecasting Guide

**py-tidymodels Panel Time Series Modeling**

*Last Updated: 2026-03-16 | Library Version: v1.1.0 — 1169 test files, 78 model specs, 99 engines, 184 recipe step methods*

Complete guide for forecasting panel/grouped time series data with per-group models, WorkflowSet comparison, and CV-based model selection.

---

## Table of Contents

1. [Overview](#overview)
2. [Panel Time Series Concepts](#panel-time-series-concepts)
3. [Data Preparation](#data-preparation)
4. [Modeling Approaches](#modeling-approaches)
5. [WorkflowSet Multi-Model Comparison](#workflowset-multi-model-comparison)
6. [Group-Aware Cross-Validation](#group-aware-cross-validation)
7. [Overfitting Detection](#overfitting-detection)
8. [Heterogeneous Pattern Detection](#heterogeneous-pattern-detection)
9. [Per-Group Preprocessing](#per-group-preprocessing)
10. [Complete Workflows](#complete-workflows)
11. [Hierarchical Reconciliation](#hierarchical-reconciliation)
12. [Best Practices](#best-practices)
13. [Common Patterns](#common-patterns)
14. [Troubleshooting](#troubleshooting)

---

## Overview

Panel time series forecasting involves predicting time-dependent outcomes for multiple entities (groups):
- **Retail**: Sales forecasts for multiple stores
- **Manufacturing**: Production forecasts for multiple facilities
- **Energy**: Demand forecasts for multiple regions
- **Finance**: Revenue forecasts for multiple products

**Key Challenges:**
- Different groups may have different patterns
- Groups may share common trends but different levels
- Need to balance per-group specificity vs pooled learning

**py-tidymodels Solutions:**
- Nested modeling: Fit separate models per group
- Global modeling: Fit single model with group as feature
- WorkflowSet: Compare multiple models across all groups
- Group-aware CV: Evaluate models with proper time series splits
- Overfitting detection: Compare training vs CV performance

![Panel choice: fit_nested() one ModelFit per group vs fit_global() with group as a feature. Undersized nested groups are skipped unless allow_pooled_fallback=True.](../textbook/textbook/images/quickstart/qs_nested_vs_global.png)

![WorkflowFit.forecast(horizon=N) invents the next N dates. Then conformal_predict or NestedWorkflowFit.reconcile (HierarchySpec levels=, not group_col=).](../textbook/textbook/images/quickstart/qs_forecast_horizon.png)

![Style A: standard mold / forge path for tabular specs versus raw-path fit_raw / predict_raw. hasattr(engine, 'fit_raw') dispatches.](../textbook/textbook/images/style-a/sa_ch21_dual_path.png)

---

## Panel Time Series Concepts

### What is Panel Data?

**Panel data** = Multiple entities observed over time

**Structure:**
```python
import pandas as pd

panel_data = pd.DataFrame({
    'date': ['2020-01', '2020-02', '2020-01', '2020-02'],
    'store_id': ['A', 'A', 'B', 'B'],
    'sales': [100, 105, 80, 85],
    'price': [10.0, 9.5, 11.0, 10.5]
})

# Key features:
# - Multiple groups (store_id: A, B)
# - Time dimension (date)
# - Repeated measurements (sales for each store over time)
```

### Balanced vs Unbalanced Panels

**Balanced Panel:**
- All groups have same time periods
- No missing observations
- Example: All stores have data from 2020-01 to 2023-12

**Unbalanced Panel:**
- Groups have different time periods
- Some missing observations
- Example: Store A has 2020-01 to 2023-12, Store B has 2021-06 to 2023-12

**py-tidymodels handles both** but works best with balanced panels.

### Time Series Properties

Panel data inherits time series properties:
- **Trend**: Long-term increase/decrease
- **Seasonality**: Repeating patterns (monthly, quarterly)
- **Autocorrelation**: Current values depend on past values

**Group-specific properties:**
- **Heterogeneous trends**: Different growth rates per group
- **Heterogeneous seasonality**: Different seasonal patterns per group
- **Cross-group correlation**: Groups may influence each other

---

## Data Preparation

### Required Structure

```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
# Minimum requirements for panel time series
data = pd.DataFrame({
    'date': pd.date_range('2020-01-01', periods=1000, freq='D'),
    'group_id': ['A'] * 500 + ['B'] * 500,  # Group identifier
    'target': [...],  # What you're forecasting
    'feature1': [...],  # Predictors
    'feature2': [...]
})

# Requirements:
# 1. Date column (datetime type)
# 2. Group column (categorical or string)
# 3. Target column (numeric)
# 4. Feature columns (numeric or categorical)
```

### Train/Test Split

**Important:** Split by time, not randomly!

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import initial_time_split

# Time-based split (preserves temporal order)
split = initial_time_split(data, prop=0.8)
train_data = split.training()
test_data = split.testing()

# train_data: 2020-01-01 to 2023-09-30 (80%)
# test_data: 2023-10-01 to 2024-12-31 (20%)

# All groups in both train and test (balanced)
```

**Why not random split?**
- Time series has temporal dependence
- Random split = data leakage (future→past)
- Test set must be chronologically after training set

### Data Quality Checks

```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
# Check for missing dates
all_dates = pd.date_range(data['date'].min(), data['date'].max(), freq='D')
missing_dates = set(all_dates) - set(data['date'].unique())
print(f"Missing dates: {len(missing_dates)}")

# Check balance across groups
group_counts = data.groupby('group_id')['date'].nunique()
print("Observations per group:")
print(group_counts)

# Check for missing values
print("\nMissing values:")
print(data.isnull().sum())

# Check date frequency
date_diffs = data.sort_values('date')['date'].diff()
most_common_freq = date_diffs.value_counts().iloc[0]
print(f"\nMost common frequency: {most_common_freq}")
```

---

## Modeling Approaches

### Overview

Two main approaches for panel time series:
1. **Nested (Per-Group)**: Fit separate model for each group
2. **Global**: Fit single model with group as feature

### Nested Approach

**When to use:**
- Groups have fundamentally different patterns
- Sufficient data per group (50+ observations)
- Need interpretable group-specific models

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import linear_reg
from py_workflows import workflow

# Create workflow
wf = workflow().add_formula("sales ~ price + temperature").add_model(linear_reg())

# Fit nested models (one per store)
nested_fit = wf.fit_nested(train_data, group_col='store_id')

# Predict (automatically routes to correct group model)
predictions = nested_fit.predict(test_data)

# Evaluate
nested_fit = nested_fit.evaluate(test_data)
outputs, coeffs, stats = nested_fit.extract_outputs()

# Compare metrics across groups
test_rmse = stats[
    (stats['metric'] == 'rmse') &
    (stats['split'] == 'test')
][['store_id', 'value']].sort_values('value')

print("RMSE by store:")
print(test_rmse)
```

**Output Structure:**
```
# outputs DataFrame (one row per store-date)
   store_id  date        actuals  fitted   forecast  residuals  split
0  A         2020-01-01  100      98.5     98.5      1.5        train
1  A         2020-01-02  105      104.2    104.2     0.8        train
2  B         2020-01-01  80       81.3     81.3      -1.3       train

# coeffs DataFrame (one row per store-coefficient)
   store_id  variable     coefficient  std_error  p_value
0  A         Intercept    50.2         2.1        0.000
1  A         price        -2.5         0.3        0.001
2  B         Intercept    45.8         1.9        0.000
3  B         price        -3.1         0.4        0.000

# stats DataFrame (one row per store-metric-split)
   store_id  metric  split  value
0  A         rmse    train  2.3
1  A         rmse    test   2.8
2  B         rmse    train  1.9
3  B         rmse    test   2.1
```

### Global Approach

**When to use:**
- Groups share similar patterns with different levels
- Limited data per group (< 50 observations)
- Want to leverage cross-group information

**Example:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
# Same workflow
wf = workflow().add_formula("sales ~ price + temperature").add_model(linear_reg())

# Fit global model (group as feature)
global_fit = wf.fit_global(train_data, group_col='store_id')

# Predict
predictions = global_fit.predict(test_data)

# Evaluate
global_fit = global_fit.evaluate(test_data)
outputs, coeffs, stats = global_fit.extract_outputs()

# Coefficients include store effects
print(coeffs[['variable', 'coefficient']])
#   variable            coefficient
# 0 Intercept           50.0
# 1 price               -2.8
# 2 temperature         0.5
# 3 store_id_B          -5.2  # Store B offset
# 4 store_id_C          -3.1  # Store C offset
```

**How it works:**
- Group column one-hot encoded (dummy variables)
- Each group gets its own intercept adjustment
- Slopes (price, temperature) shared across groups

### Comparison

| Aspect | Nested | Global |
|--------|--------|--------|
| **Models fit** | N models (one per group) | 1 model (all groups) |
| **Parameters** | N × P parameters | P + (N-1) parameters |
| **Data per model** | Group data only | All data |
| **Group specificity** | High (separate everything) | Medium (separate intercepts) |
| **Pooling** | None | Full (shared slopes) |
| **Overfitting risk** | Higher (less data) | Lower (more data) |
| **Complexity** | Higher | Lower |

---

## WorkflowSet Multi-Model Comparison

**NEW (2025-11-11):** Compare multiple workflows across all groups simultaneously.

### Overview

WorkflowSet enables:
- Test multiple models on all groups with one method call
- Compare performance per group or overall
- Identify heterogeneous patterns (groups prefer different models)
- Select best model based on robust CV performance

### Basic Workflow

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest, prophet_reg
from py_yardstick import metric_set, rmse, mae, r_squared

# Define multiple preprocessing strategies
formulas = [
    'sales ~ price + temperature',
    'sales ~ price + temperature + day_of_week',
    'sales ~ price + temperature + day_of_week + I(price*temperature)'
]

# Define multiple models
models = [
    linear_reg(),
    rand_forest(trees=100, min_n=5).set_mode('regression'),
    prophet_reg()  # Time series model
]

# Create all combinations (3 formulas × 3 models = 9 workflows)
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Fit ALL workflows on ALL groups
# Example: 9 workflows × 10 stores = 90 models
results = wf_set.fit_nested(train_data, group_col='store_id')

# Rank workflows by performance
ranked = results.rank_results('rmse', by_group=False, split='test', n=5)
print("Top 5 Workflows Overall:")
print(ranked[['wflow_id', 'rmse_mean', 'rmse_std']])

# Find best workflow per group
best_by_group = results.extract_best_workflow('rmse', by_group=True, split='test')
print("\nBest Workflow Per Group:")
print(best_by_group[['group', 'wflow_id', 'rmse']])

# Check for heterogeneous patterns
unique_workflows = best_by_group['wflow_id'].nunique()
if unique_workflows > 1:
    print(f"\n⚠ Heterogeneous patterns: {unique_workflows} different workflows preferred")
else:
    print("\n✓ Homogeneous patterns: all groups prefer same workflow")
```

### Methods on WorkflowSetNestedResults

**1. collect_metrics()** - Get metrics per group or averaged

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Per-group metrics
metrics_by_group = results.collect_metrics(by_group=True, split='test')

# Overall average
metrics_avg = results.collect_metrics(by_group=False, split='test')
```

**2. rank_results()** - Rank workflows by performance

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Overall ranking
ranked = results.rank_results('rmse', by_group=False, n=5)

# Per-group ranking
ranked_by_group = results.rank_results('rmse', by_group=True, n=3)
```

**3. extract_best_workflow()** - Get best workflow ID(s)

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Overall best
best_wf_id = results.extract_best_workflow('rmse', by_group=False)

# Best per group
best_by_group = results.extract_best_workflow('rmse', by_group=True)
```

**4. collect_outputs()** - Get all predictions/actuals

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
outputs_df = results.collect_outputs()
# Includes: workflow, group, actuals, fitted, forecast, residuals, split
```

**5. autoplot()** - Visualize comparison

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Average performance with error bars
fig = results.autoplot('rmse', by_group=False, top_n=10)
fig.show()

# Per-group subplots
fig = results.autoplot('rmse', by_group=True, top_n=5)
fig.show()
```

---

## Group-Aware Cross-Validation

**NEW (2025-11-12):** Time series CV functions for grouped data.

### Overview

Proper cross-validation for panel data requires:
- **Time-respecting splits** (no future→past leakage)
- **Per-group evaluation** (each group evaluated independently)
- **Consistent fold structure** (all groups use same or independent folds)

### time_series_nested_cv()

Create separate CV splits for each group.

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_rsample import time_series_nested_cv

# Create per-group CV splits
cv_folds = time_series_nested_cv(
    data=train_data,
    group_col='store_id',
    date_column='date',
    initial='18 months',  # Initial training window
    assess='3 months',    # Assessment window
    skip='2 months',      # Skip between folds
    cumulative=True       # Expanding window
)

# Returns dict mapping group names → TimeSeriesCV objects
# {'Store_A': cv_a, 'Store_B': cv_b, ...}
# Each group has independent CV splits based on that group's dates
```

**Use with WorkflowSet:**

```python title="Illustrative: NameError. NameError: name 'formulas' is not defined"
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

# Create workflow set
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Evaluate all workflows with per-group CV
cv_results = wf_set.fit_nested_resamples(
    resamples=cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae),
    verbose=True  # Shows: Workflow 1/9, Group 1/10, Folds
)

# Collect CV metrics
cv_metrics = cv_results.collect_metrics(by_group=False, summarize=True)
print("CV Performance (averaged across groups):")
print(cv_metrics[['workflow', 'rmse_mean', 'rmse_std']])
```

### time_series_global_cv()

Create shared CV splits for all groups (global modeling).

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_rsample import time_series_global_cv

# Create global CV splits
cv_folds = time_series_global_cv(
    data=train_data,
    group_col='store_id',
    date_column='date',
    initial='18 months',
    assess='3 months',
    cumulative=True
)

# Returns dict mapping group names → SAME TimeSeriesCV object
# All groups share identical CV splits (same dates)

# Use with global modeling
cv_results = wf_set.fit_global_resamples(
    data=train_data,
    resamples=cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae)
)
```

### Comparison

| Aspect | time_series_nested_cv | time_series_global_cv |
|--------|----------------------|----------------------|
| **CV splits** | Per-group (independent) | Shared (all groups same) |
| **Folds per group** | Varies by group's dates | Same for all groups |
| **Use with** | fit_nested_resamples() | fit_global_resamples() |
| **Model type** | Nested (per-group models) | Global (single model) |
| **Best for** | Heterogeneous groups | Homogeneous groups |

---

## Overfitting Detection

**NEW (2025-11-12):** Compare training vs CV performance to detect overfitting.

### The Problem

Models can overfit to training data, especially with:
- Complex models (many parameters)
- Small groups (limited data per group)
- Many features relative to observations

**Signs of overfitting:**
- Excellent training performance
- Poor test/CV performance
- Large gap between train and CV metrics

### The Solution: compare_train_cv()

Compare training metrics vs CV metrics to identify overfitting:

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Step 1: Fit on full training data
train_results = wf_set.fit_nested(train_data, group_col='store_id')
outputs, coeffs, train_stats = train_results.extract_outputs()

# Step 2: Evaluate with CV
cv_folds = time_series_nested_cv(
    train_data,
    group_col='store_id',
    date_column='date',
    initial='18 months',
    assess='3 months'
)

cv_results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae, r_squared)
)

# Step 3: Compare train vs CV (ONE LINE!)
comparison = cv_results.compare_train_cv(train_stats)

# Returns DataFrame with overfitting indicators
print(comparison.head())
```

**Output:**
```
         workflow   group  rmse_train  rmse_cv  rmse_overfit_ratio  status
0   prep_1_linear  StoreA     2.5      2.7          1.08            🟢
1   prep_1_linear  StoreB     3.1      3.4          1.10            🟢
2   prep_2_rf      StoreA     1.2      3.8          3.17            🔴
3   prep_2_rf      StoreB     1.5      4.1          2.73            🔴
4   prep_3_prophet StoreA     2.8      3.0          1.07            🟢
```

**Status Indicators:**
- 🟢 **Good** (ratio < 1.1): Model generalizes well
- 🟡 **Moderate Overfit** (1.1-1.3): Acceptable overfitting
- 🔴 **Severe Overfit** (> 1.3): Model overfitting, needs regularization

### Finding Best Generalizing Workflow

```python title="Illustrative: NameError. NameError: name 'comparison' is not defined"
# Filter to well-generalizing workflows
good_workflows = comparison[comparison['rmse_overfit_ratio'] < 1.2]

# Find best generalizing workflow overall
best_generalizing = (
    good_workflows
    .sort_values('rmse_cv')  # Sort by CV performance (not training!)
    .iloc[0]['workflow']
)

print(f"Best generalizing workflow: {best_generalizing}")

# Find best per group
best_by_group = (
    good_workflows
    .sort_values('rmse_cv')
    .groupby('group')
    .first()
    .reset_index()[['group', 'workflow', 'rmse_cv', 'rmse_overfit_ratio']]
)

print("\nBest Workflow Per Group (low overfitting):")
print(best_by_group)
```

### Addressing Overfitting

**If overfitting detected:**

1. **Simplify model:**
```python title="Illustrative: NameError. NameError: name 'boost_tree' is not defined"
# Instead of complex model
spec_complex = boost_tree(trees=1000, tree_depth=10)

# Use simpler model
spec_simple = linear_reg(penalty=0.1)  # Regularized
```

2. **Add regularization:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Linear model with penalty
spec = linear_reg(penalty=0.1, mixture=0.5)  # ElasticNet

# Random forest with more constraints
spec = rand_forest(trees=100, min_n=10)
```

3. **Reduce features:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes import recipe

# Feature selection to reduce complexity
rec = (
    recipe()
    .step_normalize()
    .step_select_permutation(outcome='sales', top_n=10, model=RandomForestRegressor(n_estimators=10, random_state=0))  # Keep top 10
)

wf = workflow().add_recipe(rec).add_model(spec)
```

4. **Increase min_group_size:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
# Only fit per-group models for groups with enough data
nested_fit = wf.fit_nested(
    train_data,
    group_col='store_id',
    min_group_size=100  # Groups < 100 use global model
)
```

---

## Heterogeneous Pattern Detection

### Overview

**Heterogeneous patterns** = Different groups prefer different models

**Example:**
- Urban stores: Linear model works best (predictable patterns)
- Rural stores: Random forest works best (more variable patterns)
- Seasonal stores: Prophet works best (strong seasonality)

### Detecting Heterogeneity

Use WorkflowSet to test multiple models on all groups:

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest, prophet_reg

# Test 3 different model types
models = [
    linear_reg(),
    rand_forest(trees=100).set_mode('regression'),
    prophet_reg()
]

formulas = ['sales ~ price + temperature']

# Create workflows
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Fit all workflows on all groups
results = wf_set.fit_nested(train_data, group_col='store_id')

# Find best workflow per group
best_by_group = results.extract_best_workflow('rmse', by_group=True, split='test')

# Check for heterogeneity
unique_workflows = best_by_group['wflow_id'].nunique()

if unique_workflows == 1:
    print("✓ Homogeneous: All groups prefer same workflow")
    print(f"Best workflow: {best_by_group['wflow_id'].iloc[0]}")
else:
    print(f"⚠ Heterogeneous: {unique_workflows} different workflows preferred")
    print("\nGroups by preferred workflow:")
    for wf_id in best_by_group['wflow_id'].unique():
        groups = best_by_group[best_by_group['wflow_id']==wf_id]['group'].tolist()
        rmse = best_by_group[best_by_group['wflow_id']==wf_id]['rmse'].mean()
        print(f"\n{wf_id} (RMSE={rmse:.2f}):")
        print(f"  Preferred by: {', '.join(groups)}")
```

**Example Output:**
```
⚠ Heterogeneous: 3 different workflows preferred

Groups by preferred workflow:

prep_1_linear_reg_1 (RMSE=2.34):
  Preferred by: Store_A, Store_C, Store_F

prep_1_rand_forest_1 (RMSE=2.18):
  Preferred by: Store_B, Store_D, Store_G, Store_H

prep_1_prophet_reg_1 (RMSE=2.56):
  Preferred by: Store_E, Store_I, Store_J
```

### What to Do

**If homogeneous (all groups prefer same model):**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Use the best workflow for all groups
best_wf_id = results.extract_best_workflow('rmse', by_group=False)
best_wf = wf_set[best_wf_id]

# Fit and deploy
final_fit = best_wf.fit_nested(train_data, group_col='store_id')
```

**If heterogeneous (different groups prefer different models):**

**Option 1: Per-group model selection (most accurate)**
```python title="Illustrative: NameError. NameError: name 'best_by_group' is not defined"
# Store which workflow to use for each group
group_workflow_map = {}
for _, row in best_by_group.iterrows():
    group = row['group']
    wf_id = row['wflow_id']
    group_workflow_map[group] = wf_set[wf_id]

# Fit each group with its best workflow
group_fits = {}
for group, wf in group_workflow_map.items():
    group_data = train_data[train_data['store_id'] == group]
    group_fits[group] = wf.fit(group_data)

# Predict (manual routing to correct model)
predictions = []
for group in test_data['store_id'].unique():
    group_test = test_data[test_data['store_id'] == group]
    preds = group_fits[group].predict(group_test)
    preds['store_id'] = group
    predictions.append(preds)

final_predictions = pd.concat(predictions)
```

**Option 2: Use single best overall workflow (simpler, less accurate)**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Use workflow with best average performance
best_wf_id = results.extract_best_workflow('rmse', by_group=False)
best_wf = wf_set[best_wf_id]

# Fit on all groups
final_fit = best_wf.fit_nested(train_data, group_col='store_id')
```

**Option 3: Ensemble predictions (most robust)**
```python title="Illustrative: NameError. NameError: name 'ranked' is not defined. Did you mean: 'range'?"
# Combine predictions from top 3 workflows
top_3_wf_ids = ranked.head(3)['wflow_id'].tolist()

ensemble_predictions = []
for wf_id in top_3_wf_ids:
    wf = wf_set[wf_id]
    fit = wf.fit_nested(train_data, group_col='store_id')
    preds = fit.predict(test_data)
    ensemble_predictions.append(preds['.pred'])

# Average predictions
final_pred = pd.DataFrame({
    '.pred': np.mean(ensemble_predictions, axis=0)
})
```

---

## Per-Group Preprocessing

**Feature (2025-11-10):** Each group can have its own recipe preprocessing.

### Overview

Different groups may need different preprocessing:
- **Different scales**: USA stores have higher sales than small EU stores
- **Different seasonality**: Some groups have monthly patterns, others weekly
- **Different feature importance**: Urban vs rural stores use different features

### Basic Usage

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg

# Create recipe with PCA
rec = (
    recipe()
    .step_normalize()
    .step_pca(num_comp=5)
)

# Create workflow
wf = workflow().add_recipe(rec).add_model(linear_reg())

# Enable per-group preprocessing
nested_fit = wf.fit_nested(
    train_data,
    group_col='store_id',
    per_group_prep=True,     # Each store gets own recipe
    min_group_size=50        # Stores < 50 use global recipe
)

# Each store has:
# - Its own normalization (mean/std fitted on that store's data)
# - Its own PCA transformation (components fitted on that store's data)
```

### Feature Comparison

See which features each group uses:

```python title="Illustrative: NameError. NameError: name 'nested_fit' is not defined"
# Compare features across groups
feature_comparison = nested_fit.get_feature_comparison()
print(feature_comparison)

#          feature  Store_A  Store_B  Store_C  Store_D
# 0         PC1        1        1        1        1
# 1         PC2        1        1        1        1
# 2         PC3        1        1        1        1
# 3         PC4        1        1        1        0
# 4         PC5        1        0        1        1

# 1 = feature used, 0 = feature not used
```

### When to Use

**✅ Use per_group_prep=True when:**
- Groups have very different data distributions
- Feature scales vary dramatically (e.g., high-volume vs low-volume stores)
- Need group-specific dimensionality reduction
- Sufficient data per group (50+ observations)

**❌ Don't use when:**
- Groups have similar distributions
- Small groups (< 30-50 observations)
- Need consistent feature space across groups for interpretability

### Example: Feature Selection Per Group

```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes import recipe

# Supervised feature selection
rec = (
    recipe()
    .step_normalize()
    .step_select_permutation(outcome='sales', top_n=10, model=RandomForestRegressor(n_estimators=10, random_state=0))
)

wf = workflow().add_recipe(rec).add_model(linear_reg())

# Each group selects its own top 10 features
nested_fit = wf.fit_nested(
    train_data,
    group_col='store_id',
    per_group_prep=True
)

# Urban stores might select: [price, foot_traffic, nearby_stores, ...]
# Rural stores might select: [price, distance_to_city, population, ...]
```

---

## Complete Workflows

### Workflow 1: Simple Nested Forecasting

**Use case:** Basic per-store sales forecasting

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import prophet_reg
from py_workflows import workflow

# 1. Create workflow
wf = workflow().add_formula("sales ~ date").add_model(prophet_reg())

# 2. Fit nested models (use n_jobs=-1 for parallel fitting)
nested_fit = wf.fit_nested(train_data, group_col='store_id', n_jobs=-1)

# 3. Predict
predictions = nested_fit.predict(test_data)

# 4. Evaluate
nested_fit = nested_fit.evaluate(test_data)
outputs, coeffs, stats = nested_fit.extract_outputs()

# 4b. Generate h-step ahead forecasts
future_preds = nested_fit.forecast(horizon=30)
print(future_preds[["store_id", "date", ".pred"]])

# 5. Visualize per store
from py_visualize import plot_forecast

for store in outputs['store_id'].unique():
    store_outputs = outputs[outputs['store_id'] == store]
    fig = plot_forecast(
        store_outputs,
        title=f"Sales Forecast - {store}"
    )
    fig.show()

# 6. Compare metrics
test_rmse = stats[
    (stats['metric'] == 'rmse') &
    (stats['split'] == 'test')
][['store_id', 'value']].sort_values('value')

print("RMSE by Store:")
print(test_rmse)
```

### Workflow 2: Multi-Model Comparison with CV

**Use case:** Find best model for each store

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest, prophet_reg
from py_rsample import time_series_nested_cv
from py_yardstick import metric_set, rmse, mae

# 1. Define models to test
models = [
    linear_reg(),
    rand_forest(trees=100).set_mode('regression'),
    prophet_reg()
]

formulas = ['sales ~ price + temperature']

# 2. Create workflow set
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# 3. Create per-store CV folds
cv_folds = time_series_nested_cv(
    train_data,
    group_col='store_id',
    date_column='date',
    initial='18 months',
    assess='3 months'
)

# 4. Evaluate all workflows with CV
cv_results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae),
    verbose=True
)

# 5. Fit on full training data (parallel)
train_results = wf_set.fit_nested(train_data, group_col='store_id', n_jobs=-1)
_, _, train_stats = train_results.extract_outputs()

# 6. Detect overfitting
comparison = cv_results.compare_train_cv(train_stats)

# 7. Filter to well-generalizing workflows
good_workflows = comparison[comparison['rmse_overfit_ratio'] < 1.2]

# 8. Find best per store
best_by_store = (
    good_workflows
    .sort_values('rmse_cv')
    .groupby('group')
    .first()
    .reset_index()[['group', 'workflow', 'rmse_cv', 'rmse_overfit_ratio']]
)

print("Best Workflow Per Store:")
print(best_by_store)

# 9. Check for heterogeneity
unique_workflows = best_by_store['workflow'].nunique()
if unique_workflows > 1:
    print(f"\n⚠ Heterogeneous: {unique_workflows} different models preferred")
else:
    print("\n✓ Homogeneous: All stores prefer same model")

# 10. Deploy best overall workflow
best_wf_id = cv_results.extract_best_workflow('rmse', by_group=False)
best_wf = wf_set[best_wf_id]
final_fit = best_wf.fit_nested(train_data, group_col='store_id', n_jobs=-1)

# 11. Generate future forecasts
future_preds = final_fit.forecast(horizon=30, conf_level=0.95)
print(future_preds[["store_id", "date", ".pred", ".pred_lower", ".pred_upper"]])
```

### Workflow 3: Advanced with Per-Group Preprocessing

**Use case:** Different stores need different feature engineering

```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes import recipe

# 1. Create recipe with feature selection
rec = (
    recipe()
    .step_normalize()
    .step_lag(['sales'], lags=[1, 7, 30])
    .step_naomit()
    .step_select_permutation(outcome='sales', top_n=10, model=RandomForestRegressor(n_estimators=10, random_state=0))
)

# 2. Create workflow
wf = workflow().add_recipe(rec).add_model(linear_reg())

# 3. Fit with per-group preprocessing
nested_fit = wf.fit_nested(
    train_data,
    group_col='store_id',
    per_group_prep=True,     # Each store selects own features
    min_group_size=100
)

# 4. Compare features across stores
feature_comparison = nested_fit.get_feature_comparison()
print("Features Selected by Each Store:")
print(feature_comparison)

# 5. Evaluate
nested_fit = nested_fit.evaluate(test_data)
outputs, coeffs, stats = nested_fit.extract_outputs()

# 6. Analyze per-store performance
test_metrics = stats[stats['split'] == 'test']
performance_summary = test_metrics.pivot_table(
    index='store_id',
    columns='metric',
    values='value'
)

print("\nPerformance by Store:")
print(performance_summary)
```

---

## Hierarchical Reconciliation

When forecasting hierarchical grouped data (e.g., region > store), base forecasts may not be coherent -- the sum of store-level forecasts may not equal the region-level forecast. The `py_reconcile` package provides reconciliation methods to ensure coherence.

### Setup

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_reconcile import HierarchySpec, BottomUp, TopDown, MinTrace, OptimalCombination

# Define hierarchy from group columns
hierarchy = HierarchySpec.from_groups(
    data,
    levels=["region", "store"]  # region is parent, store is child
)
```

### Reconciliation Methods

| Method | Description | When to Use |
|--------|-------------|-------------|
| `BottomUp()` | Aggregate bottom-level forecasts upward | Bottom-level models are most accurate |
| `TopDown(method='proportion')` | Disaggregate top-level using proportions | Top-level models are most accurate |
| `MinTrace(variant='ols')` | Optimal combination (OLS weights) | General purpose, balanced accuracy |
| `MinTrace(variant='wls')` | Optimal combination (WLS weights) | When residuals available |
| `OptimalCombination()` | Regression-based reconciliation | Maximum flexibility |

### Usage with NestedWorkflowFit

```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
# 1. Fit nested models
nested_fit = wf.fit_nested(data, group_col='store', n_jobs=-1)

# 2. Reconcile forecasts
reconciled = nested_fit.reconcile(
    hierarchy=hierarchy,
    method=MinTrace(variant="ols")
)

# 3. Access coherent forecasts
print(reconciled.reconciled_forecasts)

# 4. Compare multiple methods
from py_reconcile import reconcile

methods = [BottomUp(), MinTrace(variant="ols"), MinTrace(variant="wls")]
results = reconcile(
    base_forecasts=base_df,
    hierarchy=hierarchy,
    method=methods
)
```

### Coherence Verification

```python title="Illustrative: NameError. NameError: name 'reconciled' is not defined"
# Verify forecasts sum correctly across hierarchy levels
is_coherent = reconciled.check_coherence()
print(f"Forecasts coherent: {is_coherent}")
```

**Code References:**
- `py_reconcile/hierarchy.py` - HierarchySpec class
- `py_reconcile/methods.py` - Reconciliation methods (BottomUp, TopDown, MinTrace, OptimalCombination)
- `py_reconcile/reconciler.py` - Main reconcile() function
- `py_workflows/workflow.py:reconcile()` - NestedWorkflowFit integration

---

## Best Practices

### 1. Always Use Time-Based Splits

**✅ Correct:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import initial_time_split

split = initial_time_split(data, prop=0.8)
train = split.training()
test = split.testing()
```

**✗ Wrong:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Random split = data leakage!
train = data.sample(frac=0.8)
test = data.drop(train.index)
```

### 2. Check Data Balance

Ensure all groups have sufficient data:

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
# Check observations per group
group_sizes = train_data.groupby('store_id').size()
print("Observations per store:")
print(group_sizes)

# Flag small groups
small_groups = group_sizes[group_sizes < 50]
if len(small_groups) > 0:
    print(f"\n⚠ {len(small_groups)} groups have < 50 observations")
    print("Consider using global model or min_group_size parameter")
```

### 3. Use CV for Model Selection

Don't trust training metrics alone:

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Use CV to select models
cv_results = wf_set.fit_nested_resamples(cv_folds, ...)

# Select based on CV performance, not training
best_wf = cv_results.extract_best_workflow('rmse')
```

### 4. Monitor Overfitting

Always compare train vs CV:

```python title="Illustrative: NameError. NameError: name 'cv_results' is not defined"
comparison = cv_results.compare_train_cv(train_stats)

# Flag severe overfitting
severe_overfit = comparison[comparison['rmse_overfit_ratio'] > 1.3]
if len(severe_overfit) > 0:
    print("⚠ Severe overfitting detected:")
    print(severe_overfit[['workflow', 'group', 'rmse_overfit_ratio']])
```

### 5. Start Simple, Then Add Complexity

**Phase 1: Baseline**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Start with simple model
spec = linear_reg()
fit = spec.fit_nested(train, formula='sales ~ price', group_col='store_id')
```

**Phase 2: Add Features**
```python title="Illustrative: syntax. positional argument follows keyword argument"
# Add more predictors
spec = linear_reg()
fit = spec.fit_nested(train, formula='sales ~ price + temperature + day_of_week', ...)
```

**Phase 3: Try Complex Models**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Try random forest, prophet, etc.
models = [linear_reg(), rand_forest().set_mode('regression'), prophet_reg()]
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)
```

**Phase 4: Add Preprocessing**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Add recipe preprocessing
rec = recipe().step_normalize().step_lag(['sales'], lags=[1, 7, 30])
wf = workflow().add_recipe(rec).add_model(spec)
```

### 6. Document Your Decisions

Keep track of what works:

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Log results
results_log = []
for wf_id in wf_set.workflow_ids:
    metrics = results.collect_metrics()
    workflow_metrics = metrics[metrics['wflow_id'] == wf_id]
    results_log.append({
        'workflow': wf_id,
        'rmse_mean': workflow_metrics['rmse'].mean(),
        'rmse_std': workflow_metrics['rmse'].std(),
        'date': datetime.now()
    })

results_df = pd.DataFrame(results_log)
results_df.to_csv('model_comparison_log.csv', index=False)
```

### 7. Use Appropriate Metrics

For time series forecasting:
- **RMSE**: Penalizes large errors heavily
- **MAE**: Robust to outliers
- **MAPE**: Scale-independent (good for comparing across groups)

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
from py_yardstick import metric_set, rmse, mae, mape

metrics = metric_set(rmse, mae, mape)
results = wf_set.fit_nested_resamples(cv_folds, metrics=metrics)

# Compare across metrics
metrics_summary = results.collect_metrics(summarize=True)
print(metrics_summary)
```

---

## Common Patterns

### Pattern 1: Retail Multi-Store Forecasting

```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
# Scenario: Retail chain with 50 stores, forecast next month sales

# 1. Load and prepare data
data = pd.read_csv('store_sales.csv')
data['date'] = pd.to_datetime(data['date'])

# 2. Train/test split
split = initial_time_split(data, prop=0.8)
train = split.training()
test = split.testing()

# 3. Test multiple models
models = [
    linear_reg(),
    prophet_reg(),
    rand_forest(trees=100).set_mode('regression')
]
formulas = ['sales ~ price + promotion + temperature']
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# 4. CV evaluation
cv_folds = time_series_nested_cv(
    train, group_col='store_id', date_column='date',
    initial='12 months', assess='1 month'
)
cv_results = wf_set.fit_nested_resamples(cv_folds, group_col='store_id', metrics=metric_set(rmse, mape))

# 5. Select best and deploy
best_wf_id = cv_results.extract_best_workflow('mape')
best_wf = wf_set[best_wf_id]
final_fit = best_wf.fit_nested(train, group_col='store_id')

# 6. Generate forecasts
forecasts = final_fit.predict(test)
```

### Pattern 2: Manufacturing Multi-Facility Production

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Scenario: Production forecasts for 10 facilities

# Facilities have different equipment, so use per-group preprocessing
rec = (
    recipe()
    .step_normalize()  # Each facility has different production scales
    .step_lag(['production'], lags=[1, 7, 30])
    .step_naomit()
)

wf = workflow().add_recipe(rec).add_model(linear_reg())

# Per-facility preprocessing
fit = wf.fit_nested(
    train,
    group_col='facility_id',
    per_group_prep=True,
    min_group_size=100
)

# Compare feature importance across facilities
feature_comparison = fit.get_feature_comparison()
```

### Pattern 3: Energy Demand by Region

```python title="Illustrative: NameError. NameError: name 'prophet_reg' is not defined"
# Scenario: Hourly energy demand for 5 regions

# Use high-frequency time series model
spec = prophet_reg(
    seasonality_mode='multiplicative',
    changepoint_prior_scale=0.05
)

fit = spec.fit_nested(
    train,
    formula='demand ~ datetime',
    group_col='region'
)

# Evaluate with short assessment periods
cv_folds = time_series_nested_cv(
    train, group_col='region', date_column='datetime',
    initial='7 days', assess='1 day', cumulative=True
)
```

---

## Troubleshooting

### Issue 1: Different Groups Have Different Date Ranges

**Problem:**
```python
# Group A: 2020-01 to 2023-12
# Group B: 2021-06 to 2023-12
# Unbalanced panel
```

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Option 1: Use common date range
min_date = data.groupby('group')['date'].min().max()  # Latest start
max_date = data.groupby('group')['date'].max().min()  # Earliest end

data_balanced = data[(data['date'] >= min_date) & (data['date'] <= max_date)]

# Option 2: Accept unbalanced (py-tidymodels handles it)
# Just be aware that some groups have less data
```

### Issue 2: Small Groups Cause Overfitting

**Problem:**
```python
# Group with only 30 observations overfits
```

**Solution:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
# Use min_group_size parameter
fit = wf.fit_nested(
    train,
    group_col='store_id',
    min_group_size=50  # Groups < 50 use global model
)

# Or use global model for all
fit = wf.fit_global(train, group_col='store_id')
```

### Issue 3: CV Takes Too Long

**Problem:**
```python
# 10 groups × 5 workflows × 10 folds = 500 model fits
```

**Solution:**
```python title="Illustrative: NameError. NameError: name 'time_series_nested_cv' is not defined"
# Reduce number of folds
cv_folds = time_series_nested_cv(
    train, ...,
    initial='12 months',
    assess='3 months',
    skip='3 months'  # Larger skip = fewer folds
)

# Or use fewer workflows
top_models = [linear_reg(), prophet_reg()]  # Not 10 models
```

### Issue 4: Groups Have Very Different Metrics

**Problem:**
```python
# Group A RMSE: 2.0
# Group B RMSE: 50.0  # Very different scale
```

**Solution:**
```python title="Illustrative: NameError. NameError: name 'metric_set' is not defined"
# Use scale-independent metric
from py_yardstick import mape

metrics = metric_set(mape)  # MAPE is scale-independent
results = wf_set.fit_nested_resamples(cv_folds, metrics=metrics)

# Or normalize targets per group
data['sales_normalized'] = data.groupby('store_id')['sales'].transform(
    lambda x: (x - x.mean()) / x.std()
)
```

### Issue 5: Predictions for New Groups

**Problem:**
```python
# Test data has Store_Z, but training only had Stores A-Y
```

**Solution:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
# Option 1: Train global model (can handle new groups via dummy encoding)
global_fit = wf.fit_global(train, group_col='store_id')
predictions = global_fit.predict(test)  # Works for Store_Z

# Option 2: Use average model for new groups
# Fit nested models on known groups
nested_fit = wf.fit_nested(train, group_col='store_id')

# For new group, use simple baseline
new_group_data = test[test['store_id'] == 'Z']
baseline_pred = new_group_data['sales'].mean()  # Use mean from test period
```

---

## Related Guides

**Core References:**
- [COMPLETE_PANEL_GROUPED_GUIDE.md](./COMPLETE_PANEL_GROUPED_GUIDE.md) - General panel modeling guide
- [COMPLETE_WORKFLOWSET_REFERENCE.md](./COMPLETE_WORKFLOWSET_REFERENCE.md) - WorkflowSet documentation
- [COMPLETE_MODEL_REFERENCE.md](./COMPLETE_MODEL_REFERENCE.md) - 78 model spec files

**Advanced Topics:**
- [COMPLETE_TUNING_REFERENCE.md](./COMPLETE_TUNING_REFERENCE.md) - Hyperparameter tuning
- [COMPLETE_RECIPE_REFERENCE.md](./COMPLETE_RECIPE_REFERENCE.md) - Preprocessing steps

**Getting Started:**
- [REFERENCE_DOCUMENTATION_SUMMARY.md](./REFERENCE_DOCUMENTATION_SUMMARY.md) - Documentation index

**Example Notebooks:**
- `_md/forecasting_workflowsets_grouped.ipynb` - WorkflowSet grouped comparison
- `_md/forecasting_workflowsets_cv_grouped.ipynb` - CV with grouped data
- `examples/13_panel_models_demo.ipynb` - Panel modeling demonstration

---

## Summary Statistics

**Library Coverage:**
- ✅ 1169 test files
- ✅ 77 active model specs and 99 engines (all support grouped modeling)
- ✅ 2 grouped modeling APIs (ModelSpec and Workflow)
- ✅ 2 CV approaches (nested and global)
- ✅ 5 WorkflowSetNestedResults methods
- ✅ 4 WorkflowSetNestedResamples methods
- ✅ forecast() for h-step ahead predictions with auto date generation
- ✅ Parallel processing via n_jobs on all fit methods
- ✅ py-reconcile for hierarchical reconciliation (4 methods)

**Recent Features:**
- WorkflowSet grouped modeling (fit all workflows across all groups)
- Group-aware CV (time_series_nested_cv, time_series_global_cv)
- Overfitting detection (compare_train_cv helper)
- Per-group preprocessing (each group gets own recipe)
- Heterogeneous pattern detection
- Verbose progress reporting for CV
- forecast() method on WorkflowFit and NestedWorkflowFit (v0.8.0)
- n_jobs parallel processing via loky/joblib backend (v0.7.0)
- py-reconcile hierarchical reconciliation (v0.8.0)

**Code References:**
- Nested/global modeling: `py_workflows/workflow.py:fit_nested()`, `fit_global()`
- WorkflowSet grouped: `py_workflowsets/workflowset.py:313-1058`
- Group-aware CV: `py_rsample/time_series_cv.py`
- Overfitting detection: `py_workflowsets/workflowset.py:compare_train_cv()`
- Per-group preprocessing: `py_workflows/workflow.py:255-311`
- Hierarchical reconciliation: `py_reconcile/reconciler.py:reconcile()`
- forecast method: `py_workflows/workflow.py:forecast()`

---

**End of Guide** | *Grouped Time Series Forecasting Reference* | py-tidymodels v1.1.0
