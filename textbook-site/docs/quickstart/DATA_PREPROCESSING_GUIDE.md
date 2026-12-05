# Data Preprocessing Guide: Feature Engineering with Recipes

**Last Updated:** 2026-03-16
**Status:** Production Ready (203 recipe test files under `tests/test_recipes/`)
**Library Version:** v1.1.0 (78 model spec files, 99 engines on the default import, 184 recipe step methods)
**Audience:** Intermediate users learning feature engineering
**Estimated Reading Time:** 35 minutes

---

## Table of Contents

1. [Overview](#overview)
2. [When to Use Recipes vs Formulas](#when-to-use-recipes-vs-formulas)
3. [Recipe Lifecycle: prep() and bake()](#recipe-lifecycle-prep-and-bake)
4. [Complete Step Reference (165 Steps)](#complete-step-reference-165-steps)
5. [Selector Functions](#selector-functions)
6. [Common Preprocessing Patterns](#common-preprocessing-patterns)
7. [Per-Group Recipe Preparation](#per-group-recipe-preparation)
8. [Recent Recipe Enhancements](#recent-recipe-enhancements)
9. [Performance Optimization](#performance-optimization)
10. [Debugging Recipes](#debugging-recipes)
11. [Advanced Techniques](#advanced-techniques)
12. [Troubleshooting](#troubleshooting)

---

## Overview

**Recipes** provide a powerful, reproducible way to define feature engineering pipelines in py-tidymodels. They solve a critical problem: **ensuring identical transformations between training and prediction**.

### Why Recipes?

**Without Recipes (Risky!):**
```python title="Leak: scale the holdout with holdout stats"
# Training
train_normalized = (train - train.mean()) / train.std()
model.fit(train_normalized)

# Prediction - WRONG! Uses test statistics
test_normalized = (test - test.mean()) / test.std()  # ❌ Data leakage!
```

**With Recipes (Correct!):**
```python title="Safe: prep on train, bake everywhere"
# Training
rec = recipe().step_normalize()
prepped = rec.prep(train)
train_normalized = prepped.bake(train)
model.fit(train_normalized)

# Prediction - Uses training statistics
test_normalized = prepped.bake(test)  # ✓ Correct!
```

### Key Benefits

1. **Reproducibility:** Same transformations applied consistently
2. **No Data Leakage:** Test data never influences preprocessing
3. **Composability:** Chain multiple preprocessing steps
4. **Portability:** Recipe travels with your model
5. **Debugging:** Inspect transformations at each step
6. **Parallel Processing:** Recipes are fully picklable, enabling parallel execution with loky backend via `n_jobs`

![Recipes exist so test rows never set the scale: hand-pandas uses holdout mean/std; Recipe.prep(train) stores a Blueprint and bake(test) reuses train stats.](../images/quickstart/qs_recipe_leak.png)

![Style A: multivariate recipes exclude y via all_numeric_predictors(); a univariate series with zero predictors falls back to all_numeric() so step_lag can hit the target.](../images/style-a/sa_ch35_selector.png)

![Omitted columns resolve to all_numeric_predictors(); a univariate series with zero predictors falls back to all_numeric() so lags can hit the target.](../images/quickstart/qs_selector_policy.png)

---

## When to Use Recipes vs Formulas

### Use Formulas When:

✓ Simple transformations within the formula
✓ Quick exploratory analysis
✓ Basic interactions or polynomials
✓ No need for complex preprocessing

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import linear_reg

spec = linear_reg()
fit = spec.fit(data, 'sales ~ price + I(price**2) + I(price*advertising)')
```

### Use Recipes When:

✓ Multiple preprocessing steps needed
✓ Imputation required
✓ Scaling/normalization needed
✓ Dimensionality reduction (PCA, ICA)
✓ Feature selection
✓ Complex transformations
✓ Reproducibility critical

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes import recipe
from py_workflows import workflow
from py_parsnip import linear_reg

rec = (recipe()
    .step_impute_median()
    .step_normalize()
    .step_pca(num_comp=5)
    .step_dummy(columns=['category']))

wf = workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(data)
```

### Hybrid Approach

Use a recipe that includes both preprocessing and feature engineering to achieve the effect of combining transformations with interactions:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
       .step_normalize()
       .step_dummy(columns=['category'])
       .step_poly(['price'], degree=2)       # Polynomial features
       .step_interact([('price', 'quantity')]))  # Interaction features

wf = (workflow()
      .add_recipe(rec)
      .add_model(linear_reg()))
```

**Note:** A workflow can only have one preprocessor -- either a formula OR a recipe, not both. Use recipe steps like `step_poly()` and `step_interact()` to achieve the same effects as formula transformations like `I(price**2)` and `I(price*quantity)`.

---

## Recipe Lifecycle: prep() and bake()

![Style A: train → prep() learns a leak-safe blueprint; new_data → bake() applies those stats only. Never prep(test).](../images/style-a/sa_ch08_prep_bake.png)

Recipes use a **two-phase** approach:

### Phase 1: prep() - Learn from Training Data

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_recipes import recipe

rec = recipe().step_normalize().step_pca(num_comp=5)

# Learn statistics from training data
prepped = rec.prep(train_data)
```

**What happens during prep():**
- Calculates means and standard deviations (for normalize)
- Fits PCA transformation (for pca)
- Learns categorical levels (for dummy encoding)
- **Stores all parameters** for later use

**Important:** prep() does NOT transform the data, it only learns!

### Phase 2: bake() - Apply Transformations

```python title="Illustrative: NameError. NameError: name 'prepped' is not defined"
# Apply to training data (for fitting model)
train_processed = prepped.bake(train_data)

# Apply to test data (uses training statistics!)
test_processed = prepped.bake(test_data)

# Apply to new data for prediction
new_processed = prepped.bake(new_data)
```

**What happens during bake():**
- Applies learned transformations
- Uses statistics from prep() phase
- Never re-calculates parameters from new data
- Ensures consistency across all datasets

### Complete Example

```python
from py_recipes import recipe
import pandas as pd

# Training data
train = pd.DataFrame({
    'x1': [1, 2, 3, 4, 5],
    'x2': [10, 20, 30, 40, 50],
    'y': [2, 4, 6, 8, 10]
})

# Test data
test = pd.DataFrame({
    'x1': [6, 7],
    'x2': [60, 70],
    'y': [12, 14]
})

# Define recipe
rec = recipe().step_normalize()

# Phase 1: Learn from training data
prepped = rec.prep(train)

# Inspect learned parameters. StandardScaler stores them on .scaler.
step = prepped.steps[0]
means = dict(zip(step.columns, step.scaler.mean_))
scales = dict(zip(step.columns, step.scaler.scale_))
print(f"x1 mean: {means['x1']}")    # 3.0
print(f"x1 scale: {scales['x1']}")  # sqrt(2), population scale

# Phase 2: Apply transformations
train_normalized = prepped.bake(train)
test_normalized = prepped.bake(test)  # Uses training mean=3.0, std=1.58

print(train_normalized)
print(test_normalized)
```

---

## Formula Engine and Blueprint Internals

py-tidymodels uses **formulaic** (not patsy) as the formula parsing engine. This provides important benefits:

### Picklable ModelSpec

formulaic's `ModelSpec` is fully picklable, which enables:
- **Parallel processing** via loky/joblib backend (3-6x speedup with `n_jobs`)
- **MLflow serialization** of Blueprints without workarounds
- **Recipe caching** via standard `pickle.dump()`/`pickle.load()`

### Immutable Blueprint

The `Blueprint` dataclass uses `MappingProxyType` for dict fields and tuples for list fields to ensure immutability. This has one important consequence for downstream code:

```python
import collections.abc
import numpy as np
import pandas as pd
from py_hardhat import mold

df = pd.DataFrame({"y": np.arange(10.0), "x": np.arange(10.0) ** 2, "g": list("ab") * 5})
blueprint = mold("y ~ x + g", df).blueprint

# WRONG: isinstance check fails after MappingProxyType freezing
print(isinstance(blueprint.factor_levels, dict))                      # False
# CORRECT: Use collections.abc.Mapping
print(isinstance(blueprint.factor_levels, collections.abc.Mapping))   # True
print(type(blueprint.factor_levels).__name__)
```

Output (run in this session):

```text
False
True
mappingproxy
```

(The attribute is `factor_levels`; `Blueprint` has no `factor_info` field. The dataclass fields are `formula, roles, factor_levels, column_order, ptypes, intercept, indicators, model_spec, outcome_spec`.)

### Pickle Serialization

Blueprint implements `__getstate__`/`__setstate__` methods that transparently convert `MappingProxyType` back to dicts for pickling and re-freeze on deserialization. This means:

```python title="Illustrative: NameError. NameError: name 'blueprint' is not defined"
import pickle

# Pickling works transparently
with open('blueprint.pkl', 'wb') as f:
    pickle.dump(blueprint, f)

with open('blueprint.pkl', 'rb') as f:
    restored = pickle.load(f)  # Re-frozen automatically
```

---

## Complete Step Reference (165 Steps)

### 1. Imputation Steps (6 steps)

Fill missing values with various strategies:

```python
from py_recipes import recipe

rec = (recipe()
    .step_impute_median()      # Fill with median
    .step_impute_mean()        # Fill with mean
    .step_impute_mode()        # Fill with mode (most frequent)
    .step_impute_knn(neighbors=5)  # K-nearest neighbors
    .step_impute_bag()         # Bagged trees
    .step_impute_linear())     # Linear regression
```

**When to use each:**
- `step_impute_median()` - Robust to outliers, numeric data
- `step_impute_mean()` - Numeric data without outliers
- `step_impute_mode()` - Categorical data
- `step_impute_knn()` - Leverages similar observations
- `step_impute_bag()` - Complex relationships
- `step_impute_linear()` - Linear relationships with other variables

**Example:**
```python
from py_recipes import recipe, all_numeric_predictors, all_nominal_predictors

rec = (recipe()
    .step_impute_median(all_numeric_predictors())
    .step_impute_mode(all_nominal_predictors()))
```

### 2. Normalization Steps (4 steps)

Scale numeric features:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    .step_normalize()          # (x - mean) / sd
    .step_center()             # x - mean
    .step_scale()              # x / sd
    .step_range(min_val=0, max_val=1)) # Scale to [min, max]
```

**When to use:**
- `step_normalize()` - Most common, Z-score normalization
- `step_center()` - Only centering, keep variance
- `step_scale()` - Only scaling, keep mean
- `step_range()` - Bounded range needed (e.g., neural networks)

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_normalize(all_numeric_predictors())
```

### 3. Encoding Steps (6 steps)

Convert categorical variables:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    .step_dummy(columns=['category'])              # One-hot encoding (drop first level)
    .step_dummy(one_hot=True, columns=['category'])  # One-hot encoding (keep all levels)
    .step_target_encode(columns=['category'], outcome='y')      # Target/mean encoding
    .step_integer()            # Integer encoding (ordered categories)
    .step_discretize(num_breaks=5)  # Discretize numeric into bins
    .step_cut(['price'], breaks=[0, 10, 50, 100]))  # Custom breakpoint binning
```

**When to use:**
- `step_dummy()` - Linear models, tree models (drop first to avoid multicollinearity)
- `step_dummy(one_hot=True)` - Neural networks (need all levels)
- `step_target_encode()` - High cardinality categoricals
- `step_integer()` - Integer encoding for ordered categories (low=0, medium=1, high=2)
- `step_discretize()` - Discretize numeric into equal-frequency bins
- `step_cut()` - Custom breakpoint binning

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from py_recipes import all_nominal_predictors

rec = recipe().step_dummy(all_nominal_predictors())
```

**Important:** `step_dummy()` and `step_discretize()` automatically exclude datetime columns (2025-11-09 enhancement).

### 4. Feature Engineering Steps (11 steps)

Create new features:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    # Polynomial features
    .step_poly(['x1', 'x2'], degree=2)

    # Interactions
    .step_interact([('x1', 'x2')])

    # Splines
    .step_ns('x1', df=4)      # Natural splines
    .step_bs('x1', df=4)      # B-splines

    # Dimensionality reduction
    .step_pca(num_comp=5)         # PCA
    .step_ica(num_comp=5)         # Independent Component Analysis
    .step_kpca(num_comp=5)        # Kernel PCA
    .step_pls(num_comp=5)         # Partial Least Squares

    # Transformations
    .step_log(['price'], offset=1)    # log(x + offset)
    .step_sqrt(['area'])              # sqrt(x)
    .step_boxcox()                    # Box-Cox transformation
    .step_yeojohnson())               # Yeo-Johnson transformation
```

**When to use:**
- `step_poly()` - Polynomial relationships (x, x², x³, ...)
- `step_interact()` - Interaction effects (x1 × x2)
- `step_ns()` / `step_bs()` - Non-linear smooth relationships
- `step_pca()` - Reduce correlated features, visualization
- `step_ica()` - Independent source signals
- `step_kpca()` - Non-linear dimensionality reduction
- `step_pls()` - Supervised dimensionality reduction
- `step_log()` - Right-skewed distributions
- `step_sqrt()` - Count data, variance stabilization
- `step_boxcox()` / `step_yeojohnson()` - Normalize distributions

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    .step_normalize()
    .step_pca(all_numeric_predictors(), num_comp=10)
    .step_poly(['temperature'], degree=2))
```

**Important:** `step_poly()` now sanitizes column names (x^2 → x_pow_2) to prevent formula parser XOR errors.

### 5. Filtering Steps (5 steps)

Remove or select features:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    # Correlation filtering (outcome is required)
    .step_select_corr(outcome='target', threshold=0.9, method='multicollinearity')
    .step_select_corr(outcome='target', threshold=0.3, method='outcome', corr_method='pearson')

    # Variance filtering
    .step_zv()                        # Remove zero-variance
    .step_nzv(freq_cut=95/5)          # Remove near-zero variance

    # Missing data filtering
    .step_filter_missing(threshold=0.5)  # Remove >50% missing columns

    # Outlier filtering
    .step_outlier(method='iqr', strategy='remove', factor=1.5))
```

**When to use:**
- `step_select_corr(method='multicollinearity')` - Remove inter-feature multicollinearity (corr > threshold)
- `step_select_corr(method='outcome')` - Keep features correlated with outcome (corr > threshold)
- `step_zv()` - Remove constant columns
- `step_nzv()` - Remove nearly constant columns
- `step_filter_missing()` - Remove columns with excessive missing data
- `step_outlier()` - Detect and treat outlier observations (flag, remove, cap, or impute)

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    .step_zv()
    .step_select_corr(outcome='target', threshold=0.9, method='multicollinearity'))
```

### 6. Feature Selection Steps (6 steps)

Select most important features:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    # Statistical tests
    .step_filter_anova(outcome='y', top_n=10)     # ANOVA F-test
    .step_filter_chisq(outcome='y', top_n=10)     # Chi-squared test

    # Model-based
    .step_select_lasso(outcome='y', alpha=0.1)    # Lasso regularization
    .step_filter_rf_importance(outcome='y', top_n=10)  # Tree-based importance
    .step_select_permutation(outcome='y', model=rf, top_n=10)  # Permutation importance with time series CV
    .step_select_shap(outcome='y', model=rf, top_n=10))        # SHAP values
```

**When to use:**
- `step_filter_anova()` - Numeric predictors, continuous outcome (fast ANOVA F-test)
- `step_filter_chisq()` - Categorical predictors, categorical outcome
- `step_select_lasso()` - Linear relationships, automatic feature selection via L1 regularization
- `step_filter_rf_importance()` - Non-linear relationships, tree-based importance
- `step_select_permutation()` - Model-agnostic importance with time series CV support (default)
- `step_select_shap()` - Interpretability with feature selection

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=50, random_state=42)

rec = (recipe()
    .step_normalize()
    .step_select_permutation(
        outcome='target',
        model=rf,
        top_n=20,
        cv_type='timeseries'  # Default: prevents temporal leakage
    ))
```

**Important:** Supervised selection steps (permutation, SHAP) work correctly with grouped modeling (group column automatically excluded during CV). By default, permutation selection uses time series CV to prevent temporal data leakage.

### 7. Row Operations Steps

Row filtering, sampling, slicing, sorting and shuffling are **not** recipe steps. Do them in pandas before the recipe, and use the recipe for the steps that learn from the training data:

```python title="Illustrative: NameError. NameError: name 'df' is not defined"
df = df.query("price > 100")                      # filter rows
df = df.sort_values("date")                       # sort (time series)
df = df.sample(frac=0.8, random_state=1)          # random sample (not for time series)

rec = (recipe()
    .step_outlier_trimmer(["price"], capping_method="iqr")   # cap outliers
    .step_naomit())                                          # remove rows with any NaN or +/-Inf
```

**When to use:**
- `df.query(...)` - Remove invalid/unwanted rows before prep
- `df.sort_values("date")` - Ensure proper ordering (e.g., time series)
- `step_outlier()`, `step_hampel()`, `step_winsorizer()`, `step_outlier_trimmer()` - Flag, cap or remove outliers
- `step_naomit()` - Complete case analysis

See the Row Operations section of chapter 181 for each of these steps in depth.

**Important:** `step_naomit()` now removes rows with both NaN and ±Inf values (2025-11-09 enhancement).

### 8. Transformation Steps (7 steps)

General-purpose transformations:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    .step_mutate('new_col = price * quantity')  # Create/modify columns
    .step_select(['x1', 'x2', 'y'])             # Select specific columns
    .step_date('date', features=['month', 'dow', 'year']) # Extract date features
    .step_holiday('date', country='US')                  # Add holiday indicators
    .step_rm(['col1', 'col2']))                 # Remove columns
```

**When to use:**
- `step_mutate()` - Derived features, business logic
- `step_select()` - Keep only relevant columns
- `step_date()` - Time series features from dates
- `step_holiday()` - Holiday effects in forecasting
- `step_rm()` - Remove unwanted columns

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    .step_mutate('revenue = price * quantity')
    .step_date('order_date', features=['month', 'dow', 'quarter'])
    .step_holiday('order_date', country='US'))
```

---

## Selector Functions

Selector functions allow you to apply steps to multiple columns matching criteria:

### Built-in Selectors

```python
from py_recipes import (
    all_predictors,        # All predictor columns
    all_outcomes,          # All outcome columns
    all_numeric,           # All numeric columns
    all_nominal,           # All categorical columns
    all_numeric_predictors, # Numeric predictors only
    all_nominal_predictors, # Categorical predictors only
    has_role_selector,     # Columns with a declared role: has_role_selector("predictor")
)
```

### Selector Examples

```python title="Illustrative: NameError. NameError: name 'all_numeric' is not defined"
from py_recipes import recipe, all_numeric_predictors, all_nominal_predictors

rec = (recipe()
    # Apply normalization to all numeric predictors
    .step_normalize(all_numeric_predictors())

    # Apply dummy encoding to all categorical predictors
    .step_dummy(all_nominal_predictors())

    # PCA on specific numeric columns
    .step_pca(['x1', 'x2', 'x3'], num_comp=2)

    # Impute median for all numeric columns
    .step_impute_median(all_numeric()))
```

### Combining Selectors

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    # First normalize all numeric
    .step_normalize(all_numeric_predictors())

    # Then PCA on normalized numeric
    .step_pca(all_numeric_predictors(), num_comp=10)

    # Finally encode categoricals
    .step_dummy(all_nominal_predictors()))
```

### Custom Column Selection

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Explicit column lists
rec = recipe().step_normalize(['price', 'temperature', 'humidity'])

# Mix selectors and explicit columns
rec = (recipe()
    .step_normalize(all_numeric_predictors())
    .step_log(['price', 'volume'], offset=1))
```

**Important:** Reduction steps (ICA, KPCA, PLS) now support selector functions (2025-11-09 enhancement).

---

## Common Preprocessing Patterns

### Pattern 1: Standard Scaling Pipeline

For linear models and regularized models:

```python
from py_recipes import recipe, all_numeric_predictors, all_nominal_predictors

standard_recipe = (recipe()
    # 1. Handle missing data
    .step_impute_median(all_numeric_predictors())
    .step_impute_mode(all_nominal_predictors())

    # 2. Normalize numeric features
    .step_normalize(all_numeric_predictors())

    # 3. Encode categoricals
    .step_dummy(all_nominal_predictors()))
```

**Use with:** Linear regression, logistic regression, ridge, lasso, elastic net

### Pattern 2: Tree-Based Model Pipeline

For random forests, gradient boosting:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
tree_recipe = (recipe()
    # 1. Handle missing data (trees can handle missing, but imputation helps)
    .step_impute_median(all_numeric_predictors())
    .step_impute_mode(all_nominal_predictors())

    # 2. Encode categoricals (no normalization needed!)
    .step_dummy(all_nominal_predictors())

    # Optional: Feature engineering
    .step_mutate('price_per_sqft = price / sqft'))
```

**Use with:** Random forest, XGBoost, LightGBM, CatBoost, decision trees

**Why no normalization?** Tree-based models are invariant to monotonic transformations.

### Pattern 3: Dimensionality Reduction Pipeline

For high-dimensional data:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
pca_recipe = (recipe()
    # 1. Handle missing data
    .step_impute_median(all_numeric_predictors())
    .step_impute_mode(all_nominal_predictors())

    # 2. Remove zero-variance and highly correlated
    .step_zv()
    .step_select_corr(outcome='target', threshold=0.9, method='multicollinearity')

    # 3. Normalize (required for PCA!)
    .step_normalize(all_numeric_predictors())

    # 4. PCA
    .step_pca(all_numeric_predictors(), num_comp=10)

    # 5. Encode categoricals
    .step_dummy(all_nominal_predictors()))
```

**Use with:** Linear models with many correlated features, visualization

### Pattern 4: Feature Selection Pipeline

For interpretability and performance:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=50, random_state=42)

feature_selection_recipe = (recipe()
    # 1. Handle missing data
    .step_impute_median(all_numeric_predictors())
    .step_impute_mode(all_nominal_predictors())

    # 2. Remove constant and nearly constant
    .step_zv()
    .step_nzv()

    # 3. Remove highly correlated
    .step_select_corr(outcome='target', threshold=0.9, method='multicollinearity')

    # 4. Normalize
    .step_normalize(all_numeric_predictors())

    # 5. Select top features (uses time series CV by default)
    .step_select_permutation(outcome='target', model=rf, top_n=20)

    # 6. Encode categoricals
    .step_dummy(all_nominal_predictors()))
```

**Use with:** Any model when you need interpretability or have too many features

### Pattern 5: Time Series Feature Engineering

For forecasting models:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
time_series_recipe = (recipe()
    # 1. Create date features
    .step_date('date', features=['month', 'dow', 'quarter', 'year'])

    # 2. Add holiday indicators
    .step_holiday('date', country='US')

    # 3. Remove original date column
    .step_rm(['date'])

    # 4. Handle missing
    .step_impute_median(all_numeric_predictors())

    # 5. Normalize
    .step_normalize(all_numeric_predictors())

    # 6. Encode new categorical date features
    .step_dummy(all_nominal_predictors()))
```

**Use with:** Time series models using exogenous variables (ARIMA, Prophet)

### Pattern 6: Polynomial Features for Non-Linear Relationships

For linear models with non-linear patterns:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
poly_recipe = (recipe()
    # 1. Handle missing
    .step_impute_median(all_numeric_predictors())

    # 2. Create polynomial features
    .step_poly(['temperature', 'pressure'], degree=2)

    # 3. Create interactions
    .step_interact([('price', 'quantity')])

    # 4. Normalize all numeric (including polynomial terms)
    .step_normalize(all_numeric_predictors())

    # 5. Encode categoricals
    .step_dummy(all_nominal_predictors()))
```

**Use with:** Linear regression when relationships are non-linear

### Pattern 7: Robust Preprocessing for Outliers

When data has outliers:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
robust_recipe = (recipe()
    # 1. Handle missing
    .step_impute_median(all_numeric_predictors())  # Median is robust

    # 2. Remove extreme outliers
    .step_outlier(method='iqr', strategy='cap', factor=3.0)

    # 3. Use robust transformations
    .step_boxcox()  # Normalize skewed distributions

    # 4. Robust scaling (median and IQR instead of mean and SD)
    .step_range(min_val=0, max_val=1)  # Alternative to normalize

    # 5. Encode categoricals
    .step_dummy(all_nominal_predictors()))
```

**Use with:** Data with outliers, skewed distributions

---

## Per-Group Recipe Preparation

When modeling multiple groups (e.g., stores, regions), you can prepare separate recipes per group:

### Basic Per-Group Preprocessing

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg

rec = recipe().step_normalize().step_pca(num_comp=5)

wf = workflow().add_recipe(rec).add_model(linear_reg())

# Each group gets its own PreparedRecipe
nested_fit = wf.fit_nested(
    data,
    group_col='store_id',
    per_group_prep=True,      # Enable per-group preparation
    min_group_size=50         # Groups < 50 use global recipe
)
```

### When to Use Per-Group Preprocessing

✓ Groups have different data distributions (e.g., premium vs budget stores)
✓ PCA components should be group-specific
✓ Feature selection should vary by group
✓ Different groups need different preprocessing

**Example:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
# Store A (premium): High variance in luxury features
# Store B (budget): High variance in basic features

# With per_group_prep=True:
# Store A PCA focuses on luxury feature variance
# Store B PCA focuses on basic feature variance

nested_fit = wf.fit_nested(
    sales_data,
    group_col='store_type',
    per_group_prep=True
)
```

### Comparing Features Across Groups

```python title="Illustrative: NameError. NameError: name 'nested_fit' is not defined"
# After fitting with per_group_prep=True
feature_comparison = nested_fit.get_feature_comparison()
print(feature_comparison)
```

**Output:**
```
           group  num_features  feature_overlap_pct  features
0         Store_A            15                 80.0  x1, x2, ...
1         Store_B            12                 75.0  x1, x3, ...
```

### Small Group Handling

Groups smaller than `min_group_size` automatically fall back to global recipe:

```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
nested_fit = wf.fit_nested(
    data,
    group_col='store_id',
    per_group_prep=True,
    min_group_size=100  # Groups < 100 use global recipe
)

# Warning logged:
# "Group 'Store_X' has 45 samples < min_group_size (100). Using global recipe."
```

**See Also:** COMPLETE_PANEL_GROUPED_GUIDE.md for comprehensive per-group preprocessing documentation.

---

## Recent Recipe Enhancements

### Enhancement 1: Datetime Exclusion (2025-11-09)

`step_dummy()` and discretization steps now automatically exclude datetime columns:

**Before:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_dummy(columns=['category'])
# Error: formula parser error on datetime columns during bake()
```

**After (2025-11-09):**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_dummy(columns=['category'])
# Automatically skips datetime columns ✓
```

**Affected Steps:**
- `step_dummy()`
- `step_discretize()`
- `step_cut()`

### Enhancement 2: Infinity Handling (2025-11-09)

`step_naomit()` now removes rows with ±Inf values:

**Before:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_naomit()
# Only removed NaN, kept ±Inf
```

**After (2025-11-09):**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_naomit()
# Removes both NaN and ±Inf ✓
```

### Enhancement 3: Selector Support for Reduction Steps (2025-11-09)

Reduction steps now support selector functions:

**Before:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_ica(['x1', 'x2', 'x3'], num_comp=2)  # Manual column list
```

**After (2025-11-09):**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from py_recipes import all_numeric_predictors

rec = recipe().step_ica(all_numeric_predictors(), num_comp=2)  # ✓ Selectors work!
```

**Affected Steps:**
- `step_ica()`
- `step_kpca()`
- `step_pls()`

### Enhancement 4: step_poly() Column Name Fix (2025-11-09)

Polynomial features now use safe column names:

**Before:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_poly(['price'], degree=2)
# Created columns: price^2, price^3
# Formula parser error: Cannot perform 'xor' with dtype [float64]
```

**After (2025-11-09):**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_poly(['price'], degree=2)
# Creates columns: price_pow_2, price_pow_3 ✓
# No formula parser errors!
```

---

## Performance Optimization

### Tip 1: Remove Unnecessary Steps

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Slow - unnecessary steps
rec = (recipe()
    .step_normalize()  # Normalizes all
    .step_pca(num_comp=50)  # Then does PCA
    .step_normalize())  # Normalizes again (unnecessary!)

# Fast - remove redundant normalize
rec = (recipe()
    .step_normalize()
    .step_pca(num_comp=50))
```

### Tip 2: Filter Early

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Slow - processes then filters
rec = (recipe()
    .step_normalize()
    .step_pca(num_comp=50)
    .step_naomit())  # Drop incomplete rows at end

# Fast - filter first
rec = (recipe()
    .step_naomit()  # Drop incomplete rows early
    .step_normalize()
    .step_pca(num_comp=50))
```

### Tip 3: Use Appropriate PCA Components

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Slow - too many components
rec = recipe().step_pca(num_comp=100)

# Fast - only what you need
rec = recipe().step_pca(num_comp=10)

# Best - use explained variance
rec = recipe().step_pca(threshold=0.95)  # 95% variance explained
```

### Tip 4: Avoid Recomputation

```python title="Illustrative: syntax. expected an indented block after 'for' statement on line 7"
# Slow - baking repeatedly
for i in range(100):
    processed = prepped.bake(new_data)  # Same data baked 100 times

# Fast - bake once
processed = prepped.bake(new_data)
for i in range(100):
    # Use processed
```

### Tip 5: Cache Prepared Recipes

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
import pickle

# Prepare once
prepped = recipe().step_normalize().prep(train)

# Save for reuse
with open('prepped_recipe.pkl', 'wb') as f:
    pickle.dump(prepped, f)

# Load later
with open('prepped_recipe.pkl', 'rb') as f:
    prepped = pickle.load(f)

# Use immediately
test_processed = prepped.bake(test)
```

### Tip 6: Use Vectorized Operations in step_mutate()

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Slow - string operations
rec = recipe().step_mutate('new_col = str(price) + "_dollars"')

# Fast - vectorized numeric operations
rec = recipe().step_mutate('price_squared = price ** 2')
```

### Tip 7: Parallelize Imputation for Large Datasets

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# For very large datasets with many missing values
rec = (recipe()
    .step_impute_bag()  # Use all CPU cores
    .step_normalize())
```

---

## Debugging Recipes

### Technique 1: Inspect Prepared Recipe

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_normalize().step_pca(num_comp=5)
prepped = rec.prep(train)

# Inspect learned parameters
print("Normalization means:", prepped.steps[0].means_)
print("Normalization stds:", prepped.steps[0].sds_)
print("PCA components shape:", prepped.steps[1].pca_.components_.shape)
```

### Technique 2: Bake Intermediate Steps

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    .step_normalize()
    .step_pca(num_comp=5)
    .step_dummy(columns=['category']))

prepped = rec.prep(train)

# Bake after each step
after_normalize = prepped.steps[0].bake(train)
print("After normalize:", after_normalize.head())

# Continue through pipeline
# (Note: This is conceptual; actual implementation may differ)
```

### Technique 3: Use WorkflowFit.extract_preprocessed_data()

```python title="Illustrative: NameError. NameError: name 'train' is not defined"
from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg

rec = recipe().step_normalize().step_pca(num_comp=5)
wf = workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(train)

# See exactly what the model receives
preprocessed = fit.extract_preprocessed_data(train)
print("Model sees:", preprocessed.head())
print("Columns:", preprocessed.columns.tolist())
```

### Technique 4: Check Column Counts

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_normalize().step_pca(num_comp=5).step_dummy(columns=['category'])
prepped = rec.prep(train)
result = prepped.bake(train)

print(f"Original columns: {train.shape[1]}")
print(f"After recipe: {result.shape[1]}")
print(f"Columns: {result.columns.tolist()}")
```

### Technique 5: Validate Transformations

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Check normalization worked
rec = recipe().step_normalize()
prepped = rec.prep(train)
normalized = prepped.bake(train)

for col in normalized.select_dtypes(include=[np.number]).columns:
    print(f"{col}: mean={normalized[col].mean():.4f}, std={normalized[col].std():.4f}")
    # Should be close to mean=0, std=1
```

---

## Advanced Techniques

### Technique 1: Custom Transformations with step_mutate()

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Business logic transformations
rec = (recipe()
    .step_mutate('revenue = price * quantity')
    .step_mutate('profit = revenue - cost')
    .step_mutate('margin = profit / revenue')
    .step_mutate('is_profitable = profit > 0'))
```

### Technique 2: Conditional Preprocessing

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Different preprocessing for different models
from py_workflows import workflow
from py_parsnip import linear_reg, rand_forest

# Recipe for linear model (needs normalization)
linear_recipe = recipe().step_normalize().step_dummy(columns=['category'])
linear_wf = workflow().add_recipe(linear_recipe).add_model(linear_reg())

# Recipe for tree model (no normalization)
tree_recipe = recipe().step_dummy(columns=['category'])
tree_wf = workflow().add_recipe(tree_recipe).add_model(rand_forest().set_mode('regression'))
```

### Technique 3: Multi-Stage Feature Engineering

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (recipe()
    # Stage 1: Basic transformations
    .step_log(['price', 'volume'], offset=1)
    .step_sqrt(['area'])

    # Stage 2: Derived features
    .step_mutate('price_per_sqft = price / area')

    # Stage 3: Polynomial expansion
    .step_poly(['price_per_sqft'], degree=2)

    # Stage 4: Dimensionality reduction
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), num_comp=10)

    # Stage 5: Encoding
    .step_dummy(all_nominal_predictors()))
```

### Technique 4: Domain-Specific Recipes

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Financial data preprocessing
financial_recipe = (recipe()
    .step_log(['price', 'volume', 'market_cap'], offset=1)  # Log-transform
    .step_mutate('pe_ratio = price / earnings')
    .step_mutate('debt_ratio = debt / equity')
    .step_normalize(all_numeric_predictors())
    .step_select_corr(outcome='price', threshold=0.9, method='multicollinearity'))  # Remove multicollinearity

# Text data preprocessing
text_recipe = (recipe()
    .step_mutate('word_count = len(text.split())')
    .step_mutate('char_count = len(text)')
    .step_dummy(['category', 'author']))
```

### Technique 5: Recipe Reuse Across Projects

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Define standard recipes for your organization
def standard_linear_recipe():
    return (recipe()
        .step_impute_median(all_numeric_predictors())
        .step_impute_mode(all_nominal_predictors())
        .step_normalize(all_numeric_predictors())
        .step_dummy(all_nominal_predictors()))

def standard_tree_recipe():
    return (recipe()
        .step_impute_median(all_numeric_predictors())
        .step_impute_mode(all_nominal_predictors())
        .step_dummy(all_nominal_predictors()))

# Use across projects
rec = standard_linear_recipe()
wf = workflow().add_recipe(rec).add_model(linear_reg())
```

---

## Troubleshooting

### Issue 1: "KeyError: Column not found"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_normalize(['x1', 'x2'])
prepped = rec.prep(train)
# KeyError: 'x2' not found
```

**Cause:** Column doesn't exist in training data.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
# Check column names
print(train.columns.tolist())

# Use correct names or selectors
rec = recipe().step_normalize(all_numeric_predictors())
```

### Issue 2: "Cannot perform 'xor' with dtype [float64]"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_poly(['price'], degree=2)
# FormulaError: Cannot perform 'xor'
```

**Cause:** Column names had `^` character which the formula parser interpreted as XOR.

**Solution:**
```python
# Upgrade to latest version (has automatic fix)
# Or use I() in formula instead:
'sales ~ price + I(price**2)'
```

### Issue 3: Test Data Missing Categorical Levels

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_dummy(columns=['category'])
prepped = rec.prep(train)  # Train has levels: A, B, C
result = prepped.bake(test)  # Test has levels: A, B (missing C)
# Missing column for level C
```

**Cause:** Test data doesn't have all training levels.

**Solution:**
This is actually handled automatically! Missing levels get zero columns.
```python
# Handled by forge() internally
# Missing level columns are filled with 0
```

### Issue 4: Inf Values Not Removed

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_naomit()
# Still have ±Inf in result
```

**Cause:** Old version before 2025-11-09 enhancement.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Upgrade to latest version (automatically removes Inf)
# Or manually (first run `df = df.replace([np.inf, -np.inf], np.nan)`):
rec = (recipe()
    .step_naomit())
```

### Issue 5: PCA Not Working with Selectors

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_pca(all_numeric_predictors(), num_comp=5)
# Error: TypeError
```

**Cause:** Old version before 2025-11-09 enhancement for `step_pca()` specifically, or using `step_ica()`, `step_kpca()`, `step_pls()` without explicit columns.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Upgrade to latest version
# Or list columns explicitly:
rec = recipe().step_pca(['x1', 'x2', 'x3'], num_comp=2)
```

### Issue 6: Date Columns Causing Dummy Encoding Errors

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_dummy(columns=['category'])
# Error on datetime columns
```

**Cause:** Old version before 2025-11-09 enhancement.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Upgrade to latest version (automatically excludes datetime)
# Or manually remove dates first:
rec = (recipe()
    .step_rm(['date_column'])
    .step_dummy(all_nominal_predictors()))
```

### Issue 7: Recipe Not Applied to Test Data

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
prepped = rec.prep(train)
test_processed = prepped.bake(test)
# Test data looks wrong
```

**Cause:** Not using same prepped recipe.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
# Ensure you bake with the SAME prepped recipe
prepped = rec.prep(train)  # Fit on train
train_processed = prepped.bake(train)
test_processed = prepped.bake(test)  # Same prepped object!
```

### Issue 8: Memory Issues with Large Datasets

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_pca(num_comp=100)
# MemoryError
```

**Cause:** Too many PCA components or large dataset.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Reduce components
rec = recipe().step_pca(num_comp=10)

# Or use incremental PCA
rec = recipe().step_pca(threshold=0.95)  # Keep 95% variance

# Or filter first
rec = (recipe()
    .step_select_corr(threshold=0.9, outcome='y')  # Remove correlated
    .step_pca(num_comp=10))
```

---

## Summary

You've learned:

✓ **When to use recipes vs formulas** - Guidelines for choosing approach
✓ **Recipe lifecycle** - prep() learns, bake() applies
✓ **184 recipe step methods** - Complete reference across 8+ categories
✓ **Selector functions** - Apply steps to multiple columns efficiently
✓ **7 common patterns** - Standard, tree-based, PCA, feature selection, time series, polynomial, robust
✓ **Per-group preprocessing** - Separate recipes per group for heterogeneous data
✓ **Recent enhancements** - Datetime exclusion, infinity handling, selector support, step_poly() fix
✓ **Performance optimization** - 7 tips for faster preprocessing
✓ **Debugging techniques** - 5 methods to inspect and validate recipes
✓ **Advanced techniques** - Custom transformations, conditional preprocessing, domain-specific recipes
✓ **Troubleshooting** - 8 common issues with solutions

**Next Guide:** RESAMPLING_GUIDE.md - Cross-validation and evaluation strategies

---

**Recipe Statistics:**
- **Total Steps:** 140 across 79 step files
- **Recipe tests:** 203 test files under `tests/test_recipes/`
- **Selector Functions:** 8 built-in selectors
- **New Step Categories:** Causal selection (PCMCI, VARLiNGAM, Granger), genetic selection (NSGA-II), ensemble selection, regime detection

**Code References:**
- Recipe implementation: `py_recipes/recipe.py`
- All 184 step methods: `py_recipes/steps/` directory
- Step tests: `tests/test_recipes/` (203 test files)
- Per-group preprocessing: `py_workflows/workflow.py:121-179, 255-311, 392-543, 1023-1113`
- Recent enhancements: CLAUDE.md "Recipe Enhancements (2025-11-09)" section

**Related Guides:**
- COMPLETE_RECIPE_REFERENCE.md - Detailed documentation for all 184 step methods
- GETTING_STARTED_GUIDE.md - Basic recipe usage examples
- COMPLETE_PANEL_GROUPED_GUIDE.md - Per-group preprocessing deep dive
- TROUBLESHOOTING_GUIDE.md - Common recipe issues and solutions
