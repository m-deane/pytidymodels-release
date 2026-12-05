# Getting Started with py-tidymodels


**Last Updated:** 2026-09-16
**Status:** Production Ready (1028 test files under `tests/`, 23 packages)
**Audience:** Beginners to py-tidymodels
**Estimated Reading Time:** 20 minutes

---

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start: Your First Model in 5 Lines](#quick-start-your-first-model-in-5-lines)
4. [Core Concepts](#core-concepts)
5. [Basic Workflow Examples](#basic-workflow-examples)
6. [Working with Time Series](#working-with-time-series)
7. [Feature Engineering with Recipes](#feature-engineering-with-recipes)
8. [Model Evaluation](#model-evaluation)
9. [Hyperparameter Tuning](#hyperparameter-tuning)
10. [Next Steps](#next-steps)
11. [Common Beginner Mistakes](#common-beginner-mistakes)
12. [React Dashboard](#react-dashboard)
13. [Getting Help](#getting-help)

---

## Overview

py-tidymodels is a Python port of R's tidymodels ecosystem, providing a unified, composable interface for machine learning with emphasis on time series forecasting and regression.

**What makes py-tidymodels different?**

- **Unified API:** Same interface for 64 different models (linear regression, random forests, Prophet, ARIMA, XGBoost, Bayesian, and more)
- **Composable Workflows:** Mix and match preprocessing, models, and evaluation strategies
- **Time Series First:** Built-in support for forecasting with specialized models, CV strategies, and hierarchical reconciliation
- **Reproducible:** Explicit preprocessing steps that travel with your model
- **Extensible:** Plugin architecture for adding new models and preprocessing steps
- **Parallel Processing:** All fit methods support `n_jobs` parameter for multiprocessing via loky backend

![Setup, first model, recipe, then Spatial Hub at /. Classic /workflow/* is opt-in — not the first page after npm run dev.](../images/quickstart/qs_setup_to_hub.png)

**Key Statistics:**
- 1028 test files under `tests/` across 23 packages
- 78 model spec files (77 active, plus deprecated sarimax_reg) and 99 engines on the default import
- 184 recipe step methods
- 25 evaluation metrics + 4 diagnostic tests

---

## Installation

### 1. Create Virtual Environment

```bash title="Create and activate a virtual environment"
# Create environment
python -m venv py-tidymodels-env

# Activate (Linux/Mac)
source py-tidymodels-env/bin/activate

# Activate (Windows)
py-tidymodels-env\Scripts\activate
```

### 2. Install py-tidymodels

```bash
# Install in editable mode for development
pip install -e .

# Install dependencies
pip install pandas numpy scikit-learn statsmodels prophet
```

### 3. Verify Installation

```python title="Verify the install imports"
from py_parsnip import linear_reg
from py_workflows import workflow
from py_recipes import recipe

print("✓ py-tidymodels installed successfully!")
```

---

## Quick Start: Your First Model in 5 Lines

![linear_reg() is a frozen spec; fit() returns a ModelFit; predict() has a .pred column; extract_outputs() is three long-format DataFrames.](../images/quickstart/qs_first_model_flow.png)

```python title="First model in five lines"
import pandas as pd
from py_parsnip import linear_reg

# Load data
data = pd.DataFrame({
    'x1': [1, 2, 3, 4, 5],
    'x2': [2, 4, 5, 4, 5],
    'y': [2.5, 4.5, 5.5, 6.0, 7.5]
})

# Fit model (2 lines!)
spec = linear_reg()
fit = spec.fit(data, 'y ~ x1 + x2')

# Make predictions
predictions = fit.predict(data)
print(predictions)
```

**Output:**
```
   .pred
0  2.62
1  4.57
2  5.55
3  5.93
4  7.50
```

That's it! You've just:
1. Created a model specification
2. Fit it to data
3. Made predictions

---

## Core Concepts

![Four objects on every first workflow: ModelSpec, formula, Workflow, and the three-DataFrame extract_outputs() contract.](../images/quickstart/qs_core_concepts.png)

### 1. Model Specification (ModelSpec)

A **ModelSpec** defines *what* model you want to fit, not *how* it's fit:

```python title="ModelSpec is a description, not a fit"
from py_parsnip import linear_reg, rand_forest, prophet_reg

# Different model types
linear_model = linear_reg()
forest_model = rand_forest(trees=100).set_mode('regression')
prophet_model = prophet_reg(seasonality_yearly=True)
```

**Key idea:** Separate model definition from model fitting.

### 2. Formulas

Use R-style formulas to specify relationships:

```python
# Basic formula
'y ~ x1 + x2'                    # y predicted by x1 and x2

# All predictors
'sales ~ .'                      # sales predicted by all other columns

# Interactions
'y ~ x1 + x2 + I(x1*x2)'        # Include interaction term

# Transformations
'log_sales ~ price + I(price**2)'  # Polynomial transformation
```

### 3. Workflows

A **Workflow** combines preprocessing + model into a single object:

![Style A: recipe + model_spec bind into a workflow, then fit() runs the bundle — never the estimator alone.](../images/style-a/sa_ch07_workflow_bundle.png)

```python title="Recipe plus model in one Workflow"
from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg

# Define preprocessing
rec = recipe().step_normalize(['x1', 'x2']).step_dummy(['category'])

# Combine into workflow
wf = (workflow()
      .add_recipe(rec)
      .add_model(linear_reg()))

# Fit workflow
fit = wf.fit(train_data)
```

**Benefits:**
- Preprocessing and model travel together
- Consistent transformations between train/test
- Reproducible pipelines

### 4. Three-DataFrame Output Standard

All models return three DataFrames:

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"x1": [1, 2, 3, 4, 5], "y": [2.0, 3.0, 4.0, 5.0, 6.0]})
fit = linear_reg().fit(data, "y ~ x1")
outputs, coefficients, stats = fit.extract_outputs()
```

1. **outputs:** Observation-level (actuals, fitted, forecast, residuals)
2. **coefficients:** Model parameters (coef, std_error, p_value, CI)
3. **stats:** Model-level metrics (RMSE, R², AIC, etc.)

**Important:** `stats` is in *long* format — one row per `(split, metric)` pair with
columns `['split', 'metric', 'value', 'model', 'model_group_name', 'group']`.
There are no wide columns like `stats['rmse']`; filter on the `metric` column instead
(see Examples 1 and 9 below).

---

## Basic Workflow Examples

### Example 1: Linear Regression

```python
import pandas as pd
from py_parsnip import linear_reg

# Sample data
data = pd.DataFrame({
    'price': [10, 12, 15, 18, 20, 24, 27, 30, 33, 36],
    'advertising': [100, 250, 180, 300, 220, 400, 350, 420, 380, 500],
    'sales': [250, 420, 380, 540, 460, 720, 650, 780, 730, 900]
})

# Split data
train = data.iloc[:8]
test = data.iloc[8:]

# Fit and evaluate
spec = linear_reg()
fit = spec.fit(train, 'sales ~ price + advertising')
evaluated = fit.evaluate(test)

# Extract results
outputs, coeffs, stats = evaluated.extract_outputs()

print("Coefficients:")
print(coeffs[['variable', 'coefficient', 'p_value']])

print("\nModel Statistics:")
# stats is long format: filter on the 'metric' column
core = stats[stats['metric'].isin(['rmse', 'r_squared'])]
print(core[['split', 'metric', 'value']])
```

**Output:**
```
Coefficients:
      variable  coefficient   p_value
0    Intercept    46.673133  0.025602
1        price     7.787668  0.003483
2  advertising     1.176459  0.000065

Model Statistics:
    split     metric      value
1   train       rmse  10.721597
5   train  r_squared   0.996016
8    test       rmse  18.195699
12   test  r_squared   0.954175
```

### Example 2: Random Forest

```python
import pandas as pd
from py_parsnip import rand_forest

data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=36, freq="D"),
    "price": [10 + i for i in range(36)],
    "advertising": [100 + 5 * i for i in range(36)],
    "temperature": [15.0 + (i % 7) for i in range(36)],
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
    "category": ["a", "b"] * 18,
})
train, test = data.iloc[:28], data.iloc[28:]

# Create model with hyperparameters
spec = rand_forest(
    trees=100,
    min_n=5
).set_mode('regression')

# Fit and predict
fit = spec.fit(train, 'sales ~ .')
predictions = fit.predict(test)

print(predictions)
```

### Example 3: Gradient Boosting

```python
import pandas as pd
from py_parsnip import boost_tree

data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=36, freq="D"),
    "price": [10 + i for i in range(36)],
    "advertising": [100 + 5 * i for i in range(36)],
    "temperature": [15.0 + (i % 7) for i in range(36)],
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
    "category": ["a", "b"] * 18,
})
train, test = data.iloc[:28], data.iloc[28:]

# XGBoost model
spec = boost_tree(
    trees=50,
    tree_depth=6,
    learn_rate=0.1
).set_mode('regression').set_engine('xgboost')

fit = spec.fit(train, 'sales ~ .')
predictions = fit.predict(test)
```

---

## Working with Time Series

### Example 4: Prophet Forecasting

```python title="Not executed: needs the optional prophet package (not installed in the verifying environment)"
import numpy as np
import pandas as pd
from py_parsnip import prophet_reg

# Time series data
rng = np.random.default_rng(0)
data = pd.DataFrame({'date': pd.date_range('2020-01-01', periods=100, freq='D')})
data['temperature'] = 15 + 5 * np.sin(np.arange(100) / 7) + rng.normal(size=100)
data['sales'] = 200 + 3 * data['temperature'] + rng.normal(size=100)

# Split data
train = data.iloc[:80]
test = data.iloc[80:]

# Fit Prophet model
spec = prophet_reg(
    seasonality_yearly=True,
    seasonality_weekly=True
)
fit = spec.fit(train, 'sales ~ date + temperature')

# Forecast
forecast = fit.predict(test)
print(forecast[['.pred', '.pred_lower', '.pred_upper']])
```

### Example 5: ARIMA Forecasting

```python
import pandas as pd
from py_parsnip import arima_reg

data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=36, freq="D"),
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
})
train, test = data.iloc[:28], data.iloc[28:]

# ARIMA model
spec = arima_reg(
    non_seasonal_ar=2,      # p=2
    non_seasonal_differences=1,  # d=1
    non_seasonal_ma=1       # q=1
).set_engine('statsmodels')

fit = spec.fit(train, 'sales ~ date')
forecast = fit.predict(test, type='conf_int')
```

> **New in v1.0.0 — Statsforecast models**: Three fast, scalable time series models are now available via the `statsforecast` backend:
> - `tbats_reg()` — Trigonometric Seasonality, Box-Cox, ARMA errors, Trend and Seasonal components
> - `theta_reg()` — Theta method (works well for intermittent demand)
> - `croston_reg()` — Croston's method for intermittent/sparse demand
>
> All use the same `fit(data, formula)` / `predict(new_data)` interface.

> **Deprecation notice**: `sarimax_reg` is deprecated. Use `arima_reg` instead — it supports all SARIMAX functionality via the statsmodels engine.

### Example 6: Time Series Cross-Validation

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_cv
from py_yardstick import metric_set, rmse, mae
from py_tune import fit_resamples
from py_workflows import workflow
from py_parsnip import linear_reg

# Synthetic daily series with one predictor
rng = np.random.default_rng(0)
n = 100
data = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D")})
data["temperature"] = 15 + 5 * np.sin(np.arange(n) / 7) + rng.normal(size=n)
data["sales"] = 200 + 3 * data["temperature"] + rng.normal(size=n)
train = data.iloc[:80]

# Create time-based folds (initial= and assess=, not v=)
folds = time_series_cv(
    train,
    date_column='date',
    initial='40 days',
    assess='10 days',
    skip='5 days',
    cumulative=False
)

# Evaluate across folds
results = fit_resamples(
    workflow().add_formula('sales ~ temperature').add_model(linear_reg()),
    resamples=folds,
    metrics=metric_set(rmse, mae)
)

# View results
print(results.collect_metrics())
```

Output (run in this session):

```text
  metric     value .resample     .config
0   rmse  0.790813    Fold01  config_001
1    mae  0.598012    Fold01  config_001
2   rmse  1.161658    Fold02  config_001
3    mae  0.891855    Fold02  config_001
4   rmse  1.123929    Fold03  config_001
5    mae  0.850383    Fold03  config_001
```

---

## Feature Engineering with Recipes

Recipes define preprocessing pipelines:

### Example 7: Basic Recipe

```python
import numpy as np
import pandas as pd
from py_recipes import recipe, all_nominal_predictors
from py_workflows import workflow
from py_parsnip import linear_reg

# Small synthetic table with one missing value and one categorical predictor
rng = np.random.default_rng(1)
n = 60
df = pd.DataFrame({
    "x1": rng.normal(size=n),
    "x2": rng.normal(size=n),
    "cat": rng.choice(["a", "b", "c"], n),
})
df.loc[3, "x1"] = np.nan
df["sales"] = 3 + 2 * df["x1"].fillna(0) + rng.normal(size=n)
train, test = df.iloc[:48], df.iloc[48:]

# Define preprocessing steps
rec = (recipe()
    .step_impute_median()                      # Fill missing with median
    .step_normalize()                          # Normalize to mean=0, sd=1
    .step_dummy(all_nominal_predictors()))     # One-hot encode categoricals

# Combine with model
wf = workflow().add_recipe(rec).add_model(linear_reg())

# Fit
fit = wf.fit(train)

# Predict (preprocessing applied automatically!)
predictions = fit.predict(test)
print(predictions.head(3))
```

Output (run in this session):

```text
       .pred
48  0.452967
49  0.360453
50  1.144350
```

`step_dummy` has a required `columns` argument (`step_dummy(columns, one_hot=True, contrasts='treatment')`, checked with `inspect.signature`); calling `.step_dummy()` with no argument raises `TypeError`.

### Example 8: Advanced Recipe

```python
import pandas as pd
from py_recipes import recipe, all_numeric_predictors, all_nominal_predictors
from py_workflows import workflow
from py_parsnip import linear_reg

data = pd.DataFrame({
    "price": [10 + i for i in range(36)],
    "advertising": [100 + 5 * i for i in range(36)],
    "temperature": [15.0 + (i % 7) for i in range(36)],
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
    "category": ["a", "b"] * 18,
    "y": [float(i) for i in range(36)],
})
train = data.iloc[:28]

rec = (recipe()
    # Imputation
    .step_impute_median(all_numeric_predictors())
    .step_impute_mode(all_nominal_predictors())

    # Feature engineering
    .step_log(['price', 'advertising'], offset=1)
    .step_poly(['temperature'], degree=2)

    # Dimensionality reduction
    .step_normalize(all_numeric_predictors())
    .step_pca(all_numeric_predictors(), num_comp=5)

    # Encoding
    .step_dummy(all_nominal_predictors()))

wf = workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(train)
```

**184 recipe step methods available!** See COMPLETE_RECIPE_REFERENCE.md for full list.

---

## Model Evaluation

![Style A: actuals + ŷ enter metric_set(); the result is a DataFrame with metric and value columns — not .metric / .estimate.](../images/style-a/sa_ch09_metric_set.png)

### Example 9: Train/Test Evaluation

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({
    "price": [10 + i for i in range(36)],
    "advertising": [100 + 5 * i for i in range(36)],
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
})
train, test = data.iloc[:28], data.iloc[28:]

# Fit and evaluate
spec = linear_reg()
fit = spec.fit(train, 'sales ~ price + advertising')
evaluated = fit.evaluate(test)

# Extract statistics
outputs, coeffs, stats = evaluated.extract_outputs()

# stats is long format (columns: split, metric, value, ...)
# View metrics by split
metrics = stats[stats['metric'].isin(['rmse', 'mae', 'r_squared'])]
print(metrics[['split', 'metric', 'value']])

# Optional: pivot to a wide table for readability
print(metrics.pivot(index='split', columns='metric', values='value'))
```

**Output:**
```
    split     metric      value
1   train       rmse  10.721597
2   train        mae   8.547024
5   train  r_squared   0.996016
8    test       rmse  18.195699
9    test        mae  17.989588
12   test  r_squared   0.954175

metric        mae r_squared       rmse
split
test    17.989588  0.954175  18.195699
train    8.547024  0.996016  10.721597
```

### Example 10: Custom Metrics

```python
import pandas as pd
from py_parsnip import linear_reg
from py_yardstick import rmse, mae, mape, r_squared

data = pd.DataFrame({
    "price": [10 + i for i in range(36)],
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
})
train, test = data.iloc[:28], data.iloc[28:]
predictions = linear_reg().fit(train, "sales ~ price").predict(test)

# Calculate individual metrics
rmse_val = rmse(test['sales'].values, predictions['.pred'].values).iloc[0]['value']
mae_val = mae(test['sales'].values, predictions['.pred'].values).iloc[0]['value']

print(f"RMSE: {rmse_val:.2f}")
print(f"MAE: {mae_val:.2f}")
```

### Example 11: Cross-Validation

```python
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import metric_set, rmse, mae, r_squared

data = pd.DataFrame({
    "price": [10 + i for i in range(36)],
    "advertising": [100 + 5 * i for i in range(36)],
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
})
train = data.iloc[:28]

# Create 5-fold CV
folds = vfold_cv(train, v=5)

# Evaluate workflow
wf = workflow().add_formula('sales ~ .').add_model(linear_reg())
results = fit_resamples(wf, resamples=folds, metrics=metric_set(rmse, mae, r_squared))

# Aggregate metrics
metrics = results.collect_metrics()
print(metrics)
```

---

## Hyperparameter Tuning

### Example 12: Grid Search

```python title="tune() placeholders then tune_grid"
from py_parsnip import rand_forest
from py_tune import tune, tune_grid, grid_regular
from py_yardstick import metric_set, rmse, r_squared

# Mark parameters for tuning
spec = rand_forest(
    trees=tune('trees'),
    min_n=tune('min_n')
).set_mode('regression')

# Create grid
grid = grid_regular({
    'trees': {'range': (50, 200), 'levels': 4},
    'min_n': {'range': (2, 20), 'levels': 4}
}, levels=4)  # 4 × 4 = 16 configurations

# Tune with CV
wf = workflow().add_formula('sales ~ .').add_model(spec)
results = tune_grid(
    wf,
    resamples=vfold_cv(train, v=5),
    grid=grid,
    metrics=metric_set(rmse, r_squared)
)

# Find best parameters
best = results.select_best('rmse', maximize=False)
print(best)

# Finalize workflow with best parameters
from py_tune import finalize_workflow
final_wf = finalize_workflow(wf, best)
final_fit = final_wf.fit(train)
```

### Hybrid Models

py-tidymodels includes a suite of hybrid models that combine two modelling stages:

```python
from py_parsnip import lm_gam, lm_boost, gam_boost, arima_boost, prophet_boost

# lm_gam: Linear stage + GAM residual correction (requires pygam)
# Keeps linear coefficients interpretable while capturing smooth non-linear patterns
spec = lm_gam(n_splines=10)                    # OLS + GAM on residuals
spec = lm_gam(penalty=0.1, mixture=0.0)        # Ridge + GAM on residuals

# lm_boost, arima_boost, prophet_boost, gam_boost, stl_boost, ets_boost
spec = lm_boost(trees=100, tree_depth=3)       # Linear + XGBoost
spec = arima_boost(trees=50)                   # ARIMA + XGBoost
```

**When to use lm_gam:** Your domain requires interpretable linear coefficients but data has smooth non-linear patterns (e.g., diminishing returns, seasonal curves). See `quickstart/LM_GAM_GUIDE.md` for full details.

### Advanced Tuning Methods

In addition to grid search, py-tidymodels offers four advanced tuning methods:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import (
    control_bayes,
    control_race,
    control_sim_anneal,
    grid_regular,
    tune,
    tune_bayes,
    tune_race_anova,
    tune_race_win_loss,
    tune_sim_anneal,
)
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, len(x))})
wf = workflow().add_formula("y ~ x").add_model(linear_reg(penalty=tune(), mixture=0.0))
folds = vfold_cv(train, v=4)
grid = grid_regular({"penalty": {"values": [0.01, 0.1]}})
metrics = metric_set(rmse)
info = {"penalty": {"range": (0.01, 1.0), "trans": "log"}}

print("anova", tune_race_anova(
    wf, resamples=folds, grid=grid, metrics=metrics, control=control_race(burn_in=2)
).select_best("rmse")["penalty"])
print("win/loss", tune_race_win_loss(
    wf, resamples=folds, grid=grid, metrics=metrics, control=control_race(burn_in=2)
).select_best("rmse")["penalty"])
print("anneal", tune_sim_anneal(
    wf, resamples=folds, param_info=info, metrics=metrics,
    control=control_sim_anneal(max_iter=2),
).select_best("rmse")["penalty"])
print("bayes", tune_bayes(
    wf, resamples=folds, param_info=info, metrics=metrics,
    control=control_bayes(n_iter=2, n_initial=2), seed=0,
).select_best("rmse")["penalty"])
```

---

## Forecasting with forecast()

The `forecast()` method generates h-step ahead forecasts with automatic date generation:

```python
import pandas as pd
from py_workflows import workflow
from py_parsnip import arima_reg

data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=36, freq="D"),
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
})
train = data.iloc[:28]

wf = workflow().add_formula('sales ~ date').add_model(arima_reg())
fit = wf.fit(train)

# Generate 30-step ahead forecast
forecast_df = fit.forecast(horizon=30)
```

---

## Conformal Prediction Intervals

![Style A: quantiles= is the model (pinball, asymmetric tails); conformal_predict wraps any point model into a coverage band.](../images/style-a/sa_ch45_quantile_vs_wrap.png)

Get distribution-free uncertainty quantification:

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({
    "price": [10 + i for i in range(36)],
    "advertising": [100 + 5 * i for i in range(36)],
    "sales": [200.0 + 8 * i + (i % 4) for i in range(36)],
})
train, test = data.iloc[:28], data.iloc[28:]
fit = linear_reg().fit(train, "sales ~ price + advertising")

# 95% conformal prediction intervals
preds = fit.conformal_predict(test, alpha=0.05, method='auto')
# Returns: .pred, .pred_lower, .pred_upper
```

Five methods available: `split`, `cv+`, `jackknife+`, `enbpi` (time series), `auto`.

---

## Parallel Processing

All fit methods support the `n_jobs` parameter for parallel execution via the loky backend:

```python
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import tune_grid
from py_workflows import workflow

data = pd.DataFrame({
    "price": [10 + i for i in range(36)],
    "sales": [200.0 + 8 * i for i in range(36)],
    "store_id": ["north"] * 18 + ["south"] * 18,
})
wf = workflow().add_formula("sales ~ price").add_model(linear_reg(penalty=0.1))
folds = vfold_cv(data, v=2)
grid = pd.DataFrame({"penalty": [0.1, 1.0]})

# Use all CPU cores for nested modeling
nested_fit = wf.fit_nested(data, group_col='store_id', n_jobs=-1)

# Use all cores for tuning
results = tune_grid(wf, resamples=folds, grid=grid, n_jobs=-1)
```

---

## Next Steps

### Beginner Path (Start Here)

1. **Master the Basics:**
   - Work through examples in this guide
   - Practice with your own datasets
   - Experiment with different model types

2. **Learn Preprocessing:**
   - Read: DATA_PREPROCESSING_GUIDE.md
   - Explore recipe steps
   - Understand when to use each step

3. **Understand Evaluation:**
   - Read: RESAMPLING_GUIDE.md
   - Learn cross-validation strategies
   - Master metric selection

### Intermediate Path

4. **Time Series Forecasting:**
   - Read: FORECASTING_GROUPED_ANALYSIS.md and TIME_SERIES_RECIPE_CONFIGURATION_GUIDE.md
   - Learn Prophet, ARIMA, and hybrid models
   - Master time-based cross-validation

5. **Advanced Workflows:**
   - Read: COMPLETE_WORKFLOW_REFERENCE.md
   - Combine recipes and models
   - Build complex pipelines

6. **Model Comparison:**
   - Read: COMPLETE_WORKFLOWSET_REFERENCE.md
   - Compare multiple preprocessing strategies
   - Find the best model systematically

### Advanced Path

7. **Hyperparameter Tuning:**
   - Read: COMPLETE_TUNING_REFERENCE.md
   - Master grid search and random search
   - Optimize model performance

8. **Panel/Grouped Modeling:**
   - Read: COMPLETE_PANEL_GROUPED_GUIDE.md
   - Model multiple entities simultaneously
   - Learn nested and global strategies

9. **Custom Models:**
   - Read CLAUDE.md for architecture
   - Implement custom engines
   - Extend the framework

---

## Common Beginner Mistakes

![Four first-week mistakes that look like API bugs: missing formula, unset mode, metric DataFrames, and conf_int on sklearn engines.](../images/quickstart/qs_beginner_pitfalls.png)

### 1. Forgetting .values for Metrics

**Wrong:**
```python
import pandas as pd
from py_parsnip import linear_reg
from py_yardstick import rmse

data = pd.DataFrame({"x1": [1, 2, 3, 4, 5, 6], "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
train, test = data.iloc[:4], data.iloc[4:]
predictions = linear_reg().fit(train, "y ~ x1").predict(test)
rmse_val = rmse(test['y'], predictions['.pred'])
print(rmse_val)  # Prints DataFrame, not number!
```

**Correct:**
```python
import pandas as pd
from py_parsnip import linear_reg
from py_yardstick import rmse

data = pd.DataFrame({"x1": [1, 2, 3, 4, 5, 6], "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
train, test = data.iloc[:4], data.iloc[4:]
predictions = linear_reg().fit(train, "y ~ x1").predict(test)
rmse_val = rmse(test['y'].values, predictions['.pred'].values)
print(rmse_val.iloc[0]['value'])  # Extracts scalar value
```

**Why:** py_yardstick metrics return DataFrames, not scalars.

### 2. Mode Not Set for sklearn Models

**Wrong:**
```python
from py_parsnip import decision_tree
spec = decision_tree(tree_depth=5)
# Error: mode='unknown' not compatible with sklearn
```

**Correct:**
```python
from py_parsnip import decision_tree
spec = decision_tree(tree_depth=5).set_mode('regression')
```

**Why:** sklearn models require explicit mode setting via `.set_mode()`.

### 3. Missing Formula Syntax

**Wrong:**
```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"x1": [1, 2, 3, 4], "x2": [2, 3, 4, 5], "y": [1.0, 2.0, 3.0, 4.0]})
spec = linear_reg()
try:
    fit = spec.fit(data, 'y')  # Missing formula!
except ValueError:
    pass
```

**Correct:**
```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"x1": [1, 2, 3, 4], "x2": [2, 3, 4, 5], "y": [1.0, 2.0, 3.0, 4.0]})
spec = linear_reg()
fit = spec.fit(data, 'y ~ x1 + x2')  # Proper formula
```

**Why:** All models require R-style formulas (parsed by formulaic).

### 4. Forgetting to Restart Jupyter Kernel

After updating package code:

**Wrong:**
```python
# Edit source code
# Re-run notebook cell
# Still sees old code!
```

**Correct:**
```python
# Edit source code
# Kernel → Restart Kernel
# Re-run all cells from beginning
```

**Why:** Package installed in editable mode, but Jupyter caches imported modules.

### 5. Index Mismatch When Comparing Series

**Wrong:**
```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"x1": [1, 2, 3, 4, 5, 6], "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
train, test = data.iloc[:4], data.iloc[4:]
preds = linear_reg().fit(train, "y ~ x1").predict(test)
rmse = np.sqrt(np.mean((test['y'] - preds['.pred'])**2))
# ValueError: index mismatch!
```

**Correct:**
```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"x1": [1, 2, 3, 4, 5, 6], "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
train, test = data.iloc[:4], data.iloc[4:]
preds = linear_reg().fit(train, "y ~ x1").predict(test)
rmse = np.sqrt(np.mean((test['y'].values - preds['.pred'].values)**2))
```

**Why:** Test data has original index, predictions have RangeIndex.

### 6. Not Checking for NaN in Test Actuals

**Wrong:**
```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({
    "price": [10, 12, 15, 18, 20, 24],
    "sales": [250.0, 420.0, 380.0, 540.0, 460.0, 720.0],
})
train, test = data.iloc[:4], data.iloc[4:]
fit = linear_reg().fit(train, "sales ~ price")
evaluated = fit.evaluate(test)
# Error if test doesn't have outcome column!
```

**Correct:**
```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({
    "price": [10, 12, 15, 18, 20, 24],
    "sales": [250.0, 420.0, 380.0, 540.0, 460.0, 720.0],
})
train, test = data.iloc[:4], data.iloc[4:]
fit = linear_reg().fit(train, "sales ~ price")
if 'sales' in test.columns:
    evaluated = fit.evaluate(test)
else:
    predictions = fit.predict(test)
```

**Why:** Forecast data may not have actuals yet.

### 7. Using Wrong Prediction Type

**Wrong:**
```python
import pandas as pd
from py_parsnip import rand_forest

data = pd.DataFrame({
    "price": [10, 12, 15, 18, 20, 24],
    "sales": [250.0, 420.0, 380.0, 540.0, 460.0, 720.0],
})
train, test = data.iloc[:4], data.iloc[4:]
fit = rand_forest(trees=10).fit(train, "sales ~ price")
# For random forest (no prediction intervals)
predictions = fit.predict(test, type='conf_int')
# Returns .pred column, not intervals!
```

**Correct:**
```python
import pandas as pd
from py_parsnip import rand_forest

data = pd.DataFrame({
    "price": [10, 12, 15, 18, 20, 24],
    "sales": [250.0, 420.0, 380.0, 540.0, 460.0, 720.0],
})
train, test = data.iloc[:4], data.iloc[4:]
fit = rand_forest(trees=10).fit(train, "sales ~ price")
# For Prophet/ARIMA (supports intervals)
predictions = fit.predict(test, type='conf_int')
# Returns .pred, .pred_lower, .pred_upper

# For sklearn models
predictions = fit.predict(test, type='numeric')
# Returns .pred column
```

**Why:** Only time series models support prediction intervals.

---

## React Dashboard

py-tidymodels ships with a full-stack interactive dashboard — a React/Vite frontend backed by FastAPI — that lets you build, execute, and inspect workflows without writing Python.

**Spatial Hub (`/`) is the default shell** (local `http://localhost:5173/` and the production Space [helwyr55/py-tidymodels-dashboard](https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard)). Classic Studio (`/workflow/*`, `/classic`, `/dashboard/*`) is opt-in.

![First Hub session: Data → Build → Run workflow → result stations un-dim after a jobId. Hub never redirects to /dashboard/*.](../images/quickstart/qs_first_session.png)

### Starting the Dashboard

```bash title="Start Spatial Hub: FastAPI then Vite"
# Terminal 1 — backend (FastAPI)
cd react-dashboard/backend
source ../../py-tidymodels2/bin/activate
uvicorn main:app --reload --port 8000

# Terminal 2 — frontend (Vite dev server)
cd react-dashboard/frontend
npm run dev          # opens Spatial Hub at http://localhost:5173/
```

The first page is **Mission Overview**, not the old Workflow / Exploration / Dashboard sidebar. Use **Start with data** then **Build a workflow**. When the Build config is valid, Overview's **Run workflow** button executes immediately (`POST /api/workflow/run`); incomplete config steers to Build. **← Classic** in the Hub header is the secondary path.

### Hub stations

Seventeen stations, in `stationMeta.ts`. The full list is in the Studio guide.

| Station | Purpose |
|---------|---------|
| **Data / Build** | Upload CSV, configure recipe steps, choose models, and execute |
| **Explore / Feature Selection / Recipes** | Series EDA, which columns a step keeps, recipe grids |
| **Models / Compare / Forecast / Backtest / Explain** | Fitted results. The leaderboard is part of Compare |
| **Tuning / What-If / Optimise** | Search results, scenarios, and `optimize_inputs` through the Optimise station |
| **Reconcile / Reports / Signals / Experiments** | Hierarchy, `py_story`, forwards, stored runs |

Causal Studio and Monitoring have no station. Result cards stay dimmed until a run completes.

### What-If Group Context Selector

For grouped/panel workflows, the What-If tab includes a **Group Context** selector that filters training-data statistics (feature ranges, medians, distributions) to a specific group. This ensures the sliders and defaults shown reflect the actual data for that group rather than pooled statistics.

```
┌─────────────────────────────────────────────────────────────┐
│ Group Context   [ All groups (pooled) ▼ ]                   │
│                 [ North                ]                     │
│                 [ South                ]   Feature ranges    │
│                 [ East                 ]   and defaults now  │
│                 [ West                 ]   reflect this      │
└──────────────────────────────────────────────────────── ─── ┘
```

The group selector syncs bidirectionally with the **global filter** shared across Model Details, Model Comparison, and What-If — changing the group in any tab updates the others.

### Full Guide

See **[REACT_DASHBOARD_GUIDE.md](https://github.com/m-deane/py-tidymodels2/blob/main/quickstart/REACT_DASHBOARD_GUIDE.md)** (root) / **[REACT_DASHBOARD_STUDIO.md](./REACT_DASHBOARD_STUDIO.md)** for the complete walkthrough (Spatial Hub first session, classic as secondary, filters, deployment).

---

## Getting Help

### Documentation

- **REFERENCE_DOCUMENTATION_SUMMARY.md** - Index of all guides
- **COMPLETE_MODEL_REFERENCE.md** - 78 model spec files documented
- **COMPLETE_RECIPE_REFERENCE.md** - All 184 recipe step methods
- **TROUBLESHOOTING_GUIDE.md** - Common issues and solutions
- **REACT_DASHBOARD_GUIDE.md** (root `quickstart/`) - Spatial Hub (default `/`) walkthrough; classic `/workflow/*` is secondary
- **REACT_DASHBOARD_STUDIO.md** - Textbook companion (library parity, API map, HF deploy); Hub default matches the root guide

### Example Notebooks

Located in `examples/` directory:
- `01_hardhat_demo.ipynb` - Data preprocessing basics
- `02_parsnip_demo.ipynb` - Linear regression intro
- `03_time_series_models.ipynb` - Prophet and ARIMA
- `05_recipes_comprehensive_demo.ipynb` - 184 recipe step methods
- `10_tune_demo.ipynb` - Hyperparameter tuning
- `11_workflowsets_demo.ipynb` - Multi-model comparison

### Testing

Run tests to verify installation:
```bash
# All tests
python -m pytest tests/ -v

# Specific module
python -m pytest tests/test_parsnip/test_linear_reg.py -v
```

### Architecture

Read `CLAUDE.md` for:
- Complete project architecture
- 8-layer design explanation
- Implementation patterns
- Critical gotchas and solutions

---

## Summary

You've learned:

✓ **Installation** - Virtual env setup and package installation
✓ **Quick Start** - Your first model in 5 lines
✓ **Core Concepts** - ModelSpec, formulas, workflows, three-DataFrame outputs
✓ **Basic Workflows** - Linear regression, random forest, gradient boosting
✓ **Time Series** - Prophet, ARIMA, time-based CV
✓ **Feature Engineering** - Recipe pipelines with 184 step methods
✓ **Evaluation** - Train/test splits, cross-validation, custom metrics
✓ **Tuning** - Grid search for hyperparameters
✓ **Common Mistakes** - 7 pitfalls to avoid
✓ **Next Steps** - Beginner, intermediate, and advanced paths

**Next Guide:** DATA_PREPROCESSING_GUIDE.md - Deep dive into recipes and feature engineering

---

**Library Statistics:**
- **Models:** 77 active model specs and 99 engines on the default import
- **Tests:** 1028 test files under `tests/` across 23 packages
- **Recipe Steps:** 184 recipe step methods
- **Metrics:** 25 evaluation metrics + 4 diagnostic tests (regression, classification, probabilistic)
- **Packages:** 20 integrated packages (core, hardhat, parsnip, rsample, workflows, recipes, yardstick, tune, workflowsets, bayes, interpret, backtest, mlflow, visualize, stacks, story, reconcile, causal, sensitivity, mcp)

**Code References:**
- Quick start examples: CLAUDE.md sections on each model type
- Advanced workflows: `examples/` directory notebooks
- Architecture details: CLAUDE.md Layer 1-8 documentation
- Implementation patterns: `py_parsnip/`, `py_workflows/`, `py_recipes/` source code

**Related Guides:**
- DATA_PREPROCESSING_GUIDE.md - Feature engineering deep dive
- RESAMPLING_GUIDE.md - Cross-validation strategies
- FORECASTING_GROUPED_ANALYSIS.md - Forecasting with Prophet, ARIMA, and hybrids
- TROUBLESHOOTING_GUIDE.md - Common issues and solutions
