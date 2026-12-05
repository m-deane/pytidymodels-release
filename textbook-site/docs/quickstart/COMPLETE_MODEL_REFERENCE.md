# Complete Model Reference

**py-tidymodels Model Library - Comprehensive Documentation**

This reference covers all 78 model spec files (77 active + deprecated `sarimax_reg`) with 99 registered engines on the default import, including complete parameter specifications, engine mappings, tuning capabilities, and usage examples.

**Library Status:** 1028 test files under `tests/` | 77 active models (+ 1 deprecated) | 99 engines | 184 recipe step methods | Active development

---

## Table of Contents

1. [Baseline Models](#1-baseline-models)
2. [Linear Models](#2-linear-models) (includes panel_reg, bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm)
3. [Tree-Based Models](#3-tree-based-models) (includes extra_trees)
4. [Gradient Boosting](#4-gradient-boosting)
5. [Support Vector Machines](#5-support-vector-machines)
6. [Instance-Based & Adaptive](#6-instance-based-adaptive) (includes naive_bayes, discrim_linear, discrim_quad)
7. [Rule-Based Models](#7-rule-based-models)
8. [Time Series Models](#8-time-series-models) (includes neural_prophet_reg, tbats_reg, theta_reg, croston_reg, stl_reg, auto_ces, auto_theta, adam_reg, neural_forecast_reg, dynamic_reg, garch_reg, markov_switch_reg, unobs_comp_reg)
9. [Hybrid Time Series](#9-hybrid-time-series) (includes lm_boost, lm_gam, stl_boost, ets_boost, gam_boost)
10. [Recursive & Window Models](#10-recursive-window-models)
11. [Generic Hybrid](#11-generic-hybrid)
12. [Manual Models](#12-manual-models)
13. [Causal Inference](#13-causal-inference) (causal_forest, survival_reg, tlearner_reg, slearner_reg, xlearner_reg, rlearner_reg)
14. [Summary Tables](#summary-tables)
15. [Tuning Patterns](#common-tuning-patterns)
16. [Registry Addendum](#16-registry-addendum-2026-12-04)

---

## Universal Model Features

![Style A: a frozen ModelSpec, then engine / set_engine, then ModelFit — fit() returns a new object. Never mutate a spec in place.](../images/style-a/sa_ch06_modelspec.png)

![78 specs split into tabular mold/forge models and raw-path time series (fit_raw). 77 active + deprecated sarimax_reg → arima_reg. 99 engines.](../images/quickstart/qs_model_catalog.png)

All py-tidymodels models support the following capabilities:

### Grouped/Panel Modeling

Every model can be fit on grouped/panel data using two approaches available directly on ModelSpec:

![Panel choice: fit_nested() one ModelFit per group vs fit_global() with group as a feature. Undersized nested groups are skipped unless allow_pooled_fallback=True.](../images/quickstart/qs_nested_vs_global.png)

**1. Per-Group Models (Nested) via `fit_nested()`:**
```python title="fit_nested on ModelSpec — one model per group"
# Fit separate model for each group - directly on ModelSpec
from py_parsnip import linear_reg

spec = linear_reg()
nested_fit = spec.fit_nested(data, formula='sales ~ price', group_col='store_id')

# Predictions automatically route to correct group model
predictions = nested_fit.predict(test_data)

# Extract outputs with group column included
outputs, coefficients, stats = nested_fit.extract_outputs()
```

**2. Global Model via `fit_global()`:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# Single model with group as feature - directly on ModelSpec
global_fit = spec.fit_global(data, formula='sales ~ price', group_col='store_id')

# Predictions use group as a feature
predictions = global_fit.predict(test_data)
```

**When to Use:**
- **Nested (`fit_nested`)**: Groups have different patterns (e.g., premium vs budget stores)
- **Global (`fit_global`)**: Groups share similar patterns, limited data per group

**Note:** Both `fit_nested()` and `fit_global()` are now available directly on ModelSpec, making grouped modeling more convenient without requiring a Workflow wrapper.

**See Also:** `COMPLETE_PANEL_GROUPED_GUIDE.md` for comprehensive grouped modeling documentation

---

### Parallel Processing

All fit methods support parallel execution via the `n_jobs` parameter:

```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# Use all available CPU cores
from py_workflows import workflow

wf = workflow().add_formula('y ~ .').add_model(spec)
nested_fit = wf.fit_nested(data, group_col='store_id', n_jobs=-1)

# Use specific number of cores
results = wf.fit_nested(data, group_col='store_id', n_jobs=4)

# Sequential execution (default)
results = wf.fit_nested(data, group_col='store_id', n_jobs=1)
```

**Supported methods with `n_jobs`:**
- `Workflow.fit_nested()`, `Workflow.fit_global()`
- `WorkflowSet.fit_nested()`, `fit_nested_resamples()`, `fit_global_resamples()`
- `fit_resamples()`, `tune_grid()`, `tune_bayes()`, `tune_race_anova()`, `tune_race_win_loss()`

**n_jobs values:**
- `1` or `None`: Sequential execution (default)
- `-1`: Use all CPU cores
- `-2`: Use all cores minus 1
- `N > 1`: Use exactly N workers

**Model-Level Parallelism:**
```python title="Illustrative: NameError. NameError: name 'boost_tree' is not defined"
# Control inner model parallelism separately from outer CV parallelism
spec = boost_tree().set_engine("xgboost").set_inner_n_jobs(1)
```

Uses loky backend (true multiprocessing) for 3-6x speedup on CPU-bound tasks

---

### Three-DataFrame Output Standard

All models return standardized three-DataFrame outputs via `extract_outputs()`:

```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(data, 'y ~ x1 + x2')
outputs, coefficients, stats = fit.extract_outputs()
```

**1. Outputs DataFrame** (observation-level):
- `actuals`: True values from data
- `fitted`: Model predictions (in-sample for train, out-of-sample for test)
- `forecast`: Combined actual/fitted series (seamless train → test → future)
- `residuals`: actuals - fitted
- `split`: "train", "test", or "forecast"
- `model`, `model_group_name`, `group`: Tracking columns (for grouped models)

**2. Coefficients DataFrame** (parameter-level):
- **Linear models**: Coefficient estimates with statistical inference
  - `variable`, `coefficient`, `std_error`, `t_stat`, `p_value`, `ci_0.025`, `ci_0.975`, `vif`
  - Note: PyMC (Bayesian) engines use `term`, `estimate`, `lower_ci`, `upper_ci` instead
- **Tree models**: Feature importances
- **Time series**: Hyperparameters as "coefficients"

**3. Stats DataFrame** (model-level):
- Performance metrics by split: `rmse`, `mae`, `mape`, `r_squared`, etc.
- Residual diagnostics: `residual_mean`, `residual_std`, `residual_skew`, `residual_kurt`
- Model metadata: `n_obs`, `n_predictors`, `aic`, `bic` (where applicable)

**Grouped Models:**
All three DataFrames include `group` column for easy filtering and comparison.

---

## 1. BASELINE MODELS

### 1.1 null_model()

**Purpose:** Simplest baseline predicting constant values (mean/median/last).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
null_model(
    strategy: Literal["mean", "median", "last"] = "mean",
    engine: str = "parsnip"
) -> ModelSpec
```

**Parameters:**
- `strategy` (str): Baseline prediction strategy
  - `"mean"`: Mean of training outcomes (default)
  - `"median"`: Median of training outcomes
  - `"last"`: Last observed value (time series baseline)
- `engine` (str): Computational engine (default: "parsnip")

**Mode:** Regression (default), Classification (via `.set_mode('classification')`)

**Available Engines:** parsnip (built-in)

**Tunable Parameters:** None

**Use Cases:**
- Essential baseline for ANY modeling project
- If your model can't beat this, it's useless
- Regression: predicts mean/median/last
- Classification: predicts mode (most frequent class)

**Example:**
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
from py_parsnip import null_model

# Mean baseline
spec = null_model(strategy="mean")
fit = spec.fit(train, 'y ~ x')

# Median baseline (robust to outliers)
spec = null_model(strategy="median")

# Last value baseline (time series)
spec = null_model(strategy="last")
```

---

### 1.2 naive_reg()

**Purpose:** Essential time series forecasting baselines.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
naive_reg(
    strategy: Literal["naive", "seasonal_naive", "drift", "window"] = "naive",
    seasonal_period: Optional[int] = None,
    window_size: Optional[int] = None,
    engine: str = "parsnip"
) -> ModelSpec
```

**Parameters:**
- `strategy` (str): Naive forecasting strategy
  - `"naive"`: Last value (random walk forecast)
  - `"seasonal_naive"`: Last value from same season
  - `"drift"`: Linear trend from first to last observation
  - `"window"`: Rolling window average
- `seasonal_period` (int or None): Seasonal frequency (required for seasonal_naive)
  - 7 for weekly patterns in daily data
  - 12 for yearly patterns in monthly data
  - 24 for daily patterns in hourly data
- `window_size` (int or None): Window size for rolling average (required for window strategy)
- `engine` (str): Computational engine (default: "parsnip")

**Mode:** Regression only

**Available Engines:** parsnip (built-in)

**Tunable Parameters:** None (except window_size if using window strategy)

**Use Cases:**
- Critical baselines for time series forecasting
- If ML model can't beat these, don't use it
- Surprisingly effective for many time series
- Similar to sktime's NaiveForecaster

**Example:**
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
from py_parsnip import naive_reg

# Naive forecast (last value)
spec = naive_reg(strategy="naive")
fit = spec.fit(train, 'sales ~ date')

# Seasonal naive (weekly pattern in daily data)
spec = naive_reg(strategy="seasonal_naive", seasonal_period=7)

# Drift (linear trend extrapolation)
spec = naive_reg(strategy="drift")

# Moving average
spec = naive_reg(strategy="window", window_size=7)
```

**Seasonal Naive Shorthand (new in v0.9.0):**

Passing `seasonal_period` without an explicit `strategy` automatically activates `strategy="seasonal_naive"`:

```python title="Illustrative: NameError. NameError: name 'naive_reg' is not defined"
# These two calls are fully equivalent:
model = naive_reg(seasonal_period=12)
model = naive_reg(strategy="seasonal_naive", seasonal_period=12)

# Common seasonal periods
naive_reg(seasonal_period=12)  # Monthly data with yearly seasonality
naive_reg(seasonal_period=4)   # Quarterly data with yearly seasonality
naive_reg(seasonal_period=7)   # Daily data with weekly seasonality
naive_reg(seasonal_period=24)  # Hourly data with daily seasonality
```

---

## 2. LINEAR MODELS

### 2.1 linear_reg()

**Purpose:** Linear regression with optional L1/L2 regularization.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
linear_reg(
    penalty: Optional[float] = None,
    mixture: Optional[float] = None,
    intercept: bool = True,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `penalty` (float or None): Regularization penalty (default: None = no penalty)
  - 0 = no regularization (OLS)
  - Higher values = more regularization
  - Typical range: 0.001 to 10
- `mixture` (float or None): Mix between L1 and L2 penalty (0 to 1)
  - 0.0 = pure L2 (Ridge regression)
  - 1.0 = pure L1 (Lasso regression)
  - 0.5 = equal mix (ElasticNet)
  - Default: None (uses 0.0 if penalty is set)
- `intercept` (bool): Whether to fit intercept term (default: True)
- `engine` (str): Computational engine (default: "sklearn", also "statsmodels")

**Mode:** Regression only

**Available Engines:**
1. **sklearn** (default) - scikit-learn backend
2. **statsmodels** - Statistical inference and diagnostics

**Engine Parameter Mappings:**

**sklearn engine:**
- `penalty` → `alpha`
- `mixture` → `l1_ratio`
- `intercept` → `fit_intercept`

**Model Selection Logic:**
- No penalty → LinearRegression
- penalty + mixture=0.0 → Ridge
- penalty + mixture=1.0 → Lasso
- penalty + mixture=(0,1) → ElasticNet

**Tunable Parameters:** `penalty`, `mixture`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_tune import tune, grid_regular

spec = linear_reg(penalty=tune(), mixture=tune())

grid = grid_regular({
    "penalty": {"range": (0.001, 1.0), "trans": "log"},
    "mixture": {"range": (0, 1)}
}, levels=5)
```

**Use Cases:**
- **OLS** (no penalty): Simple linear relationships, interpretability
- **Ridge** (L2): Prevent overfitting with correlated features, multicollinearity
- **Lasso** (L1): Feature selection via sparsity, automatic variable selection
- **ElasticNet**: Combines Ridge + Lasso benefits, robust feature selection

**Example:**
```python
from py_parsnip import linear_reg

# OLS (no regularization)
spec = linear_reg()

# Ridge (L2 regularization)
spec = linear_reg(penalty=0.1, mixture=0.0)

# Lasso (L1 regularization with feature selection)
spec = linear_reg(penalty=0.1, mixture=1.0)

# ElasticNet (balanced L1/L2)
spec = linear_reg(penalty=0.1, mixture=0.5)

# No intercept
spec = linear_reg(intercept=False)
```

**Regularisation Quick Reference (sklearn engine):**

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# OLS — no penalty, plain linear regression
linear_reg().set_engine("sklearn")

# Ridge — L2 penalty, suppresses coefficients towards zero
linear_reg(penalty=1.0, mixture=0.0).set_engine("sklearn")

# Lasso — L1 penalty, produces sparse (zero) coefficients
linear_reg(penalty=0.1, mixture=1.0).set_engine("sklearn")

# Elastic Net — 50% L1 + 50% L2 blend
linear_reg(penalty=0.1, mixture=0.5).set_engine("sklearn")

# Tunable penalty with fixed mixture
linear_reg(penalty=tune(), mixture=0.5).set_engine("sklearn")

# Both penalty and mixture tunable
linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")
```

**Choosing penalty/mixture values:**
- `penalty=None` → OLS (no regularization, same as `penalty=0`)
- `mixture=0.0` → Ridge (pure L2)
- `mixture=1.0` → Lasso (pure L1, feature selection)
- `0 < mixture < 1` → ElasticNet (both L1 and L2)
- Start with `penalty=0.1` and tune from there; log-scale tuning grid is recommended

---

### 2.2 poisson_reg()

**Purpose:** Count data modeling using Poisson GLM.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
poisson_reg(
    penalty: Optional[float] = None,
    mixture: Optional[float] = None,
    engine: str = "statsmodels"
) -> ModelSpec
```

**Parameters:**
- `penalty` (float or None): Regularization penalty (if supported by engine)
- `mixture` (float or None): L1/L2 mix (if supported)
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels

**Tunable Parameters:** `penalty` (if supported)

**Use Cases:**
- Count data (number of events: purchases, visits, claims)
- Rare events (accidents, defects)
- Event rates (calls per hour, emails per day)
- Non-negative integer outcomes

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import poisson_reg

# Basic Poisson regression
spec = poisson_reg()
fit = spec.fit(data, 'num_purchases ~ age + income')

# Count of defects
fit = spec.fit(data, 'defect_count ~ temperature + pressure')
```

---

### 2.3 gen_additive_mod()

**Purpose:** Generalized Additive Models with automatic non-linearity detection.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
gen_additive_mod(
    select_features: Optional[bool] = None,
    adjust_deg_free: Optional[Union[float, int]] = None,
    engine: str = "pygam"
) -> ModelSpec
```

**Parameters:**
- `select_features` (bool or None): Enable automatic feature selection (default: False)
- `adjust_deg_free` (float/int or None): Degrees of freedom controlling smoothness (default: 10)
  - Lower (3-5) = smoother curves (more bias, less variance)
  - Higher (15-20) = more flexible/wiggly curves (less bias, more variance)
  - Typical range: 3 to 20
- `engine` (str): Computational engine (default: "pygam")

**Mode:** Regression only

**Available Engines:** pygam (pyGAM library)

**Tunable Parameters:** `adjust_deg_free`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'gen_additive_mod' is not defined"
spec = gen_additive_mod(adjust_deg_free=tune())

grid = grid_regular({
    "adjust_deg_free": {"range": (3, 20)}
}, levels=6)
```

**Use Cases:**
- Automatic non-linearity detection (no manual transformations needed)
- Interpretable smooth functions (can visualize effect curves)
- Flexible alternative to polynomial regression
- Visual assessment of predictor effects (partial dependence plots)

**Example:**
```python
from py_parsnip import gen_additive_mod

# Default GAM (df=10)
spec = gen_additive_mod()

# More flexible (wiggly curves)
spec = gen_additive_mod(adjust_deg_free=15)

# Smoother curves (less overfitting)
spec = gen_additive_mod(adjust_deg_free=5)

# With feature selection
spec = gen_additive_mod(select_features=True, adjust_deg_free=10)
```

---

### 2.4 pls()

**Purpose:** Partial Least Squares regression for dimension reduction.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
pls(
    num_comp: Optional[int] = None,
    predictor_prop: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `num_comp` (int or None): Number of PLS components to extract (default: 2)
  - Should be < min(n_samples, n_features, n_targets)
  - Higher = more variance explained
- `predictor_prop` (float or None): Proportion of predictor variance to explain (0-1)
  - Alternative to num_comp
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Regression only

**Available Engines:** sklearn (scikit-learn)

**Engine Parameter Mappings:**
- `num_comp` → `n_components`

**Tunable Parameters:** `num_comp`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'pls' is not defined"
spec = pls(num_comp=tune())

grid = grid_regular({
    "num_comp": {"range": (2, 20)}
}, levels=10)
```

**Use Cases:**
- Highly correlated predictors (multicollinearity)
- Number of predictors >> number of observations (p >> n)
- Dimension reduction with predictive power (unlike PCA)
- Maximizes covariance between X and y

**Example:**
```python
from py_parsnip import pls

# 2 components
spec = pls(num_comp=2)

# High-dimensional data
spec = pls(num_comp=10)

# Use with workflow
from py_workflows import workflow
wf = workflow().add_formula('y ~ .').add_model(pls(num_comp=5))
```

---

### 2.5 panel_reg()

**Purpose:** Panel/grouped data modeling with fixed/random effects (Linear Mixed Effects Models).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
panel_reg(
    random_effects: Optional[str] = "intercept",
    penalty: Optional[float] = None,
    intercept: bool = True,
    engine: str = "statsmodels"
) -> ModelSpec
```

**Parameters:**
- `random_effects` (str or None): Type of random effects (default: "intercept")
  - `"intercept"`: Random intercepts only (most common)
    - Each group has its own baseline level
  - `"slope"`: Random slopes only (requires slope_var)
    - Each group has its own slope for specified variable
  - `"both"`: Random intercepts + random slopes
    - Each group has its own baseline and slope
  - `None`: No random effects (use linear_reg instead)
- `penalty` (float or None): Regularization penalty for fixed effects (future enhancement)
- `intercept` (bool): Whether to fit an intercept term (default: True)
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels (MixedLM - Linear Mixed Effects Model)

**Tunable Parameters:** None (hyperparameters determined by model structure)

**Use Cases:**
- Multi-store sales forecasting (stores are groups)
- Multi-patient clinical trials (patients are groups)
- Multi-region economic data (regions are groups)
- Longitudinal/panel data (subjects measured over time)
- When observations within groups are correlated
- When groups share common patterns but have group-specific effects

**Also Known As:**
- Linear Mixed Effects Models
- Multilevel Models
- Hierarchical Linear Models
- Random Effects Models

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import panel_reg
from py_workflows import workflow

# Random intercepts only (most common)
spec = panel_reg(random_effects="intercept")
wf = workflow().add_formula("sales ~ price").add_model(spec)
fit = wf.fit_global(data, group_col='store_id')

# Random intercepts + random slopes for 'time'
spec = panel_reg(random_effects="both")
spec = spec.set_args(slope_var='time')
wf = workflow().add_formula("health ~ time + treatment").add_model(spec)
fit = wf.fit_global(data, group_col='patient_id')

# Extract outputs with ICC (Intraclass Correlation Coefficient)
outputs, coefficients, stats = fit.extract_outputs()

# Compare with linear_reg in WorkflowSet
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet

models = [linear_reg(), panel_reg()]
wf_set = WorkflowSet.from_cross(["sales ~ price"], models)
results = wf_set.fit_global(data, group_col='store_id')
ranked = results.rank_results('rmse')
```

**Notes:**
- Must use `fit_global(data, group_col='...')` to specify group column
- Group column must have at least 2 groups
- Each group must have at least 2 observations
- Random slopes require `.set_args(slope_var='variable_name')`
- Provides ICC (Intraclass Correlation Coefficient) in stats output
- Works with recipe preprocessing (group column preserved)

---

### 2.6 bayesian_ridge()

**Purpose:** Bayesian Ridge regression with automatic regularization via evidence maximization — no need to manually set penalty strength.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
bayesian_ridge(
    alpha_1: float = 1e-6,
    alpha_2: float = 1e-6,
    lambda_1: float = 1e-6,
    lambda_2: float = 1e-6,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `alpha_1` (float): Shape parameter of the Gamma prior over the noise precision (default: 1e-6)
- `alpha_2` (float): Rate parameter of the Gamma prior over the noise precision (default: 1e-6)
- `lambda_1` (float): Shape parameter of the Gamma prior over the weight precision (default: 1e-6)
- `lambda_2` (float): Rate parameter of the Gamma prior over the weight precision (default: 1e-6)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Regression only

**Available Engines:** sklearn (BayesianRidge)

**Tunable Parameters:** `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2`

**Use Cases:**
- Ridge regression where regularization strength should be inferred from data
- Small datasets where manual cross-validation of penalty is expensive
- When posterior uncertainty over coefficients is needed
- Alternative to standard Ridge when you want automatic hyperparameter selection

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import bayesian_ridge

# Default Bayesian Ridge (hyperparameters inferred automatically)
spec = bayesian_ridge()
fit = spec.fit(train_data, "y ~ x1 + x2 + x3")

# Tighter prior on noise (more confident about noise level)
spec = bayesian_ridge(alpha_1=1e-4, alpha_2=1e-4)
fit = spec.fit(train_data, "y ~ .")

outputs, coefficients, stats = fit.extract_outputs()
```

**Notes:**
- Regularization is estimated from the data; no need to tune a `penalty` parameter
- Returns full posterior covariance — coefficient uncertainties are available in the coefficients DataFrame
- Generally outperforms standard Ridge when the regularization strength is unknown

---

### 2.7 huber_reg()

**Purpose:** Huber regression — robust linear regression that is less sensitive to outliers than OLS by using a combination of squared and absolute loss.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
huber_reg(
    epsilon: float = 1.35,
    penalty: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `penalty`: L2 regularization penalty - For


**Parameters:**
- `epsilon` (float): Threshold that controls the balance between squared and absolute loss (default: 1.35)
  - Smaller values → more robust to outliers (transitions to absolute loss earlier)
  - Larger values → approaches OLS behaviour
  - Typical range: 1.1 to 3.0
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Regression only

**Available Engines:** sklearn (HuberRegressor)

**Tunable Parameters:** `epsilon`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'huber_reg' is not defined"
from py_tune import tune, grid_regular

spec = huber_reg(epsilon=tune())

grid = grid_regular({
    "epsilon": {"range": (1.1, 3.0)}
}, levels=6)
```

**Use Cases:**
- Datasets with outliers where OLS is distorted
- Financial data with fat-tailed residuals
- Sensor data with occasional spike errors
- When you suspect a subset of observations are corrupted

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import huber_reg

# Default epsilon (1.35 — standard robust setting)
spec = huber_reg()
fit = spec.fit(train_data, "y ~ .")

# More robust (smaller epsilon)
spec = huber_reg(epsilon=1.1)
fit = spec.fit(train_data, "y ~ x1 + x2")

outputs, coefficients, stats = fit.extract_outputs()
```

---

### 2.8 quantile_reg()

**Purpose:** Quantile regression for estimating conditional quantiles of the response — enables median regression or prediction intervals via multiple quantile fits.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
quantile_reg(
    quantile: float = 0.5,
    penalty: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `penalty`: Regularization penalty (L1 penalty strength) - For


**Parameters:**
- `quantile` (float): Target quantile in (0, 1) (default: 0.5 = median regression)
  - 0.5 = median (robust to outliers, equivalent to minimising MAE)
  - 0.1 / 0.9 = lower / upper 90 % prediction interval bounds
  - Any value in (0, 1) is valid
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Regression only

**Available Engines:** sklearn (QuantileRegressor)

**Tunable Parameters:** `quantile`

**Use Cases:**
- Median regression (more robust than OLS mean regression)
- Building prediction intervals (fit q=0.1 and q=0.9 separately)
- Modelling heteroskedastic data where spread changes with predictors
- Risk management (estimate tail quantiles of outcomes)

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import quantile_reg

# Median regression (default)
spec = quantile_reg()
fit = spec.fit(train_data, "y ~ x1 + x2")

# 90th percentile upper bound
spec_upper = quantile_reg(quantile=0.9)
fit_upper = spec_upper.fit(train_data, "y ~ x1 + x2")

# 10th percentile lower bound
spec_lower = quantile_reg(quantile=0.1)
fit_lower = spec_lower.fit(train_data, "y ~ x1 + x2")

outputs, coefficients, stats = fit.extract_outputs()
```

**Notes:**
- Fit separately at multiple quantiles to obtain prediction intervals
- Unlike `boost_tree` quantile mode, this is a linear quantile model (interpretable coefficients)
- Pinball loss is the natural evaluation metric: `from py_yardstick import pinball_loss`

---

### 2.9 robust_reg()

**Purpose:** Robust regression using M-estimators (statsmodels RLM) — down-weights influential observations and outliers while retaining interpretable OLS-style coefficients.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
robust_reg(
    m_estimator: str = "huber",
    engine: str = "statsmodels"
) -> ModelSpec
```

**Parameters:**
- `m_estimator` (str): M-estimator weight function (default: `"huber"`)
  - `"huber"`: Huber's proposal 2 (default, good all-round choice)
  - `"bisquare"`: Tukey's biweight (stronger outlier rejection, may not converge)
  - `"hampel"`: Three-part piecewise (aggressive outlier rejection)
  - `"cauchy"`: Cauchy weighting (very heavy-tailed, use with care)
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels (RLM — Robust Linear Model)

**Tunable Parameters:** `m_estimator`

**Use Cases:**
- OLS is distorted by high-leverage or outlier observations
- When you need p-values and confidence intervals despite outliers
- Exploratory analysis to identify which observations are down-weighted
- Cross-section data with potential data-entry errors or measurement noise

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import robust_reg

# Default Huber M-estimator
spec = robust_reg()
fit = spec.fit(train_data, "y ~ x1 + x2")

# Tukey biweight (more aggressive)
spec = robust_reg(m_estimator="bisquare")
fit = spec.fit(train_data, "y ~ x1 + x2")

outputs, coefficients, stats = fit.extract_outputs()
# coefficients contains variable, coefficient, std_error, p_value columns
```

**Notes:**
- Requires statsmodels engine; provides full statistical inference output
- Iteratively Re-weighted Least Squares (IRLS) algorithm
- Huber estimator is a good default; bisquare provides stronger downweighting but slower convergence
- Compare with `huber_reg()` (sklearn) — `robust_reg()` offers richer inference output

---

### 2.10 glm()

**Purpose:** Generalized Linear Model (statsmodels GLM) — extends linear regression to non-normal response distributions via a link function and exponential family.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
glm(
    family: str = "gaussian",
    link: Optional[str] = None,
    engine: str = "statsmodels"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `link`: Link function (uses canonical link if not specified) - "identity": g(mu) = mu - "log": g(mu) = log(mu) - "logit": g(mu) = log(mu/(1-mu)) - "inverse": g(mu) = 1/mu - "sqrt": g(mu) = sqrt(mu) - "probit"


**Parameters:**
- `family` (str): Response distribution family (default: `"gaussian"`)
  - `"gaussian"`: Normal distribution, identity link — equivalent to OLS
  - `"poisson"`: Count data, log link — use instead of `poisson_reg()` for richer output
  - `"binomial"`: Binary/proportion outcomes, logit link
  - `"gamma"`: Positive continuous, log link — skewed response with mean-variance relationship
  - `"tweedie"`: Compound Poisson-Gamma (insurance premiums, rainfall totals)
  - `"negativebinomial"`: Overdispersed counts (when Poisson variance < actual variance)
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels (GLM)

**Tunable Parameters:** `family`

**Use Cases:**
- `"gaussian"`: Standard linear regression with full inference output
- `"poisson"`: Purchase counts, event rates, rare events
- `"binomial"`: Click-through rates, conversion proportions, binary outcomes
- `"gamma"`: Insurance claim sizes, hospital costs, positive skewed continuous data
- `"tweedie"`: Mixed zero/positive outcomes (e.g., total claim amount including zero claims)
- `"negativebinomial"`: Overdispersed count data (e.g., website visits with high variance)

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import glm

# Gaussian GLM (equivalent to OLS with full inference)
spec = glm(family="gaussian")
fit = spec.fit(train_data, "y ~ x1 + x2")

# Poisson for count data
spec = glm(family="poisson")
fit = spec.fit(train_data, "num_events ~ x1 + x2")

# Binomial for proportions / binary outcomes
spec = glm(family="binomial")
fit = spec.fit(train_data, "converted ~ age + spend")

# Gamma for positive skewed continuous
spec = glm(family="gamma")
fit = spec.fit(train_data, "claim_amount ~ vehicle_age + driver_age")

# Negative Binomial for overdispersed counts
spec = glm(family="negativebinomial")
fit = spec.fit(train_data, "visits ~ day_of_week + marketing_spend")

outputs, coefficients, stats = fit.extract_outputs()
```

**Notes:**
- All families produce coefficient p-values and confidence intervals
- Link functions are set automatically per family (log for Poisson/Gamma, logit for Binomial)
- For Tweedie, the power parameter is inferred from data or can be set via `.set_args(var_power=1.5)`
- Prefer `glm(family="poisson")` over `poisson_reg()` when you need deviance statistics and AIC/BIC

---

## 3. TREE-BASED MODELS

### 3.1 decision_tree()

**Purpose:** Single decision tree for regression/classification.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
decision_tree(
    tree_depth: Optional[int] = None,
    min_n: Optional[int] = None,
    cost_complexity: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `tree_depth` (int or None): Maximum tree depth (default: None = unlimited)
  - Controls tree size/complexity
  - Typical range: 3 to 20
- `min_n` (int or None): Minimum samples required to split node (default: 2)
  - Higher = more conservative splits
- `cost_complexity` (float or None): Pruning parameter (ccp_alpha, default: 0.0)
  - Higher = more aggressive pruning
  - Typical range: 0.001 to 0.1
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Unknown (set via `.set_mode('regression')` or `.set_mode('classification')`)

**Available Engines:** sklearn (DecisionTreeRegressor/Classifier)

**Engine Parameter Mappings:**
- `tree_depth` → `max_depth`
- `min_n` → `min_samples_split`
- `cost_complexity` → `ccp_alpha`

**Tunable Parameters:** `tree_depth`, `min_n`, `cost_complexity`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'decision_tree' is not defined"
spec = decision_tree(
    tree_depth=tune(),
    min_n=tune(),
    cost_complexity=tune()
).set_mode('regression')

grid = grid_regular({
    "tree_depth": {"range": (3, 20)},
    "min_n": {"range": (2, 40)},
    "cost_complexity": {"range": (0.001, 0.1), "trans": "log"}
}, levels=5)
```

**Use Cases:**
- Interpretable non-linear models (can visualize tree)
- Feature interactions automatic (no manual specification)
- No feature scaling needed
- Baseline for ensemble methods (random forest, boosting)

**Example:**
```python
from py_parsnip import decision_tree

# Default tree (unlimited depth)
spec = decision_tree().set_mode('regression')

# Constrained depth
spec = decision_tree(tree_depth=5).set_mode('regression')

# With pruning
spec = decision_tree(
    tree_depth=10,
    cost_complexity=0.01
).set_mode('regression')

# Classification
spec = decision_tree(tree_depth=5).set_mode('classification')
```

---

### 3.2 rand_forest()

**Purpose:** Random forest ensemble for robust predictions.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
rand_forest(
    mtry: Optional[int] = None,
    trees: Optional[int] = None,
    min_n: Optional[int] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `mtry` (int or None): Features to sample at each split
  - Default: sqrt(n_features) for classification
  - Default: n_features/3 for regression
  - Lower = more randomness/diversity
- `trees` (int or None): Number of trees in forest (default: 500)
  - More trees = more stable, slower
  - Typical range: 100 to 2000
- `min_n` (int or None): Minimum samples to split node (default: 2)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Unknown (set via `.set_mode('regression')` or `.set_mode('classification')`)

**Available Engines:** sklearn (RandomForestRegressor/Classifier)

**Engine Parameter Mappings:**
- `mtry` → `max_features`
- `trees` → `n_estimators`
- `min_n` → `min_samples_split`

**Tunable Parameters:** `mtry`, `trees`, `min_n`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'rand_forest' is not defined"
spec = rand_forest(
    mtry=tune(),
    trees=tune(),
    min_n=tune()
).set_mode('regression')

grid = grid_regular({
    "mtry": {"range": (1, 10)},
    "trees": {"range": (100, 1000)},
    "min_n": {"range": (2, 20)}
}, levels=4)
```

**Use Cases:**
- Robust to overfitting (ensemble averaging)
- Handles missing data well
- Feature importance built-in
- Minimal hyperparameter tuning needed
- Excellent out-of-box performance
- Parallel training (fast)

**Example:**
```python
from py_parsnip import rand_forest

# Default random forest
spec = rand_forest().set_mode('regression')

# Custom parameters
spec = rand_forest(
    mtry=5,
    trees=1000,
    min_n=10
).set_mode('regression')

# Classification
spec = rand_forest(trees=500).set_mode('classification')
```

---

### 3.3 extra_trees()

**Purpose:** Extremely Randomised Trees — like random forest but with fully random split thresholds. Often faster and similar accuracy; reduced variance through additional randomisation.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
extra_trees(
    trees: Optional[int] = 100,
    min_n: Optional[int] = 2,
    mtry: Optional[int] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `trees` (int or None): Number of trees in the ensemble (default: 100)
  - Typical range: 100 to 1000
- `min_n` (int or None): Minimum samples required to split a node (default: 2)
  - Higher = more conservative splits, less overfitting
- `mtry` (int or None): Number of features to consider at each split (default: None = sqrt(n_features))
  - Lower = more randomisation, less correlation between trees
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Unknown (set via `.set_mode('regression')` or `.set_mode('classification')`)

**Available Engines:** sklearn (ExtraTreesRegressor/ExtraTreesClassifier)

**Engine Parameter Mappings:**
- `trees` → `n_estimators`
- `min_n` → `min_samples_split`
- `mtry` → `max_features`

**Tunable Parameters:** `trees`, `min_n`, `mtry`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'extra_trees' is not defined"
spec = extra_trees(
    trees=tune(),
    min_n=tune(),
    mtry=tune()
).set_mode("regression")

grid = grid_regular({
    "trees": {"range": (100, 1000), "type": "int"},
    "min_n": {"range": (2, 20), "type": "int"},
    "mtry":  {"range": (1, 10), "type": "int"},
}, levels=4)
```

**Use Cases:**
- Faster training than random forest (no best-split search, splits are random)
- When feature importance is needed alongside speed
- Alternative to random forest for high-dimensional data
- Ensemble diversification (combine with rand_forest in WorkflowSet)

**Differences from rand_forest:**
| Feature | rand_forest | extra_trees |
|---------|------------|-------------|
| Feature sampling | Yes (at each split) | Yes (at each split) |
| Split threshold | Optimal (best found) | Fully random |
| Training speed | Moderate | Faster |
| Bias | Lower | Slightly higher |
| Variance | Lower | Lower (more randomisation) |

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import extra_trees

# Regression
model = extra_trees(trees=200, min_n=5).set_engine("sklearn").set_mode("regression")
fit = model.fit(train_data, formula="y ~ .")

# Classification
model = extra_trees(trees=100).set_engine("sklearn").set_mode("classification")
fit = model.fit(train_data, formula="class ~ x1 + x2 + x3")

# Feature importances are returned in the coefficients DataFrame
outputs, coefs, stats = fit.extract_outputs()
print(coefs[["variable", "coefficient"]].sort_values("coefficient", ascending=False))

# Tune with random search
from py_tune import tune, tune_random
from py_workflows import workflow
from py_rsample import vfold_cv

spec = extra_trees(trees=tune(), min_n=tune()).set_mode("regression")
wf = workflow().add_formula("y ~ .").add_model(spec)
folds = vfold_cv(train_data, v=5)

results = tune_random(
    wf, folds,
    param_info={
        "trees": {"range": (100, 1000), "type": "int"},
        "min_n": {"range": (2, 20),     "type": "int"},
    },
    size=20,
    seed=42,
)
```

---

### 3.4 bag_tree()

**Purpose:** Bagged decision trees for variance reduction.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
bag_tree(
    trees: Optional[int] = None,
    min_n: Optional[int] = None,
    cost_complexity: Optional[float] = None,
    tree_depth: Optional[int] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `trees` (int or None): Number of bootstrap samples (default: 25)
- `min_n` (int or None): Minimum samples to split (default: 2)
- `cost_complexity` (float or None): Pruning parameter (default: 0.0)
- `tree_depth` (int or None): Maximum tree depth (default: None = unlimited)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Unknown (set via `.set_mode()`)

**Available Engines:** sklearn (BaggingRegressor/Classifier with DecisionTree)

**Engine Parameter Mappings:**
- `trees` → `n_estimators`
- `min_n` → `min_samples_split` (base estimator)
- `cost_complexity` → `ccp_alpha` (base estimator)
- `tree_depth` → `max_depth` (base estimator)

**Tunable Parameters:** `trees`, `min_n`, `tree_depth`, `cost_complexity`

**Use Cases:**
- Reduce variance compared to single tree
- Simpler than random forest (no feature sampling)
- Bootstrap aggregating improves stability
- Parallel training

**Example:**
```python
from py_parsnip import bag_tree

# Default bagged tree
spec = bag_tree().set_mode('regression')

# Custom parameters
spec = bag_tree(
    trees=50,
    tree_depth=10,
    min_n=5
).set_mode('classification')
```

---

## 4. GRADIENT BOOSTING

### 4.1 boost_tree()

**Purpose:** Gradient boosting with multiple engine backends.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
boost_tree(
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    mtry: Union[int, float, NoneType] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    stop_iter: Optional[int] = None,
    reg_alpha: Optional[float] = None,
    reg_lambda: Optional[float] = None,
    quantile: Optional[float] = None,
    quantiles: Optional[List[float]] = None,
    seed: Optional[int] = None,
    engine: str = "xgboost"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `quantile`: Single quantile for quantile regression (0 to 1) - XGBoost: uses objective="reg:quantileerror" with quantile_alpha - LightGBM: uses objective="quantile" with alpha
- `quantiles`: Multiple quantiles for prediction intervals (e.g., [0.05, 0.50, 0.95]) - Fits separate models per quantile - Returns .pred (median), .pred_lower, .pred_upper - Per-quantile boosters are independent, s
- `reg_alpha`: L1 regularization weight (default 0 in all engines) - XGBoost: maps to 'reg_alpha' - LightGBM: maps to 'reg_alpha' (lambda_l1) - CatBoost: maps to 'l2_leaf_reg' (CatBoost uses L2 only) Higher values p
- `reg_lambda`: L2 regularization weight (default 1 in XGBoost, 0 in LightGBM) - XGBoost: maps to 'reg_lambda' - LightGBM: maps to 'reg_lambda' (lambda_l2) - CatBoost: maps to 'l2_leaf_reg' Higher values penalize mod
- `seed`: Random state seed for reproducibility (default 42)


**Parameters:**
- `trees` (int or None): Number of boosting iterations/trees
  - Typical range: 100 to 2000
- `tree_depth` (int or None): Maximum tree depth
  - Lower = simpler, less overfitting
  - Typical range: 3 to 10
- `learn_rate` (float or None): Step size shrinkage (0-1)
  - Lower = more robust, needs more trees
  - Typical range: 0.001 to 0.3
- `mtry` (int or None): Features per split (int or fraction)
  - Controls column sampling
- `min_n` (int or None): Minimum samples in leaf
- `loss_reduction` (float or None): Minimum loss reduction for split
  - XGBoost: gamma parameter
- `sample_size` (float or None): Row sampling fraction (0-1)
  - Controls row subsampling
- `stop_iter` (int or None): Early stopping rounds
- `engine` (str): Computational engine (default: "xgboost")

**Mode:** Regression (default)

**Available Engines:**
1. **xgboost** (default) - XGBoost library
2. **lightgbm** - LightGBM library
3. **catboost** - CatBoost library

**Engine Parameter Mappings:**

**XGBoost:**
- `trees` → `n_estimators`
- `tree_depth` → `max_depth`
- `learn_rate` → `learning_rate`
- `mtry` → `colsample_bytree` (as fraction)
- `min_n` → `min_child_weight`
- `loss_reduction` → `gamma`
- `sample_size` → `subsample`
- `stop_iter` → `early_stopping_rounds`

**LightGBM:**
- `trees` → `n_estimators`
- `tree_depth` → `max_depth`
- `learn_rate` → `learning_rate`
- `mtry` → `colsample_bytree`
- `min_n` → `min_data_in_leaf`
- `loss_reduction` → `min_split_gain`
- `sample_size` → `subsample`

**CatBoost:**
- `trees` → `iterations`
- `tree_depth` → `depth`
- `learn_rate` → `learning_rate`
- `mtry` → `rsm` (random subspace method)
- `min_n` → `min_data_in_leaf`
- `sample_size` → `subsample`

**Tunable Parameters:** All parameters

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'boost_tree' is not defined"
spec = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune(),
    min_n=tune(),
    sample_size=tune()
)

grid = grid_regular({
    "trees": {"range": (100, 1000)},
    "tree_depth": {"range": (3, 10)},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "min_n": {"range": (1, 20)},
    "sample_size": {"range": (0.6, 1.0)}
}, levels=4)
```

**Use Cases:**
- State-of-art predictive performance
- Handles missing data automatically
- Feature importance built-in
- Works well with minimal tuning
- Excellent for tabular data
- Kaggle competition winner

**Example:**
```python
from py_parsnip import boost_tree

# XGBoost (default)
spec = boost_tree(trees=100, tree_depth=6, learn_rate=0.1)

# LightGBM
spec = boost_tree(
    trees=100,
    learn_rate=0.1,
    engine="lightgbm"
)

# CatBoost with early stopping
spec = boost_tree(
    trees=1000,
    learn_rate=0.05,
    stop_iter=50,
    engine="catboost"
)
```

---

## 5. SUPPORT VECTOR MACHINES

### 5.1 svm_rbf()

**Purpose:** SVM with Radial Basis Function kernel.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
svm_rbf(
    cost: Optional[float] = None,
    rbf_sigma: Optional[float] = None,
    margin: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `cost` (float or None): Regularization parameter C (default: 1.0)
  - Higher = less regularization (fit training data closely)
  - Lower = more regularization (smoother decision boundary)
  - Typical range: 0.1 to 100
- `rbf_sigma` (float or None): RBF kernel coefficient (gamma)
  - Higher = more influence from nearby points (tighter fit)
  - Lower = more influence from distant points (smoother)
  - Default: "scale" (1 / (n_features * X.var()))
- `margin` (float or None): Epsilon in epsilon-SVR (default: 0.1)
  - Epsilon-tube width (no penalty for errors inside tube)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Regression only

**Available Engines:** sklearn (SVR with rbf kernel)

**Engine Parameter Mappings:**
- `cost` → `C`
- `rbf_sigma` → `gamma`
- `margin` → `epsilon`

**Tunable Parameters:** `cost`, `rbf_sigma`, `margin`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'svm_rbf' is not defined"
spec = svm_rbf(cost=tune(), rbf_sigma=tune())

grid = grid_regular({
    "cost": {"range": (0.1, 10), "trans": "log"},
    "rbf_sigma": {"range": (0.001, 1), "trans": "log"}
}, levels=5)
```

**Use Cases:**
- Non-linear relationships
- Small to medium datasets
- Works well in high dimensions
- Kernel trick for complex patterns
- Regression with outlier robustness (epsilon tube)

**Example:**
```python
from py_parsnip import svm_rbf

# Default SVM-RBF
spec = svm_rbf()

# Higher cost (less regularization)
spec = svm_rbf(cost=10.0)

# Specific gamma and narrow epsilon tube
spec = svm_rbf(rbf_sigma=0.1, margin=0.05)
```

---

### 5.2 svm_linear()

**Purpose:** SVM with linear kernel.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
svm_linear(
    cost: Optional[float] = None,
    margin: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `cost` (float or None): Regularization parameter C (default: 1.0)
- `margin` (float or None): Epsilon in epsilon-SVR (default: 0.0)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Regression only

**Available Engines:** sklearn (LinearSVR)

**Engine Parameter Mappings:**
- `cost` → `C`
- `margin` → `epsilon`

**Tunable Parameters:** `cost`, `margin`

**Use Cases:**
- Linear relationships
- Faster than RBF kernel
- Scales better to large datasets
- When linear decision boundary sufficient

**Example:**
```python
from py_parsnip import svm_linear

# Default linear SVM
spec = svm_linear()

# Less regularization
spec = svm_linear(cost=10.0)

# Wider epsilon tube
spec = svm_linear(margin=0.2)
```

---

### 5.3 svm_poly()

**Purpose:** SVM with polynomial kernel.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
svm_poly(
    cost: Optional[float] = None,
    degree: Optional[int] = None,
    scale_factor: Optional[float] = None,
    margin: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `cost` (float or None): Regularization parameter C (default: 1.0)
- `degree` (int or None): Polynomial degree (default: 3)
  - 2 = quadratic
  - 3 = cubic
  - Higher = more complex
- `scale_factor` (float or None): Polynomial kernel coefficient (gamma)
  - Default: "scale"
- `margin` (float or None): Epsilon in epsilon-SVR (default: 0.1)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Regression only

**Available Engines:** sklearn (SVR with poly kernel)

**Engine Parameter Mappings:**
- `cost` → `C`
- `degree` → `degree`
- `scale_factor` → `gamma`
- `margin` → `epsilon`

**Tunable Parameters:** `cost`, `degree`, `scale_factor`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'svm_poly' is not defined"
spec = svm_poly(cost=tune(), degree=tune())

grid = grid_regular({
    "cost": {"range": (0.1, 10), "trans": "log"},
    "degree": {"range": (2, 5)}
}, levels=4)
```

**Use Cases:**
- Polynomial relationships
- Interaction effects automatic
- More flexible than linear
- Interpretable polynomial features

**Example:**
```python
from py_parsnip import svm_poly

# Default (cubic polynomial)
spec = svm_poly()

# Quadratic
spec = svm_poly(degree=2)

# Quartic with higher cost
spec = svm_poly(cost=10.0, degree=4)
```

---

## 6. INSTANCE-BASED & ADAPTIVE

### 6.1 nearest_neighbor()

**Purpose:** k-Nearest Neighbors regression/classification.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
nearest_neighbor(
    neighbors: Optional[int] = None,
    weight_func: Optional[str] = None,
    dist_power: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```

**Parameters:**
- `neighbors` (int or None): Number of neighbors (default: 5)
  - Lower = more flexible, higher variance
  - Higher = smoother, lower variance
  - Typical range: 3 to 20
- `weight_func` (str or None): Weight function
  - `"uniform"`: All neighbors weighted equally (default)
  - `"distance"`: Closer neighbors have more influence
- `dist_power` (float or None): Minkowski distance power (default: 2)
  - 1 = Manhattan distance (city block)
  - 2 = Euclidean distance
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Unknown (set via `.set_mode()`)

**Available Engines:** sklearn (KNeighborsRegressor/Classifier)

**Engine Parameter Mappings:**
- `neighbors` → `n_neighbors`
- `weight_func` → `weights`
- `dist_power` → `p`

**Tunable Parameters:** `neighbors`, `weight_func`, `dist_power`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'nearest_neighbor' is not defined"
spec = nearest_neighbor(
    neighbors=tune(),
    weight_func=tune()
).set_mode('regression')

grid = grid_regular({
    "neighbors": {"range": (3, 15)},
    "weight_func": ["uniform", "distance"]
}, levels=5)
```

**Use Cases:**
- Non-parametric regression
- No training phase (lazy learning)
- Works well with local patterns
- Simple and interpretable
- Good for spatial data

**Example:**
```python
from py_parsnip import nearest_neighbor

# Default k-NN (5 neighbors)
spec = nearest_neighbor().set_mode('regression')

# 10 neighbors with distance weighting
spec = nearest_neighbor(
    neighbors=10,
    weight_func="distance"
).set_mode('regression')

# Manhattan distance
spec = nearest_neighbor(
    neighbors=7,
    dist_power=1
).set_mode('classification')
```

---

### 6.2 mars()

**Purpose:** Multivariate Adaptive Regression Splines.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
mars(
    num_terms: Optional[int] = None,
    prod_degree: Optional[int] = None,
    prune_method: Optional[str] = None,
    engine: str = "pyearth"
) -> ModelSpec
```

**Parameters:**
- `num_terms` (int or None): Maximum number of terms (controls complexity)
  - Higher = more complex model
  - Typical range: 5 to 50
- `prod_degree` (int or None): Maximum interaction degree (default: 1)
  - 1 = no interactions (additive model)
  - 2 = pairwise interactions
  - Higher = more complex interactions
- `prune_method` (str or None): Pruning method
  - `"none"`: No pruning
  - `"forward"`: Forward selection only
  - `"backward"`: Forward + backward pruning (recommended)
- `engine` (str): Computational engine (default: "pyearth")

**Mode:** Regression only

**Available Engines:** pyearth

**Tunable Parameters:** `num_terms`, `prod_degree`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'mars' is not defined. Did you mean: 'vars'?"
spec = mars(num_terms=tune(), prod_degree=tune())

grid = grid_regular({
    "num_terms": {"range": (5, 30)},
    "prod_degree": {"range": (1, 3)}
}, levels=4)
```

**Use Cases:**
- Automatic non-linearity detection
- Piecewise linear functions (hinge functions)
- Feature interactions automatically discovered
- Interpretable splines (can see breakpoints)

**Example:**
```python
from py_parsnip import mars

# Basic MARS
spec = mars()

# Control complexity
spec = mars(num_terms=10, prod_degree=1)

# Allow pairwise interactions
spec = mars(num_terms=20, prod_degree=2, prune_method="backward")
```

**Note:** pyearth has Python 3.10+ compatibility issues. Consider alternatives if needed.

---

### 6.3 mlp()

**Purpose:** Multi-Layer Perceptron neural network.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
mlp(
    hidden_units: Union[int, Tuple[int, ...], NoneType] = None,
    penalty: Optional[float] = None,
    epochs: Optional[int] = None,
    learn_rate: Optional[float] = None,
    activation: Optional[str] = None,
    early_stopping: Optional[bool] = None,
    validation_fraction: Optional[float] = None,
    n_iter_no_change: Optional[int] = None,
    engine: str = "sklearn"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `early_stopping`: Whether to use early stopping (terminate training when the validation score stops improving). - For
- `n_iter_no_change`: Patience — number of iterations with no validation improvement to wait before early stopping triggers. Only active with ``early_stopping=True``. - For
- `validation_fraction`: Proportion of training data held out as the validation set for early stopping. Only used when ``early_stopping=True``. - For


**Parameters:**
- `hidden_units` (int, tuple, or None): Hidden layer architecture
  - int: Single layer (e.g., 50 means one layer with 50 neurons)
  - tuple: Multiple layers (e.g., (100, 50, 25) means 3 layers)
  - Default: (100,)
- `penalty` (float or None): L2 regularization (alpha, default: 0.0001)
- `epochs` (int or None): Maximum training iterations (default: 200)
- `learn_rate` (float or None): Initial learning rate (default: 0.001)
- `activation` (str or None): Activation function
  - `"relu"` (default) - Rectified Linear Unit
  - `"tanh"` - Hyperbolic tangent
  - `"logistic"` - Sigmoid
  - `"identity"` - Linear (no activation)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Unknown (set via `.set_mode()`)

**Available Engines:** sklearn (MLPRegressor/Classifier)

**Engine Parameter Mappings:**
- `hidden_units` → `hidden_layer_sizes`
- `penalty` → `alpha`
- `epochs` → `max_iter`
- `learn_rate` → `learning_rate_init`
- `activation` → `activation`

**Tunable Parameters:** `hidden_units`, `penalty`, `epochs`, `learn_rate`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'mlp' is not defined. Did you mean: 'map'?"
spec = mlp(
    hidden_units=tune(),
    penalty=tune(),
    epochs=tune()
).set_mode('regression')

grid = grid_regular({
    "hidden_units": [(50,), (100,), (100, 50)],
    "penalty": {"range": (0.0001, 0.1), "trans": "log"},
    "epochs": {"range": (100, 500)}
}, levels=3)
```

**Use Cases:**
- Complex non-linear patterns
- Deep learning for tabular data
- Feature interactions automatic
- Universal function approximation
- Works well with large datasets

**Example:**
```python
from py_parsnip import mlp

# Default MLP (single layer, 100 units)
spec = mlp().set_mode('regression')

# Custom single layer
spec = mlp(hidden_units=50).set_mode('regression')

# Two hidden layers
spec = mlp(hidden_units=(100, 50)).set_mode('regression')

# Three layers with regularization
spec = mlp(
    hidden_units=(100, 50, 25),
    penalty=0.01,
    epochs=500
).set_mode('regression')

# Tanh activation
spec = mlp(activation="tanh").set_mode('classification')
```

---

### 6.4 naive_bayes() — Classification

**Purpose:** Gaussian Naive Bayes classifier. Assumes feature independence given the class label. Fast, interpretable, and surprisingly effective for high-dimensional or text-like data.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
naive_bayes(
    smoothness: Optional[float] = None,
    engine: str = "sklearn"
) -> ModelSpec
```
**Parameters:**
- `smoothness` (float or None): Smoothing parameter; for the sklearn Gaussian engine it is `var_smoothing`, the portion of the largest feature variance added to all variances for numerical stability. `None` resolves at fit time to the engine's own default (sklearn's `GaussianNB` uses `var_smoothing=1e-9`)
  - Increase if predictions are unstable or features have very small variance
  - Typical range: `1e-12` to `1e-6`
  - The older name `var_smoothing` is not an argument of `naive_bayes()` (checked with `inspect.signature`)
- `engine` (str): Computational engine (default: "sklearn")

**Mode:** Classification only

**Available Engines:** sklearn (GaussianNB)

**Tunable Parameters:** `smoothness`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'naive_bayes' is not defined"
spec = naive_bayes(smoothness=tune()).set_mode("classification")

grid = grid_regular({
    "smoothness": {"range": (1e-12, 1e-6), "trans": "log"},
}, levels=7)
```

**Use Cases:**
- Baseline classifier for any classification problem
- High-dimensional feature spaces (many predictors relative to observations)
- Real-time classification (extremely fast inference)
- Robust to irrelevant features under the independence assumption
- Multi-class problems without extra configuration

**Prediction Types:**
- `type="class"` → `.pred_class` column (predicted class label)
- `type="prob"` → `.pred_<classname>` columns (one column per class, sums to 1.0)

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import naive_bayes

# Basic classification
model = naive_bayes(smoothness=1e-9).set_engine("sklearn")
fit = model.fit(train_data, formula="class ~ x1 + x2 + x3")

# Class label predictions
preds_class = fit.predict(test_data, type="class")
print(preds_class[".pred_class"])

# Probability predictions (one column per class)
preds_prob = fit.predict(test_data, type="prob")
# Columns: .pred_class_a, .pred_class_b, ... (named from training class levels)

# Extract standardised outputs
outputs, coefs, stats = fit.extract_outputs()

# Compare against other classifiers in a WorkflowSet
from py_parsnip import rand_forest, decision_tree
from py_workflowsets import WorkflowSet

models = [
    naive_bayes().set_mode("classification"),
    rand_forest(trees=100).set_mode("classification"),
    decision_tree().set_mode("classification"),
]
wf_set = WorkflowSet.from_cross(["class ~ x1 + x2 + x3"], models)
```

**Notes:**
- Classification-only; will raise an error if used in regression mode
- Assumes continuous features follow a Gaussian distribution per class
- Does not produce a coefficients DataFrame (model has no explicit coefficients)
- `var_smoothing` is the only tunable hyperparameter

---

### 6.5 discrim_linear() — Classification

**Purpose:** Linear Discriminant Analysis (shared-covariance Gaussian classifier). Port of R `discrim::discrim_linear()`. Linear decision boundaries.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
discrim_linear(
    penalty: Optional[float] = None,
    regularization_method: Optional[str] = None,
    engine: str = "sklearn",
) -> ModelSpec
```

**Parameters:**
- `penalty` (float or None): Covariance shrinkage in `[0, 1]`. Maps to sklearn `shrinkage`. Supplying it switches the solver from `svd` to `lsqr` unless `solver` is set via `set_args()`.
- `regularization_method` (str or None): `"shrink_cov"` uses Ledoit-Wolf `shrinkage="auto"` when `penalty` is omitted. R sparsediscrim `"diagonal"` / `"min_distance"` / `"shrink_mean"` raise at fit time.
- `engine` (str): `"sklearn"` only.

**Mode:** Classification only

**Available Engines:** sklearn (`LinearDiscriminantAnalysis`)

**Prediction Types:** `type="class"` → `.pred_class`; `type="prob"` → `.pred_<class>`

**Notes:**
- NaNs in predictors raise; impute or `step_naomit` first
- An `Intercept` column is dropped (collinear with class means)
- `type="numeric"` / `"conf_int"` raise

**Example:**
```python
from py_parsnip import discrim_linear

spec = discrim_linear()
spec = discrim_linear(penalty=0.3)
spec = discrim_linear(regularization_method="shrink_cov")
```

---

### 6.6 discrim_quad() — Classification

**Purpose:** Quadratic Discriminant Analysis (per-class covariance). Port of R `discrim::discrim_quad()`. Use when class spreads differ; use LDA when they don't.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
discrim_quad(
    regularization: Optional[float] = None,
    engine: str = "sklearn",
) -> ModelSpec
```

**Parameters:**
- `regularization` (float or None): Per-class covariance regularizer in `[0, 1]`. Maps to sklearn `reg_param`. Default `None` → `0.0`.
- `engine` (str): `"sklearn"` only.

**Mode:** Classification only

**Available Engines:** sklearn (`QuadraticDiscriminantAnalysis`)

**Prediction Types:** Same as `discrim_linear`

**Example:**
```python
from py_parsnip import discrim_quad

spec = discrim_quad()
spec = discrim_quad(regularization=0.1)
```

---

## 7. RULE-BASED MODELS

### 7.1 rule_fit()

**Purpose:** Interpretable rule-based modeling via RuleFit.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
rule_fit(
    max_rules: Optional[int] = None,
    tree_depth: Optional[int] = None,
    penalty: Optional[float] = None,
    tree_generator: Optional[str] = None,
    engine: str = "imodels",
    trees: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[int] = None
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `learn_rate`: (``xrf`` only) XGBoost learning rate. Default 0.3.
- `loss_reduction`: (``xrf`` only) minimum loss reduction to split (``gamma``). Default 0.
- `min_n`: (``xrf`` only) minimum sum of instance hessian per child (``min_child_weight``). Default 1.
- `mtry`: (``xrf`` only) number of predictors sampled at each split (converted to ``colsample_bynode = mtry / n_predictors``). Default: all.
- `sample_size`: (``xrf`` only) row subsample fraction per tree, in (0, 1]. Default 1.
- `trees`: (``xrf`` only) number of XGBoost boosting rounds. Default 15.


**Parameters:**
- `max_rules` (int or None): Maximum number of rules to use (default: 10)
  - Controls model complexity
- `tree_depth` (int or None): Maximum depth for tree generation (default: 3)
  - Controls rule complexity
- `penalty` (float or None): L1 regularization (alpha, default: 0.0)
  - For sparse rule selection
- `tree_generator` (str or None): Algorithm for tree generation
- `engine` (str): Computational engine (default: "imodels")

**Mode:** Unknown (set via `.set_mode()`)

**Available Engines:** imodels (interpretable models library)

**Engine Parameter Mappings:**
- `max_rules` → `max_rules`
- `tree_depth` → `tree_size`
- `penalty` → `alpha`
- `tree_generator` → `tree_generator`

**Tunable Parameters:** `max_rules`, `tree_depth`, `penalty`

**Use Cases:**
- Interpretable rules extracted from trees
- Combines linear model + rule features
- L1 regularization for sparsity
- Human-readable if-then rules
- Alternative to decision trees for interpretability

**Example:**
```python
from py_parsnip import rule_fit

# Default RuleFit
spec = rule_fit().set_mode('regression')

# More rules
spec = rule_fit(max_rules=20).set_mode('regression')

# Deeper trees for complex rules
spec = rule_fit(
    max_rules=15,
    tree_depth=5
).set_mode('classification')

# With L1 regularization
spec = rule_fit(
    max_rules=30,
    penalty=0.01
).set_mode('regression')
```

---

## 8. TIME SERIES MODELS

### 8.1 arima_reg()

**Purpose:** ARIMA/SARIMA for time series modeling.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
arima_reg(
    seasonal_period: Optional[int] = None,
    non_seasonal_ar: Optional[int] = None,
    non_seasonal_differences: int = 0,
    non_seasonal_ma: Optional[int] = None,
    seasonal_ar: int = 0,
    seasonal_differences: int = 0,
    seasonal_ma: int = 0,
    with_intercept: bool = True,
    engine: str = "statsmodels"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `with_intercept`: Whether to include an intercept/constant term (default True). Maps to statsmodels trend="c" (True) or trend="n" (False).


**Parameters:**
- `seasonal_period` (int or None): Seasonal cycle length
  - 12 for monthly yearly patterns
  - 7 for weekly patterns in daily data
  - 24 for daily patterns in hourly data
- `non_seasonal_ar` (int): AR order (p) - autoregressive lags (default: 0)
- `non_seasonal_differences` (int): Differencing order (d) - for stationarity (default: 0)
- `non_seasonal_ma` (int): MA order (q) - moving average lags (default: 0)
- `seasonal_ar` (int): Seasonal AR order (P) - seasonal autoregressive (default: 0)
- `seasonal_differences` (int): Seasonal differencing (D) - seasonal stationarity (default: 0)
- `seasonal_ma` (int): Seasonal MA order (Q) - seasonal moving average (default: 0)
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:**
1. **statsmodels** (default) - Manual ARIMA(p,d,q)(P,D,Q)[m] specification
2. **auto_arima** - Automatic order selection via pmdarima

**Engine Parameter Mappings:**

**statsmodels:**
- Parameters used directly to create ARIMA(p,d,q)(P,D,Q)[m]

**auto_arima:**
- Parameters become MAX constraints for automatic search
- `non_seasonal_ar` → `max_p`
- `non_seasonal_differences` → `max_d`
- `non_seasonal_ma` → `max_q`
- `seasonal_ar` → `max_P`
- `seasonal_differences` → `max_D`
- `seasonal_ma` → `max_Q`
- `seasonal_period` → `m` (exact, not max)

**Tunable Parameters:** All order parameters

**Use Cases:**
- Time series with trend (use d > 0)
- Autocorrelated data
- Seasonal patterns (use P, D, Q, seasonal_period)
- Linear temporal dynamics
- Classic time series forecasting

**Example:**
```python
from py_parsnip import arima_reg

# Simple ARIMA(1,1,1)
spec = arima_reg(
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1
)

# SARIMA(1,1,1)(1,1,1)[12] for monthly data
spec = arima_reg(
    seasonal_period=12,
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    seasonal_ar=1,
    seasonal_differences=1,
    seasonal_ma=1
)

# Auto ARIMA (automatic order selection)
spec = arima_reg().set_engine("auto_arima")

# Auto ARIMA with max constraints
spec = arima_reg(
    non_seasonal_ar=3,  # max_p=3
    non_seasonal_ma=3   # max_q=3
).set_engine("auto_arima")
```

**Note on auto_arima:** pmdarima 2.0.4 has numpy 2.x compatibility issues. Use statsmodels engine or downgrade numpy to 1.26.x.

---

### 8.2 prophet_reg()

**Purpose:** Facebook Prophet for time series with strong seasonality.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
prophet_reg(
    growth: Literal['linear', 'logistic'] = "linear",
    changepoint_prior_scale: Optional[float] = None,
    seasonality_prior_scale: Optional[float] = None,
    seasonality_mode: Literal['additive', 'multiplicative'] = "additive",
    n_changepoints: Optional[int] = None,
    changepoint_range: Optional[float] = None,
    seasonality_yearly: Union[Literal['auto'], bool] = "auto",
    seasonality_weekly: Union[Literal['auto'], bool] = "auto",
    seasonality_daily: Union[Literal['auto'], bool] = "auto",
    cap: Optional[float] = None,
    floor: Optional[float] = None,
    engine: str = "prophet"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `cap`: Carrying capacity for logistic growth (upper bound). Required when growth='logistic'. Applied as a constant to all rows.
- `floor`: Floor value for logistic growth (lower bound). Optional even when growth='logistic'. Applied as a constant to all rows.


**Parameters:**
- `growth` (str): Trend model
  - `"linear"` (default) - Linear trend
  - `"logistic"` - Logistic growth (requires cap/floor in data)
- `changepoint_prior_scale` (float): Trend flexibility (default: 0.05)
  - Larger = more flexible/responsive trend
  - Smaller = smoother/more stable trend
  - Typical range: 0.001 to 0.5
- `seasonality_prior_scale` (float): Seasonality flexibility (default: 10.0)
  - Larger = more flexible seasonality
  - Smaller = smoother seasonality
  - Typical range: 0.1 to 20
- `seasonality_mode` (str): Component combination
  - `"additive"`: y = trend + seasonality + holidays + error
  - `"multiplicative"`: y = trend * (1 + seasonality + holidays) + error
- `n_changepoints` (int): Number of potential changepoints (default: 25)
- `changepoint_range` (float): Proportion for changepoints (default: 0.8)
  - Only first 80% of data used for changepoint detection
- `seasonality_yearly` (str/bool): Yearly seasonality
  - `"auto"`: Prophet decides based on data frequency (default)
  - `True`: Force on
  - `False`: Turn off
- `seasonality_weekly` (str/bool): Weekly seasonality toggle
- `seasonality_daily` (str/bool): Daily seasonality toggle
- `engine` (str): Computational engine (default: "prophet")

**Mode:** Regression only

**Available Engines:** prophet (Facebook Prophet)

**Tunable Parameters:** `changepoint_prior_scale`, `seasonality_prior_scale`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'prophet_reg' is not defined"
spec = prophet_reg(
    changepoint_prior_scale=tune(),
    seasonality_prior_scale=tune()
)

grid = grid_regular({
    "changepoint_prior_scale": {"range": (0.001, 0.5), "trans": "log"},
    "seasonality_prior_scale": {"range": (0.1, 20), "trans": "log"}
}, levels=5)
```

**Use Cases:**
- Strong seasonal patterns (daily/weekly/yearly)
- Multiple seasonality components
- Trend changes (automatic changepoint detection)
- Holiday effects (can add custom holidays)
- Missing data robust
- Human-scale time series (minutes to years)

**Example:**
```python
from py_parsnip import prophet_reg

# Basic Prophet
spec = prophet_reg()

# More flexible trend
spec = prophet_reg(changepoint_prior_scale=0.1)

# Multiplicative seasonality (for growing amplitude)
spec = prophet_reg(seasonality_mode='multiplicative')

# Logistic growth (saturating)
spec = prophet_reg(growth='logistic')

# Turn off all seasonality (for hybrid models)
spec = prophet_reg(
    seasonality_yearly=False,
    seasonality_weekly=False,
    seasonality_daily=False
)

# Very flexible seasonality
spec = prophet_reg(
    seasonality_prior_scale=20.0,
    seasonality_mode='additive'
)
```

---

### 8.3 exp_smoothing()

**Purpose:** Exponential Smoothing (ETS) models.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
exp_smoothing(
    seasonal_period: Optional[int] = None,
    error: Optional[Literal["additive", "multiplicative"]] = "additive",
    trend: Optional[Literal["additive", "multiplicative"]] = None,
    season: Optional[Literal["additive", "multiplicative"]] = None,
    damping: bool = False,
    engine: str = "statsmodels"
) -> ModelSpec
```

**Parameters:**
- `seasonal_period` (int or None): Seasonal cycle length (required if season is set)
- `error` (str or None): Error type (default: "additive")
  - `"additive"` or `"multiplicative"`
- `trend` (str or None): Trend component
  - `None` (no trend)
  - `"additive"` (linear trend)
  - `"multiplicative"` (exponential trend)
- `season` (str or None): Seasonal component
  - `None` (no seasonality)
  - `"additive"` (constant seasonal amplitude)
  - `"multiplicative"` (seasonal amplitude scales with level)
- `damping` (bool): Use damped trend (requires trend to be set, default: False)
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels (ExponentialSmoothing)

**Model Variants:**
- **Simple ES**: trend=None, season=None (SES)
- **Holt's Linear**: trend="additive", season=None
- **Holt-Winters Additive**: trend="additive", season="additive"
- **Holt-Winters Multiplicative**: trend="multiplicative", season="multiplicative"

**Use Cases:**
- Weighted average forecasting
- Smooth time series
- Exponentially decaying weights on past observations
- Level/trend/seasonal decomposition
- When recent past more important than distant past

**Example:**
```python
from py_parsnip import exp_smoothing

# Simple Exponential Smoothing (level only)
spec = exp_smoothing()

# Holt's Linear (level + linear trend)
spec = exp_smoothing(trend="additive")

# Holt-Winters Additive (level + trend + seasonal)
spec = exp_smoothing(
    seasonal_period=12,
    trend="additive",
    season="additive"
)

# Damped Holt-Winters
spec = exp_smoothing(
    seasonal_period=12,
    trend="additive",
    season="multiplicative",
    damping=True
)

# Multiplicative Holt-Winters (for exponential growth)
spec = exp_smoothing(
    seasonal_period=12,
    error="multiplicative",
    trend="multiplicative",
    season="multiplicative"
)
```

---

### 8.4 seasonal_reg()

**Purpose:** STL decomposition + forecasting for complex seasonality.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
seasonal_reg(
    seasonal_period_1: Optional[int] = None,
    seasonal_period_2: Optional[int] = None,
    seasonal_period_3: Optional[int] = None,
    engine: str = "statsmodels"
) -> ModelSpec
```

**Parameters:**
- `seasonal_period_1` (int or None): Primary seasonal period (required)
  - 7 for weekly patterns in daily data
  - 12 for yearly patterns in monthly data
  - 24 for daily patterns in hourly data
- `seasonal_period_2` (int or None): Secondary seasonal period (optional)
  - 365 for yearly patterns in daily data (with weekly as primary)
- `seasonal_period_3` (int or None): Tertiary seasonal period (optional)
  - For triple seasonality (rare)
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels (STL + ARIMA)

**Use Cases:**
- Complex/multiple seasonal patterns
- When SARIMA/Holt-Winters insufficient
- Robust to outliers (LOESS-based)
- Visualize decomposed components (trend, seasonal, residual)
- Non-stationary seasonality

**Example:**
```python
from py_parsnip import seasonal_reg

# Weekly seasonality in daily data
spec = seasonal_reg(seasonal_period_1=7)

# Weekly + yearly in daily data
spec = seasonal_reg(
    seasonal_period_1=7,     # weekly
    seasonal_period_2=365    # yearly
)

# Hourly + daily + weekly patterns
spec = seasonal_reg(
    seasonal_period_1=24,    # daily (hourly data)
    seasonal_period_2=168,   # weekly (24*7)
    seasonal_period_3=8760   # yearly (24*365)
)

# Monthly yearly seasonality
spec = seasonal_reg(seasonal_period_1=12)
```

---

### 8.5 varmax_reg()

**Purpose:** Multivariate time series (Vector ARMA with exogenous variables).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
varmax_reg(
    non_seasonal_ar: int = 1,
    non_seasonal_ma: int = 0,
    trend: Literal["n", "c", "t", "ct"] = "c",
    engine: str = "statsmodels"
) -> ModelSpec
```

**Parameters:**
- `non_seasonal_ar` (int): AR order (p) - past time steps (default: 1)
- `non_seasonal_ma` (int): MA order (q) - past errors (default: 0)
- `trend` (str): Trend component
  - `"n"`: No trend
  - `"c"`: Constant (intercept) - default
  - `"t"`: Linear time trend
  - `"ct"`: Both constant and time trend
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels (VARMAX)

**CRITICAL REQUIREMENT:** Must have 2+ outcome variables in formula

```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# CORRECT - Multiple outcomes
fit = spec.fit(data, "y1 + y2 ~ date")              # Bivariate
fit = spec.fit(data, "y1 + y2 + y3 ~ date")         # Trivariate
fit = spec.fit(data, "sales + revenue ~ date + x")  # With exogenous

# ERROR - Single outcome not allowed
fit = spec.fit(data, "y ~ date")  # ValueError!
```

**Tunable Parameters:** `non_seasonal_ar`, `non_seasonal_ma`

**Use Cases:**
- Multiple correlated time series
- Cross-variable dynamics (how y1 affects y2)
- Joint forecasting (forecast multiple variables together)
- Interdependent outcomes (Granger causality)
- Multivariate impulse response analysis

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import varmax_reg

# Basic VAR(1) model (no MA component)
spec = varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0)
fit = spec.fit(data, "sales + revenue ~ date")

# VARMA(2,1) model
spec = varmax_reg(non_seasonal_ar=2, non_seasonal_ma=1)
fit = spec.fit(data, "y1 + y2 ~ date")

# VAR(2) with time trend
spec = varmax_reg(
    non_seasonal_ar=2,
    non_seasonal_ma=0,
    trend="ct"
)
fit = spec.fit(data, "price + volume + volatility ~ date")

# With exogenous variables
fit = spec.fit(data, "sales + profit ~ date + marketing_spend")
```

---

### 8.6 neural_prophet_reg()

**Purpose:** NeuralProphet deep learning time series model combining Prophet decomposition with AR-Net neural networks.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
neural_prophet_reg(
    # Growth & Trend
    growth: Literal["linear", "discontinuous", "off"] = "linear",
    n_changepoints: int = 10,
    changepoints_range: float = 0.8,
    trend_reg: float = 0.0,
    # Seasonality
    yearly_seasonality: Union[Literal["auto"], bool, int] = "auto",
    weekly_seasonality: Union[Literal["auto"], bool, int] = "auto",
    daily_seasonality: Union[Literal["auto"], bool, int] = "auto",
    seasonality_mode: Literal["additive", "multiplicative"] = "additive",
    seasonality_reg: float = 0.0,
    # AR-Net (autoregressive neural network)
    n_lags: int = 0,
    ar_reg: float = 0.0,
    num_hidden_layers: int = 0,
    d_hidden: Optional[int] = None,
    # Training
    epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    loss_func: Literal["Huber", "MSE", "MAE"] = "Huber",
    # Uncertainty
    quantiles: Optional[List[float]] = None,
    # System
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto",
    random_seed: Optional[int] = None,
    engine: str = "neuralprophet"
) -> ModelSpec
```

**Parameters:**

*Growth & Trend:*
- `growth` (str): Trend type
  - `"linear"`: Linear trend (default)
  - `"discontinuous"`: Allows discontinuous changes at changepoints
  - `"off"`: No trend component
- `n_changepoints` (int): Number of potential trend changepoints (default: 10)
- `changepoints_range` (float): Proportion of history for changepoints (default: 0.8)
- `trend_reg` (float): Regularization for trend flexibility (default: 0.0)

*Seasonality:*
- `yearly_seasonality` (str/bool/int): Yearly seasonality
  - `"auto"`: Automatically detected (default)
  - `True`/`False`: Force on/off
  - `int`: Number of Fourier terms
- `weekly_seasonality` (str/bool/int): Weekly seasonality (same options)
- `daily_seasonality` (str/bool/int): Daily seasonality (same options)
- `seasonality_mode` (str): How seasonality combines with trend
  - `"additive"`: y = trend + seasonality (default)
  - `"multiplicative"`: y = trend * seasonality
- `seasonality_reg` (float): Regularization for seasonality (default: 0.0)

*AR-Net (Autoregressive Neural Network):*
- `n_lags` (int): Number of autoregressive lags (default: 0, disabled)
  - Set > 0 to enable AR-Net autoregression
  - Typical values: 7, 14, 30 for daily data
- `ar_reg` (float): Regularization for AR coefficients (default: 0.0)
- `num_hidden_layers` (int): Number of hidden layers in AR-Net (default: 0)
  - 0: Linear AR model
  - 1+: Deep AR-Net
- `d_hidden` (int or None): Size of hidden layers (default: auto-determined)

*Training:*
- `epochs` (int or None): Training epochs (default: auto-determined)
- `learning_rate` (float or None): Learning rate (default: auto-determined)
- `batch_size` (int or None): Batch size (default: auto-determined)
- `loss_func` (str): Loss function
  - `"Huber"`: Huber loss, robust to outliers (default)
  - `"MSE"`: Mean squared error
  - `"MAE"`: Mean absolute error

*Uncertainty:*
- `quantiles` (list or None): Quantiles for prediction intervals
  - Example: [0.05, 0.5, 0.95] for 90% interval

*System:*
- `device` (str): Computation device
  - `"auto"`: Automatically select GPU/CPU (default)
  - `"cpu"`: Force CPU
  - `"cuda"`: Force NVIDIA GPU
  - `"mps"`: Force Apple Silicon GPU
- `random_seed` (int or None): Random seed for reproducibility
- `engine` (str): Computational engine (default: "neuralprophet")

**Mode:** Regression only

**Available Engines:** neuralprophet (requires `pip install neuralprophet`)

**Tunable Parameters:** `n_lags`, `num_hidden_layers`, `d_hidden`, `epochs`, `learning_rate`, `trend_reg`, `seasonality_reg`, `ar_reg`

**Recommended Tuning Grid:**
```python title="Illustrative: NameError. NameError: name 'neural_prophet_reg' is not defined"
spec = neural_prophet_reg(
    n_lags=tune(),
    num_hidden_layers=tune(),
    learning_rate=tune()
)

grid = grid_regular({
    "n_lags": {"range": (7, 30)},
    "num_hidden_layers": {"range": (0, 2)},
    "learning_rate": {"range": (0.001, 0.1), "trans": "log"}
}, levels=3)
```

**Use Cases:**
- Time series with strong autocorrelation (enable AR-Net)
- Complex seasonal patterns (deep learning captures non-linear seasonality)
- When Prophet alone is insufficient
- GPU-accelerated time series forecasting
- Prediction intervals via quantile regression
- Combining decomposition with deep learning

**Key Features vs Prophet:**
- AR-Net: Neural network autoregression (not in Prophet)
- Deep learning: Multi-layer architectures for complex patterns
- GPU acceleration: PyTorch backend enables CUDA/MPS
- Quantile prediction: Native uncertainty quantification
- Regularization: Fine-grained control over trend/seasonality/AR

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import neural_prophet_reg

# Basic NeuralProphet (similar to Prophet)
spec = neural_prophet_reg()
fit = spec.fit(data, 'y ~ ds')

# Enable AR-Net with 7 lags (autoregressive component)
spec = neural_prophet_reg(n_lags=7)
fit = spec.fit(data, 'y ~ ds')

# Deep AR-Net with 2 hidden layers
spec = neural_prophet_reg(
    n_lags=14,
    num_hidden_layers=2,
    d_hidden=64
)

# Prediction intervals via quantiles
spec = neural_prophet_reg(quantiles=[0.05, 0.5, 0.95])

# Force GPU acceleration (NVIDIA)
spec = neural_prophet_reg(device='cuda')

# Turn off trend for pure AR model
spec = neural_prophet_reg(growth='off', n_lags=30)

# Multiplicative seasonality for exponential growth
spec = neural_prophet_reg(
    seasonality_mode='multiplicative',
    n_lags=7
)

# With regularization to prevent overfitting
spec = neural_prophet_reg(
    n_lags=14,
    ar_reg=0.1,
    trend_reg=0.1,
    seasonality_reg=0.1
)
```

**Data Requirements:**
- NeuralProphet expects data with:
  - `ds`: datetime column
  - `y`: target value column
  - Additional columns as regressors (optional)

**Notes:**
- Requires neuralprophet package: `pip install neuralprophet`
- For time series with strong autocorrelation, enable AR-Net (`n_lags > 0`)
- For complex patterns, use deep AR-Net (`num_hidden_layers > 0`)
- GPU acceleration provides significant speedup for large datasets

---

### 8.7 tbats_reg()

**Purpose:** TBATS for complex seasonal patterns including multiple seasonal periods.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
tbats_reg(
    seasonal_period: Optional[List[int]] = None,
    use_arma_errors: bool = True,
    use_box_cox: Optional[bool] = None,
    use_trend: Optional[bool] = None,
    use_damped_trend: Optional[bool] = None,
    engine: str = "statsforecast"
) -> ModelSpec
```

**Parameters:**
- `seasonal_period` (list or None): Seasonal period lengths (required)
  - Single: `[7]` for weekly in daily data
  - Multiple: `[7, 365]` for weekly + yearly in daily data
  - `[24, 168]` for daily + weekly in hourly data
- `use_box_cox` (bool or None): Box-Cox transformation (True/False/None for auto)
- `use_trend` (bool or None): Include trend component (True/False/None for auto)
- `use_arma_errors` (bool): Model residuals with ARMA errors (default: False)
- `engine` (str): Computational engine (default: "statsforecast")

**Mode:** Regression only

**Available Engines:** statsforecast

**Tunable Parameters:** `use_box_cox`, `use_trend`, `use_arma_errors`

**Use Cases:**
- Multiple seasonal periods (e.g., daily + weekly + yearly)
- High-frequency data with complex seasonality
- Non-integer seasonal periods (e.g., 365.25 for yearly in daily data)
- When simpler models (ETS, ARIMA) cannot capture all seasonal patterns

**Example:**
```python
from py_parsnip import tbats_reg

# Weekly seasonality in daily data
spec = tbats_reg(seasonal_period=[7])

# Multiple seasonal periods (weekly + yearly)
spec = tbats_reg(seasonal_period=[7, 365])

# With ARMA errors for autocorrelated residuals
spec = tbats_reg(seasonal_period=[7], use_arma_errors=True)

# Hourly data with daily + weekly seasonality
spec = tbats_reg(seasonal_period=[24, 168])
```

**Notes:**
- Requires statsforecast package: `pip install statsforecast`
- TBATS stands for: Trigonometric seasonality, Box-Cox transformation, ARMA errors, Trend, Seasonal components
- Handles multiple seasonal periods natively (unlike ARIMA)
- Computationally more expensive than ETS/ARIMA for long series

---

### 8.8 theta_reg()

**Purpose:** Theta method for time series forecasting (M3 competition winner).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
theta_reg(
    seasonal_period: Optional[int] = None,
    decomposition_type: str = "multiplicative",
    engine: str = "statsforecast"
) -> ModelSpec
```

**Parameters:**
- `decomposition_type` (str): Seasonal decomposition type
  - `"multiplicative"` (default): For data with proportional seasonality
  - `"additive"`: For data with constant seasonal amplitude
- `seasonal_period` (int): Seasonal cycle length (default: 1 = no seasonality)
  - 12 for monthly data with yearly patterns
  - 7 for daily data with weekly patterns
- `engine` (str): Computational engine (default: "statsforecast")

**Mode:** Regression only

**Available Engines:** statsforecast

**Tunable Parameters:** `seasonal_period`, `decomposition_type`

**Use Cases:**
- Simple, robust baseline forecasting
- Non-seasonal or seasonal univariate time series
- When interpretability matters less than accuracy
- Competition-grade forecasting (won M3 competition)

**Example:**
```python
from py_parsnip import theta_reg

# Basic Theta (auto parameters)
spec = theta_reg()

# Monthly data with yearly seasonality
spec = theta_reg(seasonal_period=12)

# Additive decomposition
spec = theta_reg(decomposition_type="additive", seasonal_period=12)

# Daily data with weekly seasonality
spec = theta_reg(seasonal_period=7)
```

**Notes:**
- Requires statsforecast package: `pip install statsforecast`
- Simple yet surprisingly effective method
- Won the M3 forecasting competition

---

### 8.9 croston_reg()

**Purpose:** Croston's method for intermittent demand forecasting.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
croston_reg(
    method: str = "classic",
    alpha: Optional[float] = None,
    engine: str = "statsforecast"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `alpha`: float, optional SES smoothing parameter in (0, 1], applied to both the demand-size and inter-demand-interval components. Only meaningful for method="classic"/"sba" (statsforecast hardcodes their SES s


**Parameters:**
- `method` (str): Croston variant to use
  - `"classic"`: Original Croston method (default)
  - `"optimized"`: Optimized smoothing parameters
  - `"sba"`: Syntetos-Boylan Approximation (bias-corrected, generally recommended)
- `engine` (str): Computational engine (default: "statsforecast")

**Mode:** Regression only

**Available Engines:** statsforecast

**Tunable Parameters:** `method`

**Use Cases:**
- Intermittent demand (many zero observations)
- Spare parts inventory forecasting
- Slow-moving items (few but irregular demand events)
- Lumpy demand patterns
- When standard methods overpredict zeros

**Example:**
```python
from py_parsnip import croston_reg

# Classic Croston
spec = croston_reg()

# Optimized variant (fitted smoothing)
spec = croston_reg(method="optimized")

# SBA - bias-corrected (generally recommended)
spec = croston_reg(method="sba")
```

**Notes:**
- Requires statsforecast package: `pip install statsforecast`
- Separately models non-zero demand sizes and inter-arrival times
- SBA variant provides bias correction and is generally preferred
- Not suitable for continuous (non-intermittent) time series

---

### 8.10 stl_reg() — STL Decomposition

**Purpose:** Seasonal and Trend decomposition using Loess (STL). Decomposes a time series into trend, seasonal, and remainder components, then applies ARIMA(1,1,0) to the seasonally-adjusted series for forecasting. Ideal when the seasonal pattern is complex or evolving.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
stl_reg(
    seasonal_period: int = 12,
    trend_deg: int = 1,
    seasonal_deg: int = 1,
    low_pass_deg: int = 1,
    robust: bool = False,
    engine: str = "statsmodels"
) -> ModelSpec
```

**Parameters:**
- `seasonal_period` (int): Seasonal cycle length (default: 12)
  - 12 for monthly data with yearly seasonality
  - 7 for daily data with weekly seasonality
  - 4 for quarterly data
- `trend_deg` (int): Degree of locally fitted polynomial in the trend-cycle smoother (default: 1 = locally linear)
  - 0 = locally constant, 1 = locally linear
- `seasonal_deg` (int): Degree of locally fitted polynomial in the seasonal smoother (default: 1)
- `low_pass_deg` (int): Degree of the low-pass filter polynomial (default: 1)
- `robust` (bool): Whether to use a robust fitting procedure that downweights outliers (default: False)
  - Set `True` when the series contains outliers or level shifts
- `engine` (str): Computational engine (default: "statsmodels")

**Mode:** Regression only

**Available Engines:** statsmodels (STLForecast + ARIMA(1,1,0))

**Engine:** Uses the raw path (datetime index) — pass a date column in the formula.

**Tunable Parameters:** `seasonal_period`, `robust`

**Decomposition Strategy:**
1. Apply STL to decompose the series into: trend + seasonal + remainder
2. Fit ARIMA(1,1,0) to the seasonally-adjusted series (trend + remainder)
3. Forecast = ARIMA forecast + re-added seasonal component (extrapolated)

**Use Cases:**
- Strong, possibly evolving seasonality (STL adapts; classical decomposition does not)
- Outlier-robust decomposition (`robust=True`)
- When you want explicit trend/seasonal separation before modeling
- Monthly or quarterly economic/business data
- Complementary baseline alongside `arima_reg` and `exp_smoothing`

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import stl_reg
from py_workflows import workflow

# Monthly data with yearly seasonality
model = stl_reg(
    seasonal_period=12,
    trend_deg=1,
    seasonal_deg=1,
    robust=False,
).set_engine("statsmodels")

fit = model.fit(train_data, formula="y ~ date")
outputs, coefs, stats = fit.extract_outputs(test_data)
# outputs contains actuals, fitted, residuals, and split columns

# Robust fitting for data with outliers
model_robust = stl_reg(seasonal_period=12, robust=True).set_engine("statsmodels")

# Weekly seasonality in daily data
model_daily = stl_reg(seasonal_period=7).set_engine("statsmodels")

# Use within a workflow
wf = workflow().add_formula("sales ~ date").add_model(
    stl_reg(seasonal_period=12)
)
fit = wf.fit(train_data)
predictions = fit.predict(test_data)

# Compare with arima_reg in a WorkflowSet
from py_parsnip import arima_reg, exp_smoothing
from py_workflowsets import WorkflowSet

models = [
    stl_reg(seasonal_period=12),
    arima_reg(seasonal_period=12, non_seasonal_ar=1,
              non_seasonal_differences=1, non_seasonal_ma=1),
    exp_smoothing(),
]
wf_set = WorkflowSet.from_cross(["sales ~ date"], models)
```

**Notes:**
- Uses the raw fit path: formula should reference a datetime column (e.g., `"y ~ date"`)
- The ARIMA(1,1,0) sub-model order is fixed; use `arima_reg` for manual ARIMA order control
- Requires statsmodels >= 0.14.0 (STLForecast available from 0.13+)
- Not suitable for very short series (fewer than 2 full seasonal cycles)

---

### 8.11 auto_ces()

**Purpose:** Automatic Complex Exponential Smoothing (CES) via the statsforecast library. CES generalises ETS by using complex-valued smoothing, making it particularly effective for non-seasonal and mildly seasonal series without manual model selection.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
auto_ces(
    season_length: Optional[int] = None,
    model: str = "Z",
    engine: str = "statsforecast"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `season_length`: Length of the seasonal period - None: no seasonality (default) - Integer: seasonal period (e.g., 12 for monthly)


**Parameters:**
- `model` (str): CES variant to fit (default: `"Z"` = automatic selection)
  - `"Z"`: Auto-select best CES variant (default, recommended)
  - `"S"`: Simple CES (no seasonality)
  - `"P"`: Partial CES (seasonal component handled partially)
  - `"F"`: Full CES (full seasonal component)
- `engine` (str): Computational engine (default: "statsforecast")

**Mode:** Regression only

**Available Engines:** statsforecast (AutoCES)

**Tunable Parameters:** `model`

**Use Cases:**
- Univariate time series where ETS model selection is uncertain
- Non-seasonal or weakly seasonal data
- Fast, automatic baseline forecasting with competitive accuracy
- M3/M4 competition-style benchmarking

**Example:**
```python title="Illustrative: NameError. NameError: name 'ts_data' is not defined"
from py_parsnip import auto_ces

# Automatic selection (recommended)
spec = auto_ces()
fit = spec.fit(ts_data, "y ~ .", date_col="date")

# Force Simple CES (no seasonality)
spec = auto_ces(model="S")
fit = spec.fit(ts_data, "y ~ .", date_col="date")

# Full CES (with seasonality)
spec = auto_ces(model="F")
fit = spec.fit(ts_data, "y ~ .", date_col="date")

outputs, coefficients, stats = fit.extract_outputs()
```

**Notes:**
- Requires statsforecast package: `pip install statsforecast`
- `"Z"` mode selects the best variant by minimising in-sample error — safe default
- CES is typically faster to fit than full ARIMA/ETS and competitive on M3/M4 benchmarks
- Pass `date_col="date"` when using `.fit()` directly

---

### 8.12 auto_theta()

**Purpose:** Automatic Theta method forecaster via statsforecast. Extends the classical Theta method (M3 competition winner) with automatic decomposition type selection and seasonal handling.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
auto_theta(
    season_length: Optional[int] = None,
    decomposition_type: str = "multiplicative",
    engine: str = "statsforecast"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `season_length`: Length of the seasonal period - None: no seasonality (default) - Integer: seasonal period (e.g., 12 for monthly, 7 for daily)


**Parameters:**
- `decomposition_type` (str): Seasonal decomposition type (default: `"multiplicative"`)
  - `"multiplicative"`: For data where seasonal amplitude grows with the level (default; most business data)
  - `"additive"`: For data with constant seasonal amplitude
- `engine` (str): Computational engine (default: "statsforecast")

**Mode:** Regression only

**Available Engines:** statsforecast (AutoTheta)

**Tunable Parameters:** `decomposition_type`

**Use Cases:**
- Automatic, robust univariate forecasting
- Monthly, quarterly, or yearly data with seasonality
- Fast competition-style baseline (Theta won M3 competition)
- When you want a reliable automatic method without manual parameter selection
- Comparison baseline alongside `arima_reg` and `exp_smoothing`

**Example:**
```python title="Illustrative: NameError. NameError: name 'ts_data' is not defined"
from py_parsnip import auto_theta

# Default (multiplicative decomposition, auto seasonal detection)
spec = auto_theta()
fit = spec.fit(ts_data, "y ~ .", date_col="date")

# Additive decomposition (constant seasonal amplitude)
spec = auto_theta(decomposition_type="additive")
fit = spec.fit(ts_data, "y ~ .", date_col="date")

# Compare with theta_reg in a WorkflowSet
from py_parsnip import theta_reg, auto_theta, exp_smoothing
from py_workflowsets import WorkflowSet

models = [auto_theta(), theta_reg(seasonal_period=12), exp_smoothing()]
wf_set = WorkflowSet.from_cross(["y ~ ."], models)

outputs, coefficients, stats = fit.extract_outputs()
```

**Notes:**
- Requires statsforecast package: `pip install statsforecast`
- `auto_theta` automatically identifies seasonality and selects decomposition; `theta_reg` requires manual `seasonal_period`
- Generally prefer `auto_theta` for fully automatic pipelines; use `theta_reg` when you need explicit seasonal control
- Pass `date_col="date"` when using `.fit()` directly

---

### 8.13 adam_reg() — Joint ETS + ARIMA (library-only)

**Purpose:** ADAM (Augmented Dynamic Adaptive Model). Joint ETS + ARIMA + regression under one likelihood, with a selectable error distribution. **Not on the React dashboard** (`smooth` needs Python ≥ 3.11; the Space is 3.10).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
adam_reg(
    error: Optional[str] = None,
    trend: Optional[str] = None,
    season: Optional[str] = None,
    distribution: Optional[str] = None,
    orders: Optional[Any] = None,
    engine: str = "smooth",
) -> ModelSpec
```

**Parameters:**
- `error` / `trend` / `season`: `None`/`"auto"` selects by IC. Trend also accepts `"damped_additive"` / `"damped"`. Error cannot be `"none"`.
- `distribution`: `"normal"`, `"laplace"`, `"s"`, `"gnorm"`, `"lognormal"`, `"inverse_gaussian"`, `"gamma"`, or `"default"`.
- `orders`: `{"ar", "i", "ma"}` or `(p, d, q)`. `None` fits no ARIMA component.
- `engine`: `"smooth"` only. Install `pip install "py-tidymodels[adam]"` (needs Python ≥ 3.11). The extra pins `smooth>=1.0.8,<1.1` and `nlopt<2.8` — the `nlopt` cap is load-bearing: nlopt ≥ 2.8 declares `numpy>=2`, which collides with the core `numpy<2` pin.

**Mode:** Regression only (raw-path time series; date column required)

**Example:**
```python
from py_parsnip import adam_reg

spec = adam_reg(distribution="laplace", orders={"ar": 1, "i": 0, "ma": 1})
spec = adam_reg(
    error="additive", trend="damped_additive", season="additive"
).set_engine("smooth", seasonal_period=12)
```

---

### 8.14 neural_forecast_reg() — N-HiTS

**Purpose:** Nixtla N-HiTS window-to-window neural forecaster. Horizon is structural. Intervals from quantile loss (`levels` at fit time). Listed on the dashboard; the `[neural]` extra is not installed on the Space image.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
neural_forecast_reg(
    horizon: int = 12,
    input_size: Optional[int] = None,
    max_steps: int = 200,
    learn_rate: float = 1e-3,
    n_pool_kernel_size: Optional[Sequence[int]] = None,
    n_freq_downsample: Optional[Sequence[int]] = None,
    scaler_type: str = "standard",
    levels: Optional[Sequence[int]] = None,
    random_seed: int = 1,
    engine: str = "nhits",
) -> ModelSpec
```

**Parameters:**
- `horizon`: Network output length. Requesting more OOS steps raises.
- `input_size`: Lookback. `None` → `3 * horizon`. First `input_size` fitted rows are NaN.
- `levels`: Interval percents trained by MQLoss. Default `(80, 90, 95, 99)`.
- `engine`: `"nhits"` only. Install `pip install "py-tidymodels[neural]"`.

**Mode:** Regression only (raw-path). Formula predictors are historic exogenous features.

**Example:**
```python
from py_parsnip import neural_forecast_reg

spec = neural_forecast_reg(horizon=7, input_size=28, max_steps=50)
```

---

### 8.15 dynamic_reg() — Time-varying coefficients (DLM)

**Purpose:** Dynamic Linear Model / time-varying-parameter regression. The intercept and each predictor's coefficient follow an independent Gaussian random walk over time (West & Harrison DLM), instead of the fixed constants `linear_reg` estimates. Reach for it when the relationship itself drifts — a marketing elasticity that fades, a macro relationship that shifts regime.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
dynamic_reg(
    prior_coef_drift: Optional[str] = None,
    prior_sigma: Optional[str] = None,
    trend: bool = False,
    damped_trend: bool = False,
    seasonal: bool = False,
    seasonal_period: Optional[int] = None,
    prior_level_drift: Optional[str] = None,
    prior_trend_drift: Optional[str] = None,
    prior_seasonal_drift: Optional[str] = None,
    engine: str = "pymc",
) -> ModelSpec
```

**Parameters:**
- `prior_coef_drift` (str or None): Prior DSL string for the per-step random-walk innovation SD of *each* coefficient. Smaller → smoother coefficients; larger → they swing more freely. Default `"half_cauchy(0.1)"`.
- `prior_sigma` (str or None): Prior DSL string for the observation-noise SD. Default `"half_cauchy(2.5)"`.
- `trend` / `damped_trend` (bool): Add a local linear trend state; `damped_trend=True` additionally estimates a damping factor `phi_trend`.
- `seasonal` / `seasonal_period` (bool / int): Add a time-varying seasonal state — each of the `s` season effects random-walks across cycles, re-centred to sum to zero per cycle.
- `prior_level_drift` / `prior_trend_drift` / `prior_seasonal_drift` (str or None): Prior DSL strings for the extra states' drift SDs.
- `engine` (str): `"pymc"` only.

**Mode:** Regression. **Raw path** — requires a date column, like `arima_reg` / `prophet_reg`.

**Requirements:** `pip install -e ".[bayes]"` (PyMC).

**Coefficient semantics:** `fit.fit_data["coef_trace"]` holds each parameter's full per-timestep posterior-mean trajectory. `extract_outputs()`'s `coefficients` table reports the **last** (most recent) timestep's snapshot, not an average over the window.

**Forecasting:** beyond the training window the last estimated state is held constant; `conf_int` width grows per step-ahead from accumulated random-walk variance (`alpha` honoured via a Normal quantile).

**Use Cases:**
- Elasticities or betas that are known to move over the sample
- Regime-shifting macro relationships
- Any place a rolling-window `linear_reg` is being used as a hand-rolled substitute

**Example:**
```python
from py_parsnip import dynamic_reg

# Default drift priors
spec = dynamic_reg()

# Tighter drift — smoother, more slowly-changing coefficients
spec = dynamic_reg(prior_coef_drift="half_cauchy(0.05)", prior_sigma="half_cauchy(1.0)")

# Level + damped trend + monthly time-varying seasonality
spec = dynamic_reg(trend=True, damped_trend=True, seasonal=True, seasonal_period=12)
```

> **Note:** MCMC runtime knobs (`draws`, `chains`, `tune`, `target_accept`) are **not** `dynamic_reg()` factory arguments — route them through `.set_args()` / `.set_engine()`.

---

### 8.16 garch_reg() — Conditional variance

**Purpose:** A mean model plus a GARCH(p, q) conditional variance. Unlike the other time series models, the object of interest is the *variance*: `predict` returns the mean forecast in `.pred`, the h-step conditional variance in `.pred_variance` and volatility in `.pred_volatility`. On the React dashboard; fit needs the `[garch]` extra.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
garch_reg(
    p: int = 1,
    q: int = 1,
    o: int = 0,
    mean: str = "constant",
    ar_lags: int = 1,
    distribution: str = "normal",
    return_type: str = "none",
    vol: str = "garch",
    power: float = 2.0,
    ma_order: int = 0,
    engine: str = "arch"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `ma_order`: int, default 0 Moving-average order of the mean. The ``arch`` library has no MA (ARMA) mean model, so ``ma_order > 0`` is fitted in two
- `power`: float, default 2.0 Power of the GARCH / GJR / FIGARCH recursion (``power=1`` with ``o=1`` is TARCH). Must be > 0. EGARCH, APARCH (which estimates its own ``delta``) and HARCH do not take a fixed power
- `vol`: {"garch", "gjr", "egarch", "aparch", "figarch", "harch"}, default "garch" Conditional-variance model. ``"gjr"`` is GARCH with ``o >= 1`` (``o`` is raised to 1 if left at 0). ``"egarch"`` models log-va


**Parameters:**
- `p`, `q`: ARCH (lagged squared shock) and GARCH (lagged variance) orders. `o=1` adds an asymmetry term (GJR-GARCH).
- `mean`: `"constant"`, `"zero"` or `"ar"` (uses `ar_lags` lags).
- `distribution`: `"normal"` or `"t"` (Student-t also estimates the degrees of freedom).
- `return_type`: `"none"` (the outcome already is a return series), `"log_return"` (`100 * diff(log(y))`; raises `ValueError` on a non-positive price) or `"diff"` (price differences, safe for series that can go negative).
- `engine`: `"arch"` only. Install `pip install -e ".[garch]"`.

**Mode:** Regression only (raw-path time series; date column required)

**Example:**
```python title="Illustrative: NameError. NameError: name 'df' is not defined"
from py_parsnip import garch_reg

spec = garch_reg()                                  # GARCH(1,1), constant mean
spec = garch_reg(o=1, distribution="t")             # GJR-GARCH with t errors
fit = garch_reg(return_type="diff").fit(df, "price ~ date")
```

---

### 8.17 markov_switch_reg() — Regime switching

**Purpose:** Hamilton regime-switching model. `order=0` fits a Markov regression (regime-specific intercept and, optionally, slopes and variance); `order>0` fits a Markov autoregression with a regime-switching mean. `extract_outputs()` adds smoothed regime probabilities (`prob_regime_<k>`) and the most likely `regime` to `outputs`; transition probabilities are in `coefficients`. On the React dashboard.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
markov_switch_reg(
    k_regimes: int = 2,
    order: int = 0,
    switching_variance: bool = True,
    switching_exog: bool = True,
    search_reps: int = 10,
    engine: str = "statsmodels",
) -> ModelSpec
```

**Parameters:**
- `k_regimes`: Number of regimes (at least 2).
- `order`: Autoregressive order; `0` for a plain Markov regression.
- `switching_variance` / `switching_exog`: Whether the variance / the slopes differ by regime.
- `search_reps`: Random starting values tried during estimation.
- `engine`: `"statsmodels"` only (no extra install).

**Mode:** Regression only (raw-path time series; date column required)

**Forecasting:** Beyond the training window is available for `order=0` only; regime probabilities are propagated through the transition matrix and the forecast is the probability-weighted mixture, with mixture-quantile intervals.

**Example:**
```python title="Illustrative: NameError. NameError: name 'df' is not defined"
from py_parsnip import markov_switch_reg

fit = markov_switch_reg(k_regimes=2).fit(df, "y ~ date")
outputs, coefficients, stats = fit.extract_outputs()   # outputs has prob_regime_* and regime
```

---

### 8.18 unobs_comp_reg() — Structural time series

**Purpose:** Unobserved-components model: a stochastic level or trend, with optional seasonal, autoregressive and regression terms. Predictors named in the formula enter as regression effects. `outputs` gains smoothed `level` / `trend` / `seasonal` columns where the component exists; the component variances are in `coefficients`. On the React dashboard.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
unobs_comp_reg(
    level: str = "local level",
    seasonal_period: Optional[int] = None,
    stochastic_seasonal: bool = True,
    autoregressive: Optional[int] = None,
    engine: str = "statsmodels",
) -> ModelSpec
```

**Parameters:**
- `level`: Any statsmodels specification string, e.g. `"local level"`, `"local linear trend"`, `"smooth trend"`.
- `seasonal_period`: Season length (at least 2) or `None` for no seasonal term.
- `stochastic_seasonal`: Let the seasonal pattern evolve (`True`) or keep it fixed.
- `autoregressive`: Order of an added AR term, or `None`.
- `engine`: `"statsmodels"` only (no extra install).

**Mode:** Regression only (raw-path time series; date column required)

**Example:**
```python title="Illustrative: NameError. NameError: name 'df' is not defined"
from py_parsnip import unobs_comp_reg

spec = unobs_comp_reg()                                              # local level
spec = unobs_comp_reg(level="local linear trend", seasonal_period=12)
fit = spec.fit(df, "y ~ date")
```

---

## 9. HYBRID TIME SERIES

### 9.1 arima_boost()

**Purpose:** ARIMA + XGBoost hybrid for linear + non-linear patterns.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
arima_boost(
    # ARIMA parameters
    seasonal_period: Optional[int] = None,
    non_seasonal_ar: int = 0,
    non_seasonal_differences: int = 0,
    non_seasonal_ma: int = 0,
    seasonal_ar: int = 0,
    seasonal_differences: int = 0,
    seasonal_ma: int = 0,
    # XGBoost parameters
    trees: int = 100,
    tree_depth: int = 6,
    learn_rate: float = 0.1,
    min_n: int = 1,
    loss_reduction: float = 0.0,
    sample_size: float = 1.0,
    mtry: float = 1.0,
    engine: str = "hybrid_arima_xgboost"
) -> ModelSpec
```

**Strategy:**
1. Fit ARIMA to capture linear temporal patterns (trend, seasonality, autocorrelation)
2. Fit XGBoost on ARIMA residuals to capture non-linear patterns and interactions
3. Final prediction = ARIMA prediction + XGBoost prediction

**Parameters:** See arima_reg() and boost_tree() for parameter details

**Mode:** Regression only

**Available Engines:** hybrid_arima_xgboost (custom)

**Tunable Parameters:** All ARIMA and XGBoost parameters

**Use Cases:**
- Data has both linear and non-linear patterns
- ARIMA alone leaves structured residuals
- Capture complex interactions missed by ARIMA
- Best of both worlds (parametric + non-parametric)
- When pure ARIMA underfits

**Example:**
```python
from py_parsnip import arima_boost

# Simple ARIMA(1,1,1) + XGBoost
spec = arima_boost(
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    trees=100,
    tree_depth=3
)

# Seasonal ARIMA + XGBoost
spec = arima_boost(
    seasonal_period=12,
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    seasonal_ar=1,
    seasonal_differences=1,
    seasonal_ma=1,
    trees=200,
    learn_rate=0.05
)

# Light ARIMA + Heavy XGBoost
spec = arima_boost(
    non_seasonal_ar=1,
    trees=500,
    tree_depth=6,
    learn_rate=0.1
)
```

---

### 9.2 prophet_boost()

**Purpose:** Prophet + XGBoost hybrid for seasonality + non-linear patterns.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
prophet_boost(
    # Prophet parameters
    growth: Literal["linear", "logistic"] = "linear",
    changepoint_prior_scale: float = 0.05,
    seasonality_prior_scale: float = 10.0,
    seasonality_mode: Literal["additive", "multiplicative"] = "additive",
    n_changepoints: int = 25,
    changepoint_range: float = 0.8,
    seasonality_yearly: Union[Literal["auto"], bool] = "auto",
    seasonality_weekly: Union[Literal["auto"], bool] = "auto",
    seasonality_daily: Union[Literal["auto"], bool] = "auto",
    # XGBoost parameters
    trees: int = 100,
    tree_depth: int = 6,
    learn_rate: float = 0.1,
    min_n: int = 1,
    loss_reduction: float = 0.0,
    sample_size: float = 1.0,
    mtry: float = 1.0,
    engine: str = "hybrid_prophet_xgboost"
) -> ModelSpec
```

**Strategy:**
1. Fit Prophet to capture trend and seasonality
2. Fit XGBoost on Prophet residuals to capture non-linear patterns
3. Final prediction = Prophet prediction + XGBoost prediction

**Parameters:** See prophet_reg() and boost_tree() for parameter details

**Mode:** Regression only

**Available Engines:** hybrid_prophet_xgboost (custom)

**Tunable Parameters:** All Prophet and XGBoost parameters

**Use Cases:**
- Strong seasonality + non-linear patterns
- Prophet leaves structured residuals
- Capture complex interactions
- Non-linear seasonality (turn off Prophet seasonality, let XGBoost learn it)
- When pure Prophet underfits

**Example:**
```python
from py_parsnip import prophet_boost

# Basic Prophet + XGBoost
spec = prophet_boost(trees=100, tree_depth=3)

# More flexible trend + XGBoost
spec = prophet_boost(
    changepoint_prior_scale=0.1,
    seasonality_mode='multiplicative',
    trees=200,
    learn_rate=0.05
)

# Let XGBoost capture ALL seasonality
spec = prophet_boost(
    seasonality_yearly=False,
    seasonality_weekly=False,
    seasonality_daily=False,
    trees=200,
    tree_depth=6
)

# Prophet trend only, XGBoost for yearly seasonality
spec = prophet_boost(
    seasonality_yearly=False,  # Turn off Prophet yearly
    seasonality_weekly=True,   # Keep weekly
    seasonality_daily=True,    # Keep daily
    trees=150,
    tree_depth=4
)
```

---

### 9.3 lm_boost()

**Purpose:** Linear Regression + Gradient Boosting hybrid for linear + non-linear patterns.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
lm_boost(
    # Linear regression parameters
    penalty: Optional[float] = None,
    mixture: Optional[float] = None,
    intercept: bool = True,
    # Gradient boosting parameters
    trees: int = 100,
    tree_depth: int = 6,
    learn_rate: float = 0.1,
    min_n: int = 1,
    loss_reduction: float = 0.0,
    sample_size: float = 1.0,
    mtry: float = 1.0,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_lm_xgboost"
) -> ModelSpec
```

**Strategy:**
1. Fit linear regression (OLS, Ridge, Lasso, or ElasticNet) to capture linear relationships
2. Fit gradient boosting on linear regression residuals to capture non-linear patterns
3. Final prediction = linear prediction + boosting prediction

**Parameters:**
- `penalty`: Regularization strength (None = OLS, >0 = regularized)
- `mixture`: L1/L2 mix (0 = Ridge, 1 = Lasso, between = ElasticNet)
- `intercept`: Whether to fit an intercept term (default True)
- See boost_tree() for XGBoost parameter details

**Mode:** Regression only

**Available Engines:** hybrid_lm_xgboost, hybrid_lm_lightgbm, hybrid_lm_catboost

**Use Cases:**
- Data has both linear and non-linear patterns
- You want interpretable linear coefficients plus non-linear correction
- Linear regression alone leaves structured residuals

**Example:**
```python
from py_parsnip import lm_boost

# OLS + XGBoost (default)
spec = lm_boost(trees=100, tree_depth=3)

# Ridge + XGBoost
spec = lm_boost(penalty=1.0, mixture=0.0, trees=200)

# Lasso + LightGBM
spec = lm_boost(
    penalty=0.1, mixture=1.0,
    trees=150, learn_rate=0.05,
    engine="hybrid_lm_lightgbm"
)
```

---

### 9.4 stl_boost()

**Purpose:** STL decomposition + XGBoost hybrid for seasonal time series with non-linear residuals.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
stl_boost(
    # STL parameters
    season_period: int = 12,
    trend_deg: int = 1,
    seasonal_deg: int = 1,
    robust: bool = False,
    # XGBoost parameters
    trees: int = 100,
    tree_depth: int = 6,
    learn_rate: float = 0.1,
    min_n: int = 1,
    loss_reduction: float = 0.0,
    sample_size: float = 1.0,
    mtry: float = 1.0,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_stl_xgboost"
) -> ModelSpec
```

**Strategy:**
1. Decompose time series with STL into trend, seasonal, and remainder
2. Fit XGBoost on the remainder using exogenous variables
3. Final prediction = extrapolated trend + cycled seasonal + XGBoost remainder

**Parameters:**
- `season_period`: Seasonal frequency (e.g., 12 for monthly, 7 for weekly). Must be >= 2
- `trend_deg`: Trend polynomial degree (0 or 1)
- `seasonal_deg`: Seasonal polynomial degree (0 or 1)
- `robust`: Use robust LOESS fitting (default False)
- See boost_tree() for XGBoost parameter details

**Mode:** Regression only

**Available Engines:** hybrid_stl_xgboost

**Use Cases:**
- Data exhibits clear seasonal and trend patterns
- STL residuals contain non-linear structure driven by external predictors
- You need decomposition-based interpretability

**Example:**
```python
from py_parsnip import stl_boost

# Monthly data with default settings
spec = stl_boost(season_period=12)

# Weekly seasonality with custom XGBoost
spec = stl_boost(
    season_period=7,
    robust=True,
    trees=200,
    tree_depth=4,
    learn_rate=0.05
)
```

---

### 9.5 ets_boost()

**Purpose:** ETS (Exponential Smoothing) + XGBoost hybrid for level/trend/seasonal patterns with non-linear residuals.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
ets_boost(
    error: str = "add",
    trend: Optional[str] = None,
    seasonal: Optional[str] = None,
    seasonal_period: Optional[int] = None,
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[float] = None,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_ets_xgboost"
) -> ModelSpec
```

**Strategy:**
1. Fit ETS to capture level, trend, and seasonal patterns via exponential weighting
2. Fit XGBoost on ETS residuals using exogenous variables
3. Final prediction = ETS prediction + XGBoost prediction

**Parameters:**
- `error` (str, default `"add"`): Error type, `"add"` or `"mul"`
- `trend`: `"additive"`/`"add"`, `"multiplicative"`/`"mul"`, or None. None is resolved at fit time (no trend on very short series, additive once enough observations support one)
- `seasonal`: `"additive"`/`"add"`, `"multiplicative"`/`"mul"`, or None. None is resolved at fit time (no seasonal component on short series)
- `seasonal_period` (int, optional): Periods per seasonal cycle
- The earlier names `season`, `season_period`, `damping` and `smooth_level`/`smooth_trend`/`smooth_seasonal` are not arguments of `ets_boost()` (checked with `inspect.signature`)
- See boost_tree() for XGBoost parameter details

**Mode:** Regression only

**Available Engines:** hybrid_ets_xgboost

**Use Cases:**
- Data has exponential smoothing patterns plus non-linear residual structure
- ETS alone leaves structured, non-random residuals
- Exogenous regressors are available to improve XGBoost generalization

**Example:**
```python
from py_parsnip import ets_boost

# Simple ETS + XGBoost
spec = ets_boost(trees=100, tree_depth=3)

# Holt-Winters additive + XGBoost
spec = ets_boost(
    trend="additive",
    seasonal="additive",
    seasonal_period=12,
    trees=200,
    learn_rate=0.05
)

# Damped multiplicative trend + XGBoost
spec = ets_boost(
    trend="multiplicative",
    
    seasonal="multiplicative",
    seasonal_period=12,
    trees=500,
    stop_iter=50
)
```

---

### 9.6 gam_boost()

**Purpose:** GAM + XGBoost hybrid for smooth non-linear patterns with complex residual structure.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
gam_boost(
    select_features: Optional[bool] = None,
    n_splines: Optional[int] = None,
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[float] = None,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_gam_xgboost"
) -> ModelSpec
```

**Strategy:**
1. Fit LinearGAM with spline terms to capture smooth non-linear relationships
2. Fit XGBoost on GAM residuals to capture complex residual structure
3. Final prediction = GAM prediction + XGBoost prediction

**Parameters:**
- `select_features` (bool or None): Use feature selection (gridsearch of lambda) in the GAM stage. `None` is resolved at fit time (on for short or low-frequency series)
- `n_splines` (int or None): Number of splines per feature in the GAM stage. `None` is resolved at fit time (scaled to the series length, kept at 4 or more). Lower = smoother, higher = more flexible
- `select_splines` and `adjust_deg_free` are not arguments of `gam_boost()` (checked with `inspect.signature`)
- See boost_tree() for XGBoost parameter details

**Mode:** Regression only

**Available Engines:** hybrid_gam_xgboost

**Use Cases:**
- Predictors have smooth non-linear relationships with the target
- You want partially interpretable GAM smooth effects plus non-linear correction
- GAM alone leaves structured residuals

**Example:**
```python
from py_parsnip import gam_boost

# Default GAM + XGBoost
spec = gam_boost(trees=100, tree_depth=3)

# More flexible GAM stage
spec = gam_boost(n_splines=15, trees=200, learn_rate=0.05)

# GAM with spline selection + XGBoost with early stopping
spec = gam_boost(
    select_features=True,
    n_splines=10,
    trees=500,
    stop_iter=50
)
```

---

### 9.7 lm_gam()

**Purpose:** Linear Model + GAM Residual Correction hybrid. Fits OLS/Ridge/Lasso on the predictors, then fits a `LinearGAM` (via pygam) on the residuals. Keeps linear coefficients fully interpretable while capturing smooth non-linear deviations.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
lm_gam(
    penalty: Optional[float] = None,
    mixture: Optional[float] = None,
    intercept: bool = True,
    n_splines: int = 10,
    select_splines: bool = False,
    engine: str = "hybrid_lm_gam"
) -> ModelSpec
```

**Parameters:**
- `penalty` (float or None): Regularization strength for the linear stage. None = OLS; > 0 = Ridge/Lasso/ElasticNet depending on `mixture`.
- `mixture` (float or None): ElasticNet mixing ratio. 0.0 = Ridge, 1.0 = Lasso, (0,1) = ElasticNet. Only used when `penalty` is set.
- `intercept` (bool): Whether to fit an intercept in the linear stage (default: True).
- `n_splines` (int): Number of splines per term in the GAM residual stage (default: 10).
- `select_splines` (bool): Enable automatic spline selection in the GAM stage (default: False). Similar to LASSO shrinkage of smooth terms.
- `engine` (str): Computational engine (default: "hybrid_lm_gam")

**Mode:** Regression only

**Available Engines:** hybrid_lm_gam (scikit-learn + pygam)

**Requirements:** `pip install pygam`

**Tunable Parameters:** penalty, mixture, n_splines, select_splines

**Use Cases:**
- Domain requires interpretable linear coefficients but data has smooth non-linear patterns
- Diminishing returns, seasonal curves, or threshold effects on top of linear structure
- Transparent baseline + correction architecture for stakeholder communication
- Economics, clinical studies, and other fields where coefficient interpretation is required

**Recommended Tuning Grid:**
```python
from py_tune import tune, grid_regular
from py_parsnip import lm_gam

spec = lm_gam(
    penalty=tune(),
    n_splines=tune()
)

grid = grid_regular({
    'penalty': {'values': [None, 0.01, 0.1, 1.0]},
    'n_splines': {'values': [5, 10, 15, 20]}
})
```

**Example:**
```python
from py_parsnip import lm_gam

# OLS + GAM with 10 splines (default)
spec = lm_gam()

# Ridge linear stage + GAM with more splines
spec = lm_gam(penalty=0.1, mixture=0.0, n_splines=15)

# Lasso linear stage + GAM with spline selection
spec = lm_gam(penalty=0.5, mixture=1.0, select_splines=True)

# ElasticNet + GAM
spec = lm_gam(penalty=0.1, mixture=0.5, n_splines=20)
```

**Comparison with Related Models:**
| Feature | lm_gam | gam_boost | gen_additive_mod |
|---------|--------|-----------|-----------------|
| Primary | Linear | GAM | GAM |
| Correction | GAM | XGBoost | — |
| Interpretable coefs | Yes | No | Partially |
| Requires pygam | Yes | Yes | Yes |
| Handles non-linearity | Smooth | Flexible | Smooth |

**See Also:** `quickstart/LM_GAM_GUIDE.md` for full guide including confidence intervals and output interpretation.

---

## 10. RECURSIVE & WINDOW MODELS

### 10.1 recursive_reg()

**Purpose:** Recursive forecasting using lagged features and ML models.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
recursive_reg(
    base_model: ModelSpec,
    lags: Union[int, List[int], NoneType] = None,
    differentiation: Optional[int] = None,
    steps: Optional[int] = None,
    series_col: Optional[str] = None,
    engine: str = "skforecast"
) -> ModelSpec
```
**Parameters on the installed signature that this section did not list** (checked with `inspect.signature`; wording from the docstring):
- `series_col`: Panel id column for ``engine="skforecast_multiseries"``. With that engine, predictors named in the formula are used as exogenous variables and ``new_data`` must carry their future values, with ``serie
- `steps`: Horizon the direct engine (``skforecast_direct``) trains. Ignored by the recursive engine.


**Parameters:**
- `base_model` (ModelSpec): Base regression model (must be sklearn-compatible)
  - Examples: rand_forest(), linear_reg(), boost_tree()
  - Must have `.set_mode('regression')` for models requiring mode
- `lags` (int or list): Lagged features to use
  - int: uses lags 1 through n (e.g., 7 = [1,2,3,4,5,6,7])
  - list: specific lags (e.g., [1, 7, 14, 28] for weekly patterns)
- `differentiation` (int or None): Differencing order (None, 1, or 2)
  - For non-stationary data (makes it stationary)
  - 1 = first difference
  - 2 = second difference
- `engine` (str): Computational engine (default: "skforecast")

**Mode:** Regression only

**Available Engines:** skforecast (skforecast library)

**Use Cases:**
- Multi-step time series forecasting
- Apply ML models to time series
- Automatic lagged feature engineering
- Recursive prediction strategy (one-step ahead, then use prediction as input)
- When classic time series models insufficient

**Example:**
```python
from py_parsnip import recursive_reg, rand_forest, linear_reg, boost_tree

# Random Forest with 7 lags
spec = recursive_reg(
    base_model=rand_forest(trees=100).set_mode('regression'),
    lags=7
)

# Linear regression with specific lags (weekly patterns)
spec = recursive_reg(
    base_model=linear_reg(),
    lags=[1, 7, 14, 28]
)

# XGBoost with differencing
spec = recursive_reg(
    base_model=boost_tree(trees=50),
    lags=14,
    differentiation=1  # Make stationary
)

# LightGBM with many lags
spec = recursive_reg(
    base_model=boost_tree(trees=100, engine="lightgbm"),
    lags=list(range(1, 31))  # 30 lags
)
```

---

### 10.2 window_reg()

**Purpose:** Sliding window forecasting (moving average).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
window_reg(
    window_size: int = 7,
    method: Literal["mean", "median", "weighted_mean"] = "mean",
    weights: Optional[List[float]] = None,
    min_periods: Optional[int] = None,
    engine: str = "parsnip"
) -> ModelSpec
```

**Parameters:**
- `window_size` (int): Rolling window size (default: 7)
  - Number of recent observations to use
- `method` (str): Aggregation method
  - `"mean"`: Simple moving average (default)
  - `"median"`: Median of window (robust to outliers)
  - `"weighted_mean"`: Weighted average (requires weights)
- `weights` (list or None): Optional weights for weighted_mean
  - Must have length = window_size
  - Should sum to 1.0 (normalized if not)
  - Example: [0.5, 0.3, 0.2] (recent gets more weight)
- `min_periods` (int or None): Minimum observations in window (default: None)
  - If None, uses window_size (no partial windows)
  - If < window_size, allows partial windows at start
- `engine` (str): Computational engine (default: "parsnip")

**Mode:** Regression only

**Available Engines:** parsnip (built-in)

**Use Cases:**
- Simple and interpretable baseline
- Fast computation (no model fitting)
- Smooth time series
- Recent past is best predictor
- Different from naive_reg (more than last value)
- Different from recursive_reg (no ML model, just averaging)

**Example:**
```python
from py_parsnip import window_reg

# Simple 7-day moving average
spec = window_reg(window_size=7, method="mean")

# Median of last 14 observations (robust)
spec = window_reg(window_size=14, method="median")

# Weighted moving average (more weight to recent)
spec = window_reg(
    window_size=3,
    method="weighted_mean",
    weights=[0.5, 0.3, 0.2]  # [most recent, ..., oldest]
)

# Allow partial windows at start
spec = window_reg(
    window_size=7,
    method="mean",
    min_periods=3
)

# Monthly moving average
spec = window_reg(window_size=30, method="mean")
```

---

## 11. GENERIC HYBRID

### 11.1 hybrid_model()

**Purpose:** Combine any two models with flexible strategies.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
hybrid_model(
    model1: Optional[ModelSpec] = None,
    model2: Optional[ModelSpec] = None,
    strategy: Literal["residual", "sequential", "weighted", "custom_data"] = "residual",
    weight1: float = 0.5,
    weight2: float = 0.5,
    split_point: Optional[Union[int, float, str]] = None,
    blend_predictions: str = "weighted",
    engine: str = "generic_hybrid"
) -> ModelSpec
```

**Strategies:**

1. **"residual"** (default):
   - Train model1 on y
   - Train model2 on residuals from model1
   - Prediction = model1_pred + model2_pred
   - **Use case:** Capture what model1 misses

2. **"sequential"**:
   - Train model1 on early period (before split_point)
   - Train model2 on later period (after split_point)
   - Use model1 predictions before split, model2 after
   - **Requires:** split_point
   - **Use case:** Regime changes, structural breaks

3. **"weighted"**:
   - Train both models on same data
   - Prediction = weight1 * model1_pred + weight2 * model2_pred
   - **Use case:** Simple ensemble, reduce variance

4. **"custom_data"**:
   - Train model1 on data['model1']
   - Train model2 on data['model2']
   - Datasets can have different/overlapping date ranges
   - **Requires:** Pass dict to fit()
   - **Use case:** Different training periods, adaptive learning

**Parameters:**
- `model1` (ModelSpec or None): First model specification
- `model2` (ModelSpec or None): Second model specification
- `strategy` (str): How to combine models
- `weight1` (float): Weight for model1 (weighted/custom_data, default: 0.5)
- `weight2` (float): Weight for model2 (weighted/custom_data, default: 0.5)
- `split_point` (int/float/str or None): Split location (sequential strategy)
  - int: row index (e.g., 100)
  - float: proportion (e.g., 0.7 for 70% split)
  - str: date string (e.g., "2020-06-01")
- `blend_predictions` (str): Blending method (custom_data strategy)
  - `"weighted"`: weight1 * pred1 + weight2 * pred2 (default)
  - `"avg"`: simple average
  - `"sum"`: sum of predictions
  - `"model1"`: use only model1
  - `"model2"`: use only model2
- `engine` (str): Computational engine (default: "generic_hybrid")

**Mode:** Regression only

**Available Engines:** generic_hybrid (custom)

**Use Cases:**
- Combine linear + non-linear models
- Combine different time series models
- Handle regime changes (sequential)
- Different training periods (custom_data)
- Custom ensembles
- Capture complementary patterns

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import hybrid_model, linear_reg, rand_forest, svm_rbf, decision_tree

# Residual: Linear + Random Forest on residuals
spec = hybrid_model(
    model1=linear_reg(),
    model2=rand_forest().set_mode('regression'),
    strategy="residual"
)
fit = spec.fit(data, 'y ~ x1 + x2')

# Sequential: Different models for different periods
spec = hybrid_model(
    model1=linear_reg(),
    model2=rand_forest().set_mode('regression'),
    strategy="sequential",
    split_point="2020-06-01"  # Structural break date
)

# Weighted: Simple ensemble
spec = hybrid_model(
    model1=linear_reg(),
    model2=svm_rbf(),
    strategy="weighted",
    weight1=0.6,
    weight2=0.4
)

# Custom data: Different training periods
spec = hybrid_model(
    model1=linear_reg(),
    model2=rand_forest().set_mode('regression'),
    strategy="custom_data",
    blend_predictions="weighted",
    weight1=0.4,  # Less weight on older model
    weight2=0.6   # More weight on recent model
)

# Fit with separate datasets (custom_data only)
early_data = df[df['date'] < '2020-07-01']
later_data = df[df['date'] >= '2020-04-01']  # 3 months overlap
fit = spec.fit({'model1': early_data, 'model2': later_data}, 'y ~ x')

# Sequential with proportion split
spec = hybrid_model(
    model1=decision_tree().set_mode('regression'),
    model2=boost_tree(),
    strategy="sequential",
    split_point=0.7  # 70% for model1, 30% for model2
)
```

---

## 12. MANUAL MODELS

### 12.1 manual_reg()

**Purpose:** User-specified coefficients (no fitting required).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
manual_reg(
    coefficients: Optional[Dict[str, float]] = None,
    intercept: Optional[float] = None,
    engine: str = "parsnip"
) -> ModelSpec
```

**Parameters:**
- `coefficients` (dict or None): Dictionary mapping variable names to coefficients
  - Example: `{"x1": 2.5, "x2": -1.3, "x3": 0.8}`
  - Default: `{}` (empty)
  - Variables not in dict get coefficient of 0.0
- `intercept` (float or None): Intercept/constant term (default: 0.0)
- `engine` (str): Computational engine (default: "parsnip")

**Mode:** Regression only

**Available Engines:** parsnip (built-in)

**Tunable Parameters:** None (coefficients are user-specified)

**Use Cases:**
- Compare with external forecasts (Excel, R, SAS, legacy systems)
- Test specific coefficient combinations
- Incorporate domain expert knowledge
- Benchmark against known baseline coefficients
- Reproduce legacy model forecasts
- "What-if" scenarios with different coefficients

**Example:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import manual_reg

# Domain expert coefficients
spec = manual_reg(
    coefficients={"temperature": 1.5, "humidity": -0.3},
    intercept=10.0
)
fit = spec.fit(data, 'sales ~ temperature + humidity')
predictions = fit.predict(test_data)

# Compare with external model (e.g., from Excel)
external_model = manual_reg(
    coefficients={"marketing_spend": 2.1, "seasonality": 0.8},
    intercept=5.0
)
fit = external_model.fit(train, 'revenue ~ marketing_spend + seasonality')

# Extract outputs for comparison
outputs, coefficients_df, stats = fit.extract_outputs()

# Simple baseline (1:1 relationship)
baseline = manual_reg(
    coefficients={"x": 1.0},
    intercept=0.0
)
fit = baseline.fit(data, 'y ~ x')  # y = x

# Partial specification (missing vars get 0.0)
spec = manual_reg(
    coefficients={"x1": 1.0},  # x2, x3 will be 0.0
    intercept=5.0
)
fit = spec.fit(data, 'y ~ x1 + x2 + x3')  # y = 5 + 1*x1
```

**Note:** The formula parser (formulaic) adds "Intercept" column automatically - engine handles this correctly.

---

## 13. CAUSAL INFERENCE

### 13.1 causal_forest()

**Purpose:** Heterogeneous treatment effect estimation via Double Machine Learning (DML) with causal forests.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
causal_forest(
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 5,
    engine: str = "econml"
) -> ModelSpec
```

**Parameters:**
- `n_estimators` (int): Number of trees in the causal forest (default: 200)
- `max_depth` (int or None): Maximum tree depth (default: None = unlimited)
- `min_samples_leaf` (int): Minimum samples per leaf (default: 5)
- `engine` (str): Computational engine (default: "econml")

**Mode:** Regression only

**Available Engines:** econml (CausalForestDML)

**Requirements:** econml must be installed (`pip install econml`)

**Use Cases:**
- Estimating heterogeneous treatment effects
- Causal inference with observational data
- Policy evaluation and optimization

**Example:**
```python
from py_parsnip import causal_forest

spec = causal_forest(n_estimators=200, min_samples_leaf=5)
```

---

### 13.2 survival_reg() — Censored regression

**Purpose:** Parametric AFT or Cox PH for `(time, event)` outcomes. Port of R `censored::survival_reg()`. Raw path (mold cannot carry a two-column outcome).

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
survival_reg(
    dist: Optional[str] = None,
    penalty: Optional[float] = None,
    engine: str = "lifelines",
) -> ModelSpec
```

**Parameters:**
- `dist`: `None`/`"weibull"` (default AFT), `"lognormal"`, `"loglogistic"`, `"cox"`/`"coxph"`. `"exponential"` raises — lifelines has no exponential AFT regression fitter.
- `penalty`: lifelines `penalizer`.
- `engine`: `"lifelines"`. Install `pip install "py-tidymodels[survival]"`.

**Formulas:** `"Surv(week, arrest) ~ x"`, `"week + arrest ~ x"`, or `"week ~ x"` plus `event_col` via `set_args()`.

**Mode:** Regression (time-to-event). Cox coefficients are log-hazard-ratios, not AFT time-scale effects.

**Example:**
```python
from py_parsnip import survival_reg

spec = survival_reg()
spec = survival_reg(dist="lognormal", penalty=0.1)
spec = survival_reg(dist="cox")
```

---

### 13.3 tlearner_reg() / slearner_reg() / xlearner_reg()

**Purpose:** Heterogeneous treatment-effect meta-learners that run through the *same* spec/fit/predict API as any other model. T-Learner fits one outcome model per treatment arm and differences them; S-Learner fits a single model with treatment as a feature; X-Learner fits the T-Learner stage, imputes each unit's counterfactual, then regresses the imputed effects and blends the two arms by propensity.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
tlearner_reg(base_model: Optional[Any] = None, engine: str = "py_causal") -> ModelSpec
slearner_reg(base_model: Optional[Any] = None, engine: str = "py_causal") -> ModelSpec
xlearner_reg(base_model: Optional[Any] = None, engine: str = "py_causal") -> ModelSpec
```

**Parameters:**
- `base_model` (estimator or None): Base learner. `None` (default) lets the engine instantiate a `GradientBoostingRegressor`. Leave it `None` to keep the spec serialisable — the learner is built at fit time.
- `engine` (str): `"py_causal"`.

**Mode:** Regression (`ModelSpec.mode == "regression"`; causal semantics live in the engine, not the mode).

**Requirements:** None beyond the core install — unlike `causal_forest()`, the meta-learners need no econml.

**Data contract:** the training frame must carry a **binary `treatment` column (0/1)**. It is dropped from the covariate set before fitting (along with any patsy `Intercept`), so the treatment never leaks into X. A missing `treatment` column raises `ValueError`.

**Output contract:** `.predict()` returns `.pred` = the **CATE**, not a fitted outcome. In `extract_outputs()`, `residuals` are NaN by design (a CATE has no observed counterpart), and `stats` carries `ate`, `cate_std`, `cate_min`, `cate_max`, `n_obs`, `model_type`, `model_class`. The `coefficients` frame is empty.

**Example:**
```python
import numpy as np
import pandas as pd
from py_parsnip import tlearner_reg, slearner_reg, xlearner_reg

rng = np.random.default_rng(0)
n = 400
x1, x2 = rng.normal(size=n), rng.normal(size=n)
treatment = rng.binomial(1, 0.5, size=n)
tau = 2.0 + 1.5 * x1                       # heterogeneous true effect
y = 1.0 + 0.5 * x2 + tau * treatment + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "treatment": treatment})

fit = tlearner_reg().fit(df, "y ~ x1 + x2")   # treatment stays out of the formula
outputs, coefficients, stats = fit.extract_outputs()
print(stats.loc[stats["metric"] == "ate", "value"].item())   # 1.9215 (true ATE = 2.0)
print(fit.predict(df.head(3))[".pred"].round(4).tolist())    # [2.3297, 2.2113, 2.6166]
```

Swapping in `slearner_reg()` / `xlearner_reg()` on the same frame gives ATEs of `1.9055` and `1.9169`.

---

### 13.4 rlearner_reg()

**Purpose:** Nie & Wager's R-Learner. Cross-fits outcome and propensity nuisance models, then fits the treatment effect on the residualised (Robinson-transform) objective.

**Function Signature:**
```python title="Illustrative: syntax. invalid syntax"
rlearner_reg(
    base_model: Optional[Any] = None,
    n_folds: int = 2,
    propensity_clip: float = 0.01,
    engine: str = "py_causal",
) -> ModelSpec
```

**Parameters:**
- `base_model` (estimator or None): as for the other meta-learners; `None` → engine-built `GradientBoostingRegressor`.
- `n_folds` (int): Cross-fitting folds for the nuisance stage (default 2).
- `propensity_clip` (float): Propensity scores are clipped to `[clip, 1 - clip]` (default 0.01) so near-deterministic treatment assignment cannot blow up the residual weights.
- `engine` (str): `"py_causal"`.

**Mode / data / output contract:** identical to §13.3 — binary `treatment` column required, `.pred` is the CATE, `residuals` NaN, `stats` carries `ate` and the CATE spread.

**Example:**
```python title="Illustrative: NameError. NameError: name 'df' is not defined"
from py_parsnip import rlearner_reg

# Same df as §13.3
fit = rlearner_reg(n_folds=5, propensity_clip=0.05).fit(df, "y ~ x1 + x2")
_, _, stats = fit.extract_outputs()
```

On the §13.3 simulation a default `rlearner_reg()` recovers `ate = 1.9558` with a wider CATE spread (`cate_std = 2.02`) than the T/S/X learners — the residualisation buys robustness to nuisance misspecification at the cost of variance on small samples.

Chapter 67 works all four meta-learners end to end, with balance / overlap / refutation diagnostics.

---

## SUMMARY TABLES

### Models by Mode

**Regression Only (41 models):**
- Baseline: null_model, naive_reg
- Linear: linear_reg, poisson_reg, gen_additive_mod, pls, panel_reg
- SVM: svm_rbf, svm_linear, svm_poly
- Adaptive: mars
- Boosting: boost_tree
- Time Series: arima_reg, prophet_reg, neural_prophet_reg, exp_smoothing, seasonal_reg, varmax_reg, tbats_reg, theta_reg, croston_reg, stl_reg, adam_reg, neural_forecast_reg, dynamic_reg
- Hybrid TS: arima_boost, prophet_boost, lm_boost, lm_gam, stl_boost, ets_boost, gam_boost
- Recursive: recursive_reg, window_reg
- Hybrid: hybrid_model
- Manual: manual_reg
- Causal: causal_forest, tlearner_reg, slearner_reg, xlearner_reg, rlearner_reg
- Survival: survival_reg

**Regression or Classification (8 models):**
- Trees: decision_tree, rand_forest, bag_tree, extra_trees
- Instance: nearest_neighbor, mlp
- Rules: rule_fit

**Classification Only (3 models):**
- naive_bayes, discrim_linear, discrim_quad

**Setting Mode:**
```python title="Illustrative: NameError. NameError: name 'decision_tree' is not defined"
# For models requiring mode
spec = decision_tree().set_mode('regression')
spec = rand_forest().set_mode('classification')
spec = mlp().set_mode('regression')
```

---

### Models by Use Case

**Essential Baselines (4):**
- null_model, naive_reg, window_reg, manual_reg

**Linear Relationships (5):**
- linear_reg, poisson_reg, pls, svm_linear, panel_reg

**Non-Linear Interpretable (4):**
- gen_additive_mod, mars, decision_tree, rule_fit

**Non-Linear Black Box (7):**
- rand_forest, bag_tree, boost_tree, svm_rbf, svm_poly, mlp, nearest_neighbor

**Time Series Univariate (12):**
- arima_reg, prophet_reg, neural_prophet_reg, exp_smoothing, seasonal_reg, naive_reg, window_reg, tbats_reg, theta_reg, croston_reg, adam_reg, neural_forecast_reg

**Time-Varying Coefficients (1):**
- dynamic_reg (DLM — coefficients random-walk over the training window)

**Time Series Multivariate (1):**
- varmax_reg

**Panel/Grouped Data (1):**
- panel_reg

**Deep Learning Time Series (2):**
- neural_prophet_reg, neural_forecast_reg

**Discriminant / Survival (3):**
- discrim_linear, discrim_quad, survival_reg

**Hybrid/Ensemble (8):**
- arima_boost, prophet_boost, lm_boost, lm_gam, stl_boost, ets_boost, gam_boost, hybrid_model

**Recursive/Lagged (1):**
- recursive_reg

**Causal Inference (5):**
- causal_forest (econml), tlearner_reg, slearner_reg, xlearner_reg, rlearner_reg (all four meta-learners are core — no econml needed; each requires a binary `treatment` column)

---

### Models by Tunability

**High Tunability (6+ parameters):**
- neural_prophet_reg (20+ params - trend, seasonality, AR-Net, training)
- boost_tree (8 params)
- prophet_reg (9 params)
- prophet_boost (16 params)
- arima_boost (14 params)
- ets_boost (15 params)
- stl_boost (12 params)
- lm_boost (11 params)
- gam_boost (10 params)
- lm_gam (5 params)
- mlp (5 params)
- hybrid_model (7 params)

**Medium Tunability (3-5 parameters):**
- linear_reg (3)
- rand_forest (3)
- decision_tree (3)
- bag_tree (4)
- svm_rbf (3)
- svm_poly (4)
- arima_reg (7 for SARIMA)
- nearest_neighbor (3)
- rule_fit (3)
- recursive_reg (3)

**Low Tunability (1-2 parameters):**
- gen_additive_mod (2)
- pls (2)
- mars (3)
- exp_smoothing (5 options)
- seasonal_reg (3 periods)
- varmax_reg (3)
- window_reg (4)
- panel_reg (1-2 - random_effects type)
- tbats_reg (4)
- theta_reg (3)
- croston_reg (1)
- discrim_linear (2)
- discrim_quad (1)
- survival_reg (2)
- adam_reg (5)
- neural_forecast_reg (horizon + training knobs)

**No Tunability:**
- null_model, naive_reg (parameter-free)
- manual_reg (user-specified)

---

## COMMON TUNING PATTERNS

### Conservative Grid (Fast, ~50-100 combinations)
```python title="Illustrative: NameError. NameError: name 'model' is not defined"
from py_tune import tune, grid_regular

spec = model(param1=tune(), param2=tune())

grid = grid_regular({
    "param1": {"range": (min, max)},
    "param2": {"range": (min, max)}
}, levels=3)  # 3^2 = 9 combinations per fold
```

### Standard Grid (Balanced, ~100-300 combinations)
```python title="Illustrative: NameError. NameError: name 'grid_regular' is not defined"
grid = grid_regular({
    "param1": {"range": (min, max)},
    "param2": {"range": (min, max)},
    "param3": {"range": (min, max)}
}, levels=5)  # 5^3 = 125 combinations per fold
```

### Intensive Grid (Thorough, 500-1000+ combinations)
```python title="Illustrative: NameError. NameError: name 'grid_regular' is not defined"
grid = grid_regular({
    "param1": {"range": (min, max)},
    "param2": {"range": (min, max)},
    "param3": {"range": (min, max)},
    "param4": {"range": (min, max)}
}, levels=8)  # 8^4 = 4096 combinations per fold
```

### Log Transformation (for parameters spanning orders of magnitude)
```python title="Illustrative: NameError. NameError: name 'grid_regular' is not defined"
grid = grid_regular({
    "penalty": {"range": (0.001, 1.0), "trans": "log"},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"}
}, levels=5)
```

### Random Grid (for high-dimensional spaces)
```python
from py_tune import grid_random

grid = grid_random({
    "trees": {"range": (100, 1000)},
    "tree_depth": {"range": (3, 10)},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "mtry": {"range": (1, 10)}
}, size=100)  # 100 random combinations
```

### Typical Tuning Workflow
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
from py_parsnip import boost_tree
from py_tune import tune, tune_grid, grid_regular
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae

# Define model with tune() placeholders
spec = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune()
)

# Create parameter grid
grid = grid_regular({
    "trees": {"range": (100, 1000)},
    "tree_depth": {"range": (3, 10)},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"}
}, levels=5)

# Create workflow
from py_workflows import workflow
wf = workflow().add_formula('y ~ .').add_model(spec)

# Cross-validation
folds = vfold_cv(train, v=5)

# Tune
results = tune_grid(
    wf,
    resamples=folds,
    grid=grid,
    metrics=metric_set(rmse, mae)
)

# Select best
best_params = results.select_best("rmse", maximize=False)

# Finalize and fit
from py_tune import finalize_workflow
final_wf = finalize_workflow(wf, best_params)
final_fit = final_wf.fit(train)
```

---

## Information Criteria Metrics (AIC, BIC, HQIC)

These three functions in `py_yardstick` compute information-criterion-based model selection scores. Lower values indicate a better-fitting model after penalising for complexity.

**Function Signatures:**
```python title="Illustrative: syntax. invalid syntax"
aic(truth: pd.Series, estimate: pd.Series, n_params: int) -> pd.DataFrame
bic(truth: pd.Series, estimate: pd.Series, n_params: int) -> pd.DataFrame
hqic(truth: pd.Series, estimate: pd.Series, n_params: int) -> pd.DataFrame
```

**Parameters (common to all three):**
- `truth` (pd.Series): Observed outcome values
- `estimate` (pd.Series): Model predictions
- `n_params` (int): Number of estimated model parameters (features + intercept)
- Returns a `pd.DataFrame` with columns `metric` and `value`

**Penalty Formulae (Gaussian log-likelihood approximation):**
- **AIC** = n × log(RSS/n) + 2k
- **BIC** = n × log(RSS/n) + k × log(n)
- **HQIC** = n × log(RSS/n) + 2k × log(log(n))

Where n = number of observations, k = `n_params`, RSS = residual sum of squares.

**Notes:**
- `n_params` should count all estimated parameters: coefficients + intercept (e.g., 3 features + intercept = `n_params=4`)
- Returns `NaN` for perfect fit (RSS = 0) or degenerate inputs
- Lower is better for all three — compare models on the same data only
- HQIC penalty lies between AIC and BIC; useful when BIC is too aggressive

**Example:**
```python title="Illustrative: NameError. 0 aic -5.952183"
import pandas as pd
from py_yardstick import aic, bic, hqic, metric_set, rmse, mae

truth    = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
estimate = pd.Series([1.1, 1.9, 3.1, 3.9, 5.0])

# Individual functions — return metric/value DataFrame
aic_result  = aic(truth, estimate, n_params=2)
bic_result  = bic(truth, estimate, n_params=2)
hqic_result = hqic(truth, estimate, n_params=2)

print(aic_result)
# metric   value
# aic      -8.42   (example)

# Combine with other metrics in a metric_set
ic_metrics = metric_set(aic, bic, hqic, rmse, mae)
results = ic_metrics(truth, estimate, n_params=2)
# metric   value
# aic      -8.42
# bic      -7.89
# hqic     -8.12
# rmse      0.08
# mae       0.06

# Practical: use after fit to compare model complexity
outputs, coefs, stats = fit.extract_outputs(test_data)
truth_col = outputs["actuals"]
pred_col  = outputs["fitted"]

n_features = len(coefs)  # number of predictors including intercept
aic_score  = aic(truth_col, pred_col, n_params=n_features)
```

**metric_set Compatibility:**
All three functions follow the standard `metric(truth, estimate, ...)` interface and are fully compatible with `metric_set()`. When using inside `tune_grid()` or `fit_resamples()`, pass via `metrics=metric_set(aic, bic)`. Note that `n_params` must be a keyword argument and is not inferred automatically from the model.

---

## Residual Diagnostic Plots: ACF and PACF

`py_visualize` provides Plotly-based ACF and PACF plots for residual diagnostics. Use these after fitting a time series model to assess whether residuals are white noise (no remaining autocorrelation structure).

**Function Signatures:**
```python title="Illustrative: syntax. invalid syntax"
plot_acf(
    residuals,
    max_lags: int = 20,
    title: str = "ACF",
    alpha: float = 0.05,
    theme: str = "dark"
) -> plotly.graph_objects.Figure

plot_pacf(
    residuals,
    max_lags: int = 20,
    title: str = "PACF",
    alpha: float = 0.05,
    theme: str = "dark"
) -> plotly.graph_objects.Figure
```

**Parameters (common to both):**
- `residuals` (array-like or pd.Series): Model residuals
- `max_lags` (int, default=20): Number of lags to display
- `title` (str): Plot title
- `alpha` (float, default=0.05): Significance level for the 95% confidence interval bands
  - Bars extending beyond the CI bands indicate significant autocorrelation
- `theme` (str, default="dark"): `"dark"` or `"light"` (uses py_visualize emerald palette)

**Returns:** `plotly.graph_objects.Figure` — interactive bar chart

**Interpreting the Plots:**
- **ACF** (Autocorrelation Function): Measures correlation of a series with its own lagged values. A spike at lag k means observations k periods apart are correlated. Useful for diagnosing MA order.
- **PACF** (Partial Autocorrelation Function): Measures correlation at lag k after removing effects of shorter lags. Useful for diagnosing AR order.
- Bars within the confidence bands → no significant autocorrelation at that lag (good)
- Bars outside the bands → remaining structure in residuals (consider a richer model)

**Example:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
from py_visualize import plot_acf, plot_pacf

# After fitting any time series model
outputs, coefs, stats = fit.extract_outputs(test_data)
residuals = outputs["residuals"]

# ACF — diagnose MA order or check white noise
fig_acf = plot_acf(residuals, max_lags=24, title="Residual ACF")
fig_acf.show()

# PACF — diagnose AR order
fig_pacf = plot_pacf(residuals, max_lags=24, title="Residual PACF")
fig_pacf.show()

# Tighter significance level
fig_acf = plot_acf(residuals, max_lags=36, alpha=0.01, theme="light")

# From a NestedWorkflowFit — check residuals for one group
outputs_all, _, _ = nested_fit.extract_outputs()
group_residuals = outputs_all[outputs_all["group"] == "store_001"]["residuals"]
plot_acf(group_residuals, max_lags=12, title="ACF: Store 001 Residuals").show()
```

**Common Diagnostic Patterns:**

| ACF Pattern | PACF Pattern | Suggested Action |
|-------------|--------------|-----------------|
| Decays slowly (sine wave) | Spikes at lags 1..p then cuts off | AR(p) model (add AR terms) |
| Cuts off after lag q | Decays slowly | MA(q) model (add MA terms) |
| Both decay slowly | Both decay slowly | ARMA(p,q) model |
| Spike at lag m (seasonal) | Spike at lag m | Add seasonal differencing or seasonal terms |
| All bars within CI | All bars within CI | Residuals are white noise — model is adequate |

---

## Example Notebooks

Explore these models in action:

- **examples/01_hardhat_demo.ipynb** - Data preprocessing basics
- **examples/02_parsnip_demo.ipynb** - Linear regression (linear_reg)
- **examples/03_time_series_models.ipynb** - Prophet and ARIMA
- **examples/04_rand_forest_demo.ipynb** - Random Forest (rand_forest)
- **examples/05_recipes_comprehensive_demo.ipynb** - Feature engineering
- **examples/08_workflows_demo.ipynb** - Workflow composition
- **examples/10_tune_demo.ipynb** - Hyperparameter tuning
- **examples/11_workflowsets_demo.ipynb** - Multi-model comparison
- **examples/12_recursive_forecasting_demo.ipynb** - Recursive forecasting (recursive_reg)
- **examples/13_panel_models_demo.ipynb** - Panel/grouped modeling
- **examples/16_baseline_models_demo.ipynb** - Baseline models (null_model, naive_reg)
- **examples/17_gradient_boosting_demo.ipynb** - Gradient boosting (boost_tree)
- **examples/18_sklearn_regression_demo.ipynb** - sklearn models (decision_tree, nearest_neighbor, svm, mlp)
- **examples/19_time_series_ets_stl_demo.ipynb** - Time series (exp_smoothing, seasonal_reg)
- **examples/20_hybrid_models_demo.ipynb** - Hybrid models (arima_boost, prophet_boost, hybrid_model, lm_boost, stl_boost, ets_boost, gam_boost)
- **examples/21_advanced_regression_demo.ipynb** - Advanced regression (mars, poisson_reg, gen_additive_mod)

---

## Related Documentation

- **COMPLETE_WORKFLOW_REFERENCE.md** - Workflow composition and pipeline building
- **COMPLETE_WORKFLOWSET_REFERENCE.md** - Multi-model comparison and selection
- **COMPLETE_PANEL_GROUPED_GUIDE.md** - Comprehensive grouped/panel modeling guide
- **COMPLETE_TUNING_REFERENCE.md** - Hyperparameter tuning with grid search
- **COMPLETE_RECIPE_REFERENCE.md** - All 165 feature engineering steps
- **FORECASTING_GROUPED_ANALYSIS.md** - Grouped forecasting workflows

---

**Total Models Documented:** 78 model specs (77 active + deprecated `sarimax_reg`) with 99 registered engines on the default import (76 model types)
**Library Test Files:** 582
## 16. Registry Addendum (2026-12-04)

This section was added after comparing this reference with the live engine registry (`py_parsnip.engine_registry.ENGINE_REGISTRY`: 76 model types and 99 `(model, engine)` pairs on the default import; 78 and 103 after `import py_bayes`). The sections above did not list the model types and engines below. Executed examples with pasted output are in [Chapter 183](../chapters/207-model-catalogue-reconciliation.md); narrative treatment of the older entries is in [Chapter 182](../chapters/36-the-model-catalog-in-depth.md).

### Model types missing from the sections above

Signatures below were printed with `inspect.signature` on the live factories.

```text
C5_rules(trees: int = 1, min_n: int = 2, engine: str = 'c5') -> ModelSpec
cubist_rules(committees: int = 1, neighbors: int = 0, max_rules: Optional[int] = None, engine: str = 'cubist') -> ModelSpec
arfima_reg(non_seasonal_ar: int = 0, fractional_d: Union[float, str, NoneType] = 'estimate', non_seasonal_ma: int = 0, non_seasonal_differences: int = 0, with_intercept: bool = True, method: str = 'whittle', engine: str = 'mle') -> ModelSpec
garch_multivariate_reg(type: str = 'dcc', p: int = 1, q: int = 1, a_order: int = 1, b_order: int = 1, distribution: str = 'normal', engine: str = 'mgarch') -> ModelSpec
stoch_vol_reg(mean: str = 'constant', distribution: str = 'normal', return_type: str = 'none', engine: str = 'pymc') -> ModelSpec
chronos_reg(prediction_length: Optional[int] = None, quantile_levels: Optional[Sequence[float]] = None, model_id: str = 'amazon/chronos-2', revision: Optional[str] = None, device: Optional[str] = None, cache_dir: Optional[str] = None, id_column: Optional[str] = None, allow_download: bool = False, engine: str = 'brulee_chronos') -> ModelSpec
logistic_reg(penalty: Optional[float] = None, mixture: Optional[float] = None, engine: str = 'sklearn') -> ModelSpec
hurdle_reg(dist: Literal['poisson', 'negbin'] = 'poisson', zerodist: Literal['poisson', 'negbin'] = 'poisson', engine: str = 'statsmodels') -> ModelSpec
zero_inflated_reg(dist: Literal['poisson', 'negbin'] = 'poisson', inflation: Literal['logit', 'probit'] = 'logit', engine: str = 'statsmodels') -> ModelSpec
dynamic_factor_reg(k_factors: int = 1, factor_order: int = 1, error_order: int = 0, engine: str = 'statsmodels') -> ModelSpec
nnetar_reg(non_seasonal_ar: int = 2, seasonal_period: int = 0, seasonal_ar: int = 1, hidden_units: int = 2, decay: float = 0.1, repeats: int = 1, max_iter: int = 200, engine: str = 'sklearn') -> ModelSpec
temporal_hierarchy(seasonal_period: int = 12, agg_period: int = 3, method: Literal['bottom_up', 'average'] = 'bottom_up', engine: str = 'parsnip') -> ModelSpec
vecm_reg(k_ar_diff: int = 1, coint_rank: int = 1, deterministic: Literal['n', 'co', 'ci', 'lo', 'li'] = 'n', engine: str = 'statsmodels') -> ModelSpec
```

| Model | Mode | Engine(s) | Needs | Executed example |
|---|---|---|---|---|
| `C5_rules` | classification | `c5` (pure Python, not the C5.0 binary) | nothing extra | Chapter 183 |
| `cubist_rules` | regression | `cubist` | `pip install cubist` | Chapter 183 |
| `arfima_reg` | regression (raw-path time series) | `mle` | statsmodels | Chapter 183 |
| `garch_multivariate_reg` | regression (raw-path, multivariate formula `r1 + r2 ~ date`) | `mgarch`; `predict` types `numeric`, `conf_int`, `correlation`, `covariance` | dependency list not verified | Chapter 183 (`type="ccc"`) |
| `stoch_vol_reg` | regression (raw-path, Bayesian) | `pymc` | `pip install -e ".[bayes]"` | Chapter 183 |
| `chronos_reg` | regression (raw-path, pretrained) | `brulee_chronos` | `chronos` extra and weights; library-only, not on the dashboard | not executed |
| `logistic_reg` | classification | `sklearn` | nothing extra | Chapter 182 |
| `hurdle_reg`, `zero_inflated_reg` | regression (counts) | `statsmodels` | nothing extra | Chapter 182 |
| `dynamic_factor_reg`, `vecm_reg` | regression (raw-path, multivariate) | `statsmodels` | nothing extra | Chapter 182 |
| `nnetar_reg` | regression (raw-path) | `sklearn` | nothing extra | Chapter 182 |
| `temporal_hierarchy` | regression (raw-path) | `parsnip` | nothing extra | Chapter 182 |

### Engines missing from the sections above

| Model | Engine | Note |
|---|---|---|
| `boost_tree` | `hist_gradient` | sklearn HistGradientBoosting; `type="numeric"` only; `extract_outputs()` stats carry no error metrics (see Chapter 183) |
| `rule_fit` | `xrf` | XGBoost rule generator; `trees`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `mtry` are `xrf`-only |
| `arima_boost` | `hybrid_arima_lightgbm`, `hybrid_arima_catboost`, `hybrid_auto_arima_xgboost`, `hybrid_auto_arima_lightgbm`, `hybrid_auto_arima_catboost` | default engine is `hybrid_arima_xgboost` |
| `prophet_boost` | `hybrid_prophet_lightgbm`, `hybrid_prophet_catboost` | needs `prophet` |
| `recursive_reg` | `skforecast_direct`, `skforecast_multiseries` | `steps=` is the direct engine's trained horizon; `series_col=` names the panel id of the multiseries engine |

Call forms (the executed versions with output are in Chapter 183):

```python
from py_parsnip import C5_rules, cubist_rules, arfima_reg, garch_multivariate_reg, stoch_vol_reg

C5_rules(trees=1, min_n=5).set_mode("classification")
cubist_rules(committees=1, neighbors=0).set_mode("regression")
arfima_reg(non_seasonal_ar=1, fractional_d="estimate").set_mode("regression")
garch_multivariate_reg(type="ccc").set_mode("regression")
stoch_vol_reg().set_engine("pymc", draws=200, tune=200, chains=2)
```

---

**Last Updated:** 2026-09-19
**Project:** py-tidymodels (Python port of R tidymodels)

**Recent Additions (#209, now documented):**
- `discrim_linear` / `discrim_quad` — sklearn LDA / QDA (classification only)
- `survival_reg` — lifelines AFT + Cox PH (`[survival]`; raw path)
- `adam_reg` — smooth ADAM (`[adam]`; on the dashboard since the Space moved to `python:3.11-slim`)
- `neural_forecast_reg` — Nixtla N-HiTS (`[neural]`; on the dashboard, extra not installed on the Space image)

**Recent Additions (v0.9.9, now fully documented):**
- `lm_gam` - Linear Model + GAM Residuals hybrid via hybrid_lm_gam engine (requires pygam)

**Recent Additions (v0.9.0, now fully documented):**
- `stl_reg` - STL decomposition model via statsmodels STLForecast + ARIMA(1,1,0)
- `extra_trees` - Extremely Randomised Trees via sklearn (regression and classification)
- `naive_bayes` - Gaussian Naive Bayes classifier via sklearn (classification only)

**Previous Additions (v0.8.0, fully documented):**
- `neural_prophet_reg` - NeuralProphet deep learning time series (AR-Net + Prophet decomposition)
- `panel_reg` - Panel/grouped data with fixed/random effects (Linear Mixed Effects Models)
- `tbats_reg` - TBATS for complex/multiple seasonal periods (via statsforecast)
- `theta_reg` - Theta method for robust univariate forecasting (via statsforecast)
- `croston_reg` - Croston's method for intermittent demand forecasting (via statsforecast)

**Additional models available in the library:**
- `sarimax_reg` - **DEPRECATED.** Use `arima_reg` instead, which supports all SARIMAX parameters including seasonal components. `sarimax_reg` will issue a deprecation warning when used.
- `logistic_bayes` - Bayesian logistic regression (via py_bayes/pymc)
- `poisson_bayes` - Bayesian Poisson GLM (via py_bayes/pymc)

**New Features (v0.9.0):**
- `naive_reg(seasonal_period=N)` shorthand automatically activates `strategy="seasonal_naive"`
- `linear_reg(penalty, mixture)` — Ridge/Lasso/ElasticNet via sklearn with full `tune()` support
- `tune_random()` — 7th tuning method (convenient random search, see COMPLETE_TUNING_REFERENCE.md)
- `aic()`, `bic()`, `hqic()` — information criteria metrics in py_yardstick
- `plot_acf()`, `plot_pacf()` — Plotly ACF/PACF diagnostic plots in py_visualize

**Previous New Features (v0.8.0):**
- `fit_nested()` and `fit_global()` now available directly on ModelSpec
- `n_jobs` parameter for parallel processing on all fit methods
- `set_inner_n_jobs()` for controlling model-level parallelism
