# Time Series Feature Engineering & Selection Configuration Guide

## py-tidymodels Recipe Steps Comprehensive Reference

**Generated:** 2025-01-13 | **Updated:** 2026-03-16
**Library Version:** py-tidymodels v1.1.0 | 1169 test files, 78 model spec files, 99 engines on the default import, 184 recipe step methods
**Purpose:** Comprehensive guide for configuring time series feature engineering and selection pipelines

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Current Configuration Analysis](#2-current-configuration-analysis)
3. [Complete Recipe Steps Inventory](#3-complete-recipe-steps-inventory)
4. [Step Ordering & Data Leakage Prevention](#4-step-ordering--data-leakage-prevention)
5. [Alternative Configurations](#5-alternative-configurations)
6. [Advanced Feature Engineering Patterns](#6-advanced-feature-engineering-patterns)
7. [Feature Selection Strategy Guide](#7-feature-selection-strategy-guide)
8. [Causal Discovery Integration](#8-causal-discovery-integration)
9. [Financial Time Series Patterns](#9-financial-time-series-patterns)
10. [Performance Optimization](#10-performance-optimization)
11. [Common Pitfalls & Solutions](#11-common-pitfalls--solutions)
12. [Ready-to-Use Configuration Templates](#12-ready-to-use-configuration-templates)

---

## 1. Executive Summary

### Key Findings from Configuration Review

| Area | Status | Priority Action |
|------|--------|-----------------|
| Step Ordering | ⚠️ Suboptimal | Move `StepNaOmit` after lag/diff |
| Data Leakage | ✅ Safe defaults | `StepRolling` defaults to `closed='left'`; verify not overridden |
| Feature Selection CV | ❌ Missing | Add `cv_type='timeseries'` |
| Seasonality Handling | ❌ Missing | Add `StepFourier` |
| Causal Selection | ❌ Not Used | Consider `StepSelectPCMCI` |
| Redundancy | ⚠️ Present | Remove `StepPvalue` after permutation |

### Quick Wins (Immediate Improvements)

![Style A: step_lag → step_rolling → step_fourier → step_naomit. Build features first; drop warmup NaNs last.](../textbook/textbook/images/style-a/sa_ch08_ts_step_order.png)

![TS recipe order: step_lag → step_rolling → step_fourier → step_naomit. Lags and rolling take lists (lags=, stats=). Drop warmup NaNs after features, not before.](../textbook/textbook/images/quickstart/qs_ts_step_order.png)

```python title="Leak-safe TS add-ons: timeseries CV, rolling, Fourier, auto lags"
# 1. Fix permutation importance CV type
StepSelectPermutation(outcome='target', top_n=6, cv_type='timeseries')

# 2. Add rolling features (closed='left' is the default, prevents leakage)
StepRolling(all_numeric_predictors(), window=[3,6,12], stats=['mean','std'])

# 3. Add seasonality features
StepFourier(date_column='date', period=12, K=3)

# 4. Use automatic lag selection
StepLagAuto(all_numeric_predictors(), outcome='target', method='ccf', max_lag=12)
```

---

## 2. Current Configuration Analysis

### Your Original Configuration

```python title="Illustrative: NameError. NameError: name 'StepDiff' is not defined"
step_options = {
    "s1": [None, [StepDiff(...), StepLag(...), StepRm(...)]],
    "d": [StepNzv(unique_cut=0.9)],
    "f1": [StepSelectCorr(outcome='target', threshold=0.90, method="multicollinearity")],
    "std": [StepNormalize(all_numeric_predictors())],
    "combo": [StepEwm(...), StepPercentile(...), StepFractionalDiff(...)],
    "fs1": [StepSelectPermutation(..., top_n=n) for n in [4, 6, 8]],
    "pval": [StepPvalue(outcome='target', threshold=0.1)],
    "na": [StepNaOmit()]
}
```

### Detailed Step-by-Step Analysis

#### Step s1: Stationarity Transformation
| Current | Issue | Recommendation |
|---------|-------|----------------|
| `StepDiff(lag=1)` | Fixed lag | Use `StepStationary(test='both')` for auto-detection |
| `StepLag(lags=[1])` | Single lag | Use `StepLagAuto` or `StepBestLag` |
| `StepRm(columns=original)` | Manual removal | Automatic via selector patterns |

**Improved Version:**
```python title="Illustrative: syntax. illegal target for annotation"
"s1": [
    None,
    [StepStationary(all_numeric_predictors(), test='adf', max_diff=2),
     StepLagAuto(all_numeric_predictors(), outcome='target', method='ccf', max_lag=12)]
]
```

#### Step d: Variance Filtering
| Current | Assessment |
|---------|------------|
| `StepNzv(unique_cut=0.9)` | ✅ Good - removes near-constant features |

**Enhancement Option:**
```python title="Illustrative: syntax. illegal target for annotation"
"d": [
    StepNzv(all_numeric_predictors(), unique_cut=0.9),
    [StepNzv(all_numeric_predictors(), unique_cut=0.9),
     StepZv(all_numeric_predictors())]  # Also remove zero-variance
]
```

#### Step f1: Multicollinearity Handling
| Current | Issue | Recommendation |
|---------|-------|----------------|
| `StepSelectCorr(method='multicollinearity')` | Before feature engineering | Move AFTER combo steps |

**Why This Matters:**
- New features from `combo` may introduce multicollinearity
- Filtering before engineering may remove useful base features

#### Step std: Normalization
| Current | Assessment |
|---------|------------|
| `StepNormalize` | ✅ Correct position before feature engineering |

**Alternatives to Consider:**
```python title="Illustrative: syntax. illegal target for annotation"
"std": [
    StepNormalize(all_numeric_predictors()),  # Z-score
    StepRange(all_numeric_predictors(), min=0, max=1),  # Min-max scaling
    StepCenter(all_numeric_predictors()),  # Mean centering only
]
```

#### Step combo: Feature Engineering
| Current | Missing | Priority |
|---------|---------|----------|
| `StepEwm` | `StepRolling` | High |
| `StepPercentile` | `StepFourier` | High |
| `StepFractionalDiff` | `StepExpanding` | Medium |

**Critical Missing: Seasonality Features**
```python title="Illustrative: NameError. NameError: name 'StepFourier' is not defined"
# Monthly seasonality
StepFourier(date_column='date', period=12, K=3)

# Weekly seasonality (for daily data)
StepFourier(date_column='date', period=7, K=2)

# Annual seasonality
StepFourier(date_column='date', period=365, K=5)
```

#### Step fs1: Feature Selection
| Current | Issue |
|---------|-------|
| `StepSelectPermutation(cv_type=None)` | ❌ Uses k-fold CV by default |

**Critical Fix:**
```python title="Illustrative: NameError. NameError: name 'StepSelectPermutation' is not defined"
from sklearn.ensemble import RandomForestRegressor
StepSelectPermutation(
    outcome='target',
    model=RandomForestRegressor(n_estimators=50, random_state=42),
    top_n=6,
    cv_type='timeseries',  # CRITICAL for time series
    n_repeats=5,
    random_state=42
)
```

#### Step pval: Statistical Significance
| Current | Issue |
|---------|-------|
| `StepPvalue` after permutation | Redundant - both filter by importance |

**Recommendation:** Remove `StepPvalue` OR replace permutation with it:
```python title="Illustrative: syntax. illegal target for annotation"
# Option A: Remove pval, keep permutation
"fs1": [StepSelectPermutation(...)],
# "pval": removed

# Option B: Use pval instead of permutation (faster, less robust)
"fs1": [StepPvalue(outcome='target', threshold=0.05)]
```

#### Step na: Missing Value Handling
| Current | Issue |
|---------|-------|
| `StepNaOmit` at end | Should be after lag/diff, before selection |

**Correct Position:**
```python title="Illustrative: NameError. NameError: name 'StepNaOmit' is not defined"
step_options = {
    "s1": [...],  # Creates NaN from lag/diff
    "na": [StepNaOmit()],  # Handle NaN immediately
    "d": [...],
    # ... rest of pipeline
}
```

---

## 3. Complete Recipe Steps Inventory

### 3.1 Time Series Core Steps

| Step | Purpose | Key Parameters | Leakage Risk |
|------|---------|----------------|--------------|
| `StepLag` | Create lagged features | `lags=[1,2,3,6,12]` | None |
| `StepDiff` | Differencing | `lag=1, differences=1` | None |
| `StepPctChange` | Percentage change | `periods=1` | None |
| `StepRolling` | Rolling statistics | `window, stats, closed='left'` | ⚠️ Use `closed='left'` |
| `StepDate` | Date features | `features=['year','month',...]` | None |
| `StepCyclicEncode` | Sin/cos encoding | `features=['month','dow']` | None |

### 3.2 Time Series Extended Steps

| Step | Purpose | Key Parameters | When to Use |
|------|---------|----------------|-------------|
| `StepHoliday` | Holiday indicators | `country='US'` | Retail, demand forecasting |
| `StepFourier` | Seasonality features | `period, K` | **Always for seasonal data** |
| `StepTimeseriesSignature` | Comprehensive time | `features=[...]` | Quick feature extraction |
| `StepLead` | Look-ahead features | `leads=[1,2]` | **Only for X features, not y** |
| `StepEwm` | Exponential smoothing | `span, statistics` | Trend detection |
| `StepExpanding` | Cumulative stats | `exclude_current=True` | Long-term patterns |

### 3.3 Time Series Transformation Steps

| Step | Purpose | Key Parameters | Use Case |
|------|---------|----------------|----------|
| `StepStationary` | Auto-differencing | `test='adf'/'kpss'/'both'` | Non-stationary series |
| `StepDeseasonalize` | Remove seasonality | `period, method='stl'` | Strong seasonal patterns |
| `StepDetrend` | Remove trend | `method='linear'` | Trending series |
| `StepCleanAnomalies` | Outlier handling | `method='stl'/'twitter'` | Noisy data |
| `StepBestLag` | Granger lag selection | `max_lag, test='ssr_ftest'` | Optimal lag per feature |
| `StepLagAuto` | ACF/PACF lag selection | `method='ccf', max_lag` | Data-driven lag selection |
| `StepFractionalDiff` | Fractional differencing | `auto_d=True` | Preserve memory while stationary |
| `StepDetectRegime` | Changepoint/regime detection | `model='l2', n_bkps, penalty` | Structural breaks, regime shifts |

### 3.4 Dimensionality Reduction Steps

| Step | Type | Key Parameters | Best For |
|------|------|----------------|----------|
| `StepPCA` | Unsupervised | `num_comp, threshold` | Correlated features |
| `StepPls` | Supervised | `outcome, num_comp` | **Prediction-focused** |
| `StepIca` | Unsupervised | `num_comp, algorithm` | Independent signals |
| `StepKpca` | Non-linear | `kernel='rbf', num_comp` | Non-linear relationships |

### 3.5 Feature Selection Steps

#### Filter Methods (Fast, Less Accurate)
| Step | Criterion | Key Parameters |
|------|-----------|----------------|
| `StepSelectCorr` | Correlation | `threshold, method` |
| `StepFilterAnova` | ANOVA F-test | `top_n, use_pvalue` |
| `StepFilterMutualInfo` | Mutual information | `top_n, n_neighbors` |
| `StepPvalue` | Statistical significance | `threshold` |
| `StepNzv` | Variance | `unique_cut` |

#### Wrapper Methods (Slower, More Accurate)
| Step | Method | Key Parameters |
|------|--------|----------------|
| `StepSelectPermutation` | Permutation importance | `cv_type='timeseries'` |
| `StepSelectShap` | SHAP values | `model, top_n, shap_samples` |
| `StepBoruta` | All-relevant | `max_iter, alpha` |
| `StepRfe` | Recursive elimination | `n_features, step` |
| `StepSelectStability` | Bootstrap stability | `n_bootstrap, threshold` |
| `StepSelectLofo` | Leave-one-feature-out | `model, metric` |

#### Ensemble Methods (Most Robust)
| Step | Approach | Key Parameters |
|------|----------|----------------|
| `StepSelectEnsemble` | Multi-method voting | `methods, aggregation` |
| `StepSelectConsensusBoruta` | Multi-run Boruta | `n_runs, consensus_threshold` |
| `StepSelectScreening` | Two-stage | `screening_method, refined_method` |
| `StepSelectAggregator` | Meta-aggregator | `steps, aggregation` |

#### Advanced Methods
| Step | Specialty | Key Parameters |
|------|-----------|----------------|
| `StepSelectGeneticAlgorithm` | Constrained optimization | `constraints, use_nsga2` |
| `StepSelectMonotonic` | Monotonic relationships | `threshold, direction` |
| `StepSelectRegimeAware` | Non-stationary data | `n_regimes, regime_method` |

### 3.6 Causal Selection Steps

| Step | Algorithm | Key Parameters | Output |
|------|-----------|----------------|--------|
| `StepSelectPCMCI` | PC + MCI | `tau_max, pc_alpha, method` | Causal links, p-values, lags |
| `StepSelectVARLiNGAM` | VAR + LiNGAM | `lags, top_n, threshold` | Causal ordering |
| `StepSelectGranger` | Granger causality | `max_lag, alpha` | Causal features |

### 3.7 Financial Indicator Steps

| Step | Indicators | Key Parameters |
|------|------------|----------------|
| `StepOscillators` | RSI, MACD, Stochastic | `rsi_periods, macd` |
| `StepVolatility` | ATR, Bollinger Bands | `atr, bbands, bbands_period` |
| `StepTrend` | ADX, SMA, EMA | `adx, adx_periods` |

---

## 4. Step Ordering & Data Leakage Prevention

### 4.1 Recommended Step Order

```
┌─────────────────────────────────────────────────────────────────────┐
│                    RECOMMENDED PIPELINE ORDER                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  1. STATIONARITY & LAG CREATION                                     │
│     └─> StepStationary, StepLag, StepDiff, StepLagAuto              │
│                                                                      │
│  2. MISSING VALUE HANDLING                                          │
│     └─> StepNaOmit, StepImpute*                                     │
│                                                                      │
│  3. VARIANCE FILTERING                                              │
│     └─> StepNzv, StepZv                                             │
│                                                                      │
│  4. NORMALIZATION                                                   │
│     └─> StepNormalize, StepRange, StepCenter                        │
│                                                                      │
│  5. FEATURE ENGINEERING                                             │
│     └─> StepRolling, StepEwm, StepFourier, StepExpanding,           │
│         StepPercentile, StepFractionalDiff                          │
│                                                                      │
│  6. MULTICOLLINEARITY HANDLING                                      │
│     └─> StepSelectCorr(method='multicollinearity')                  │
│                                                                      │
│  7. DIMENSIONALITY REDUCTION (Optional)                             │
│     └─> StepPCA, StepPls, StepKpca                                  │
│                                                                      │
│  8. FEATURE SELECTION                                               │
│     └─> StepSelectPermutation, StepSelectShap, StepSelectEnsemble   │
│                                                                      │
│  9. FINAL FILTERING (Optional)                                      │
│     └─> StepSelectMonotonic, StepPvalue                             │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 4.2 Data Leakage Prevention Checklist

| Step | Parameter | Required Value | Default | Risk Level |
|------|-----------|----------------|---------|------------|
| `StepRolling` | `closed` | `'left'` | `'left'` | 🟢 Safe by default |
| `StepExpanding` | `exclude_current` | `True` | `True` | 🟡 Medium |
| `StepSelectPermutation` | `cv_type` | `'timeseries'` | `'kfold'` | 🔴 High |
| `StepSelectShap` | `cv_type` | `'timeseries'` | `'kfold'` | 🔴 High |
| `StepPercentile` | - | Fit on train only | All data | 🟡 Medium |
| `StepNormalize` | - | Fit on train only | Auto | 🟢 Low |

**Context-Aware Selectors:** Selectors like `all_numeric_predictors()`, `all_predictors()`, etc. are context-aware and **automatically exclude the outcome column** when used within a recipe. The outcome is extracted from the formula and propagated via a DataFrame attribute. No manual exclusion is needed.

### 4.3 Leakage-Safe Configuration Template

```python title="Illustrative: NameError. NameError: name 'StepRolling' is not defined"
from sklearn.ensemble import RandomForestRegressor
# ALWAYS use these parameters for time series
SAFE_ROLLING = StepRolling(
    all_numeric_predictors(),
    window=[3, 6, 12],
    stats=["mean", "std", "min", "max"],
    closed='left'  # CRITICAL: excludes current observation
)

SAFE_EXPANDING = StepExpanding(
    all_numeric_predictors(),
    statistics=["mean", "std"],
    min_periods=3,
    exclude_current=True  # CRITICAL: excludes current observation
)

SAFE_PERMUTATION = StepSelectPermutation(
    outcome='target',
    model=RandomForestRegressor(n_estimators=50, random_state=42),
    top_n=6,
    cv_type='timeseries',  # CRITICAL: respects temporal order
    n_repeats=5,
    random_state=42
)

SAFE_SHAP = StepSelectShap(
    outcome='target',
    model=GradientBoostingRegressor(n_estimators=50, random_state=42),
    top_n=6,
    cv_type='timeseries',  # CRITICAL: respects temporal order
    shap_samples=100,
    random_state=42
)
```

---

## 5. Alternative Configurations

### 5.1 Configuration: Minimal Baseline

**Use Case:** Quick baseline, limited compute, interpretability required

```python
from py_recipes.steps.feature_selection import StepSelectCorr
from py_recipes import Recipe
from py_recipes.selectors import all_numeric_predictors
from py_recipes.steps import (
    StepLag, StepNaOmit, StepNormalize, StepSelectCorr
)

step_options_minimal = {
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3])
    ],
    "na": [StepNaOmit()],
    "std": [StepNormalize(all_numeric_predictors())],
    "filter": [
        StepSelectCorr(outcome='target', threshold=0.9, method='multicollinearity')
    ]
}

# Generates: 1 recipe
# Estimated training time: ~30 seconds per model
```

### 5.2 Configuration: Standard Time Series

**Use Case:** General-purpose time series forecasting

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
from py_recipes.steps import (
    StepLag, StepDiff, StepRolling, StepNaOmit, StepNzv,
    StepNormalize, StepSelectCorr, StepSelectPermutation
)
from sklearn.ensemble import RandomForestRegressor

step_options_standard = {
    # Lag and differencing
    "ts": [
        [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
         StepDiff(all_numeric_predictors(), lag=1)]
    ],

    # Handle NaN from lag/diff
    "na": [StepNaOmit()],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Rolling features (leakage-safe)
    "roll": [
        StepRolling(all_numeric_predictors(), window=[3, 6],
                    stats=["mean", "std"], closed='left')
    ],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Feature selection
    "fs": [
        StepSelectPermutation(
            outcome='target',
            model=RandomForestRegressor(n_estimators=50, random_state=42),
            top_n=8,
            cv_type='timeseries'
        )
    ]
}

# Generates: 1 recipe
# Estimated training time: ~2-5 minutes per model
```

### 5.3 Configuration: Comprehensive Exploration

**Use Case:** AutoML-style exploration, sufficient compute available

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
from py_recipes.steps import (
    StepLag, StepStationary, StepRolling, StepEwm,
    StepFourier, StepExpanding, StepFractionalDiff, StepNaOmit,
    StepNzv, StepNormalize, StepRange, StepSelectCorr, StepPls,
    StepSelectPermutation, StepSelectShap, StepSelectEnsemble
)
from py_recipes.steps.timeseries_auto import StepLagAuto
from py_workflowsets import all_combinations

step_options_comprehensive = {
    # Stationarity: compare approaches
    "stationary": [
        None,  # No transformation
        StepStationary(all_numeric_predictors(), test='adf', max_diff=2),
        StepFractionalDiff(all_numeric_predictors(), auto_d=True)
    ],

    # Lag selection: manual vs automatic
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
        StepLagAuto(all_numeric_predictors(), outcome='target',
                    method='ccf', max_lag=12, min_lags=3)
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalization: compare approaches
    "norm": [
        StepNormalize(all_numeric_predictors()),
        StepRange(all_numeric_predictors(), min_val=0, max_val=1)
    ],

    # Feature engineering: all combinations
    "fe": all_combinations([
        StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                    stats=["mean", "std"], closed='left'),
        StepEwm(all_numeric_predictors(), span=5, statistics=["mean", "std"]),
        StepExpanding(all_numeric_predictors(), statistics=["mean"],
                      min_periods=3, exclude_current=True),
        StepFourier(date_column='date', period=12, K=3)
    ]),

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Dimensionality reduction: optional
    "dr": [
        None,
        StepPls(all_numeric_predictors(), outcome='target', num_comp=5)
    ],

    # Feature selection: compare methods
    "fs": [
        StepSelectPermutation(outcome='target', top_n=8, cv_type='timeseries',
                              model=RandomForestRegressor(n_estimators=50)),
        StepSelectShap(outcome='target', top_n=8, cv_type='timeseries',
                       model=GradientBoostingRegressor(n_estimators=50)),
        StepSelectEnsemble(outcome='target', top_n=8,
                           methods=['lasso', 'rf_importance', 'mutual_info'],
                           aggregation='voting')
    ]
}

# Generates: 3 × 2 × 1 × 1 × 2 × 15 × 1 × 2 × 3 = 1,080 recipes
# Warning: May require significant compute time
# Consider parallel execution with n_jobs=-1
```

### 5.4 Configuration: Causal Discovery Focus

**Use Case:** Interpretable models, causal inference, regulatory requirements

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps import (
    StepBestLag, StepNaOmit, StepNzv, StepNormalize,
    StepSelectPCMCI, StepSelectVARLiNGAM, StepSelectGranger,
    StepSelectMonotonic
)

step_options_causal = {
    # Granger-causality based lag selection
    "lag": [
        StepBestLag(outcome='target', columns=all_numeric_predictors(),
                    max_lag=12, test='ssr_ftest')
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Causal selection: compare approaches
    "causal": [
        # PCMCI: constraint-based causal discovery
        StepSelectPCMCI(
            outcome='target',
            tau_max=3,
            pc_alpha=0.05,
            method='parcorr',  # 'gpdc' for non-linear
            return_all_significant=True
        ),

        # VARLiNGAM: score-based causal discovery
        StepSelectVARLiNGAM(
            outcome='target',
            lags=2,
            top_n=8,
            prune=True,
            threshold=0.1
        ),

        # Granger: classical approach
        StepSelectGranger(
            outcome='target',
            max_lag=5,
            alpha=0.05,
            bidirectional=True
        )
    ],

    # Ensure monotonic relationships (interpretability)
    "monotonic": [
        None,
        StepSelectMonotonic(outcome='target', threshold=0.5, direction='any')
    ]
}

# Generates: 1 × 1 × 1 × 1 × 3 × 2 = 6 recipes
# Focus: Interpretable, causally-valid feature sets
```

### 5.5 Configuration: Financial Time Series

**Use Case:** Stock prices, forex, commodities, financial forecasting

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps import (
    StepLag, StepDiff, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepOscillators, StepVolatility, StepTrend,
    StepSelectPermutation, StepSelectShap
)

step_options_financial = {
    # Returns and price features
    "returns": [
        [StepDiff(columns=['close'], lag=1),  # Daily returns
         StepLag(all_numeric_predictors(), lags=[1, 2, 5, 10, 20])]
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Technical indicators
    "oscillators": [
        StepOscillators(
            date_col='date',
            close_col='close',
            rsi_periods=[14, 21],
            macd=True,
            stochastic=True
        )
    ],

    "volatility": [
        None,
        StepVolatility(
            date_col='date',
            close_col='close',
            high_col='high',
            low_col='low',
            atr=True,
            bbands=True,
            bbands_period=20
        )
    ],

    "trend": [
        None,
        StepTrend(
            date_col='date',
            close_col='close',
            high_col='high',
            low_col='low',
            adx=True,
            adx_periods=[14]
        )
    ],

    # Rolling statistics (leakage-safe)
    "roll": [
        StepRolling(all_numeric_predictors(), window=[5, 10, 20],
                    stats=["mean", "std", "min", "max"], closed='left')
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.95)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Feature selection
    "fs": [
        StepSelectPermutation(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
        StepSelectShap(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
    ]
}

# Generates: 1 × 1 × 1 × 2 × 2 × 1 × 1 × 1 × 2 = 8 recipes
```

### 5.6 Configuration: Genetic Algorithm Optimization

**Use Case:** Constrained feature selection, multi-objective optimization

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectGeneticAlgorithm
)
from py_parsnip.models import linear_reg

step_options_genetic = {
    # Feature engineering
    "fe": [
        [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
         StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                     stats=["mean", "std"], closed='left')]
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Genetic algorithm feature selection
    "ga": [
        # Single-objective: minimize RMSE
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            metric='rmse',
            maximize=False,
            top_n=8,

            # Constraints
            constraints={
                'p_value': {'max': 0.10, 'method': 'fdr_bh'},
                'vif': {'max': 10.0, 'exclude_if_exceeded': True},
                'coef_stability': {'min': 0.6, 'method': 'correlation'}
            },

            # Time series CV
            cv_type='blocked',
            cv_gap=2,
            cv_folds=5,

            # GA parameters
            population_size=50,
            generations=80,
            mutation_rate=0.15,
            crossover_rate=0.8,
            elitism=0.1,
            crossover_method='uniform',

            # Ensemble for robustness
            n_ensemble=3,
            ensemble_strategy='voting',
            ensemble_threshold=0.6,

            # Performance
            cache_fitness=True,
            n_jobs=-1,
            random_state=42,
            verbose=True
        ),

        # Multi-objective: Pareto frontier (NSGA-II)
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),

            # NSGA-II mode
            use_nsga2=True,
            nsga2_objectives=['performance', 'sparsity', 'stability'],
            nsga2_selection_method='knee_point',

            # Constraints
            constraints={
                'vif': {'max': 10.0},
                'p_value': {'max': 0.05}
            },

            # Feature bounds
            min_features=3,
            max_features=10,

            # Time series CV
            cv_type='blocked',
            cv_folds=5,

            # GA parameters
            population_size=60,
            generations=100,

            n_jobs=-1,
            random_state=42
        )
    ]
}

# Generates: 1 × 1 × 1 × 1 × 2 = 2 recipes
# Note: GA selection is computationally intensive
```

### 5.7 Configuration: Ensemble Selection

**Use Case:** Maximum robustness, production systems

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps import (
    StepLag, StepRolling, StepFourier, StepNaOmit, StepNzv, StepNormalize,
    StepSelectEnsemble, StepSelectConsensusBoruta, StepSelectScreening,
    StepSelectAggregator, StepSelectPermutation, StepSelectShap
)

step_options_ensemble = {
    # Feature engineering
    "fe": [
        [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
         StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                     stats=["mean", "std"], closed='left'),
         StepFourier(date_column='date', period=12, K=3)]
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Ensemble selection approaches
    "fs": [
        # Method 1: Multi-method voting
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'mutual_info', 'correlation'],
            aggregation='voting',
            min_votes=2,  # Require at least 2 methods to agree
            top_n=8
        ),

        # Method 2: Rank aggregation (Borda count)
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'mutual_info'],
            aggregation='borda',
            top_n=8
        ),

        # Method 3: Consensus Boruta (bootstrap stability)
        StepSelectConsensusBoruta(
            outcome='target',
            n_runs=10,
            consensus_threshold=0.7,  # Selected in 70%+ of runs
            sample_fraction=0.8,
            random_state=42
        ),

        # Method 4: Two-stage screening
        StepSelectScreening(
            outcome='target',
            screening_method='correlation',
            screening_top_n=50,  # First stage: top 50
            refined_method='boruta',  # Second stage: Boruta
            refined_top_n=8
        ),

        # Method 5: Meta-aggregator (combine heterogeneous steps)
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectPermutation(outcome='target', top_n=10,
                                      cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
                StepSelectShap(outcome='target', top_n=10,
                               cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
            ],
            aggregation='intersection',  # Only features selected by both
            min_votes=2
        )
    ]
}

# Generates: 1 × 1 × 1 × 1 × 5 = 5 recipes
```

### 5.8 Configuration: High-Dimensional Data

**Use Case:** Many features (100+), need aggressive reduction

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
from py_recipes.steps import (
    StepLag, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepPCA, StepPls, StepSelectScreening, StepRfe
)

step_options_high_dim = {
    # Minimal lag (to control feature explosion)
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3])],

    # Handle NaN
    "na": [StepNaOmit()],

    # Aggressive variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.95)],

    # Remove highly correlated
    "corr": [StepSelectCorr(outcome='target', threshold=0.80,
                            method='multicollinearity')],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Dimensionality reduction
    "dr": [
        # PCA: unsupervised
        StepPCA(all_numeric_predictors(), threshold=0.95),  # 95% variance

        # PLS: supervised (better for prediction)
        StepPls(all_numeric_predictors(), outcome='target', num_comp=10),

        # Two-stage screening
        StepSelectScreening(
            outcome='target',
            screening_method='mutual_info',
            screening_top_n=50,
            refined_method='rfe',
            refined_top_n=15
        )
    ],

    # Final selection
    "fs": [
        None,  # DR step handles selection
        StepRfe(outcome='target', n_features=10, step=5)
    ]
}

# Generates: 1 × 1 × 1 × 1 × 1 × 3 × 2 = 6 recipes
```

### 5.9 Configuration: Regime-Aware Selection

**Use Case:** Non-stationary data, structural breaks, varying market conditions

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectRegimeAware, StepSelectPermutation
)

step_options_regime = {
    # Feature engineering
    "fe": [
        [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
         StepRolling(all_numeric_predictors(), window=[6, 12],
                     stats=["mean", "std"], closed='left')]
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Regime-aware selection
    "fs": [
        # HMM-based regime detection
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=2,
            regime_method='hmm',
            selection_method='rf_importance',
            top_n_per_regime=8
        ),

        # Volatility-based regimes
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=2,
            regime_method='volatility',
            selection_method='lasso',
            top_n_per_regime=8
        ),

        # Trend-based regimes
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=3,
            regime_method='trend',
            selection_method='rf_importance',
            top_n_per_regime=8
        ),

        # Standard (non-regime) for comparison
        StepSelectPermutation(
            outcome='target',
            top_n=8,
            cv_type='timeseries'
        , model=RandomForestRegressor(n_estimators=10, random_state=0))
    ]
}

# Generates: 1 × 1 × 1 × 1 × 4 = 4 recipes
```

---

## 6. Advanced Feature Engineering Patterns

### 6.1 Seasonality Feature Engineering

```python title="Illustrative: NameError. NameError: name 'StepFourier' is not defined"
# Pattern 1: Multiple seasonality periods
seasonality_steps = [
    StepFourier(date_column='date', period=7, K=3),    # Weekly
    StepFourier(date_column='date', period=30, K=5),   # Monthly
    StepFourier(date_column='date', period=365, K=10)  # Annual
]

# Pattern 2: Cyclic encoding for categorical time features
cyclic_steps = [
    StepDate(column='date', features=['month', 'dayofweek', 'hour']),
    StepCyclicEncode(column='date', features=['month', 'dayofweek', 'hour'])
]

# Pattern 3: Holiday effects
holiday_steps = [
    StepHoliday(date_column='date', country='US'),
    StepHoliday(date_column='date', country='US',
                holidays=['christmas', 'thanksgiving', 'independence_day'])
]
```

### 6.2 Lag Feature Engineering

```python title="Illustrative: NameError. NameError: name 'StepLag' is not defined"
# Pattern 1: Manual multi-scale lags
lag_multiscale = [
    StepLag(all_numeric_predictors(), lags=[1, 2, 3]),      # Short-term
    StepLag(all_numeric_predictors(), lags=[7, 14, 21]),    # Medium-term
    StepLag(all_numeric_predictors(), lags=[30, 60, 90])    # Long-term
]

# Pattern 2: Automatic lag selection
lag_auto = [
    # CCF-based (considers outcome correlation)
    StepLagAuto(all_numeric_predictors(), outcome='target',
                method='ccf', max_lag=20, min_lags=5),

    # PACF-based (considers feature autocorrelation)
    StepLagAuto(all_numeric_predictors(), outcome=None,
                method='pacf', max_lag=20, min_lags=3)
]

# Pattern 3: Granger-causality based
lag_granger = [
    StepBestLag(outcome='target', columns=all_numeric_predictors(),
                max_lag=12, test='ssr_ftest')
]
```

### 6.3 Rolling & Expanding Features

```python title="Illustrative: NameError. NameError: name 'StepRolling' is not defined"
# Pattern 1: Multi-window rolling (leakage-safe)
rolling_pattern = StepRolling(
    all_numeric_predictors(),
    window=[3, 6, 12, 24],
    stats=["mean", "std", "min", "max", "sum"],
    closed='left'  # CRITICAL
)

# Pattern 2: Exponential smoothing
ewm_pattern = StepEwm(
    all_numeric_predictors(),
    span=5,  # or halflife, alpha
    statistics=["mean", "std", "var"]
)

# Pattern 3: Expanding windows (cumulative features)
expanding_pattern = StepExpanding(
    all_numeric_predictors(),
    statistics=["mean", "std", "min", "max"],
    min_periods=3,
    exclude_current=True  # CRITICAL
)

# Pattern 4: Combined
combined_rolling = [
    rolling_pattern,
    ewm_pattern,
    expanding_pattern
]
```

### 6.4 Stationarity Transformations

```python title="Illustrative: NameError. NameError: name 'StepStationary' is not defined"
# Pattern 1: Automatic differencing
stationary_auto = StepStationary(
    all_numeric_predictors(),
    test='both',  # ADF and KPSS
    max_diff=2,
    seasonal_diff=False
)

# Pattern 2: Fractional differencing (preserve memory)
fractional_diff = StepFractionalDiff(
    all_numeric_predictors(),
    auto_d=True,  # Automatic d selection
    d_range=(0.0, 0.5)
)

# Pattern 3: Deseasonalization
deseasonalize = StepDeseasonalize(
    all_numeric_predictors(),
    period=12,
    model='additive',  # or 'multiplicative'
    method='stl'  # or 'classical'
)

# Pattern 4: Detrending
detrend = StepDetrend(
    all_numeric_predictors(),
    method='linear',  # or 'constant'
    breakpoints=0  # Piecewise linear if > 0
)
```

---

## 7. Feature Selection Strategy Guide

### 7.1 Strategy Selection Flowchart

```
┌─────────────────────────────────────────────────────────────────────┐
│                 FEATURE SELECTION STRATEGY GUIDE                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Q1: How many features do you have?                                 │
│      ├─> < 20 features → Skip to Q3                                 │
│      ├─> 20-100 features → Standard selection                       │
│      └─> > 100 features → Two-stage screening                       │
│                                                                      │
│  Q2: Is computational budget limited?                               │
│      ├─> Yes → Filter methods (correlation, ANOVA, mutual info)     │
│      └─> No → Wrapper methods (permutation, SHAP, Boruta)           │
│                                                                      │
│  Q3: Is interpretability critical?                                  │
│      ├─> Yes → Causal methods (PCMCI, VARLiNGAM, Granger)           │
│      │         + Monotonic filtering                                 │
│      └─> No → Any method based on performance                       │
│                                                                      │
│  Q4: Is data non-stationary / regime-switching?                     │
│      ├─> Yes → Regime-aware selection                               │
│      └─> No → Standard time series selection                        │
│                                                                      │
│  Q5: Do you need robustness / production deployment?                │
│      ├─> Yes → Ensemble methods (voting, Boruta consensus)          │
│      └─> No → Single method sufficient                              │
│                                                                      │
│  Q6: Are there constraints (VIF, p-value, stability)?               │
│      ├─> Yes → Genetic algorithm with constraints                   │
│      └─> No → Standard methods                                      │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 7.2 Method Comparison Matrix

| Method | Speed | Accuracy | Interpretability | Robustness | Best For |
|--------|-------|----------|------------------|------------|----------|
| `StepSelectCorr` | ⚡⚡⚡⚡⚡ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | Quick filtering |
| `StepFilterAnova` | ⚡⚡⚡⚡⚡ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | Linear relationships |
| `StepFilterMutualInfo` | ⚡⚡⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | Non-linear |
| `StepSelectPermutation` | ⚡⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | General purpose |
| `StepSelectShap` | ⚡⚡ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | Tree models |
| `StepBoruta` | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | All-relevant |
| `StepRfe` | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | Ranked importance |
| `StepSelectStability` | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Robust selection |
| `StepSelectPCMCI` | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Causal discovery |
| `StepSelectEnsemble` | ⚡⚡ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Production |
| `StepSelectGeneticAlgorithm` | ⚡ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Constrained |

### 7.3 Recommended Combinations

```python title="Illustrative: NameError. NameError: name 'StepSelectEnsemble' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
# Production-grade selection pipeline
production_selection = [
    # Stage 1: Quick filter
    StepSelectCorr(outcome='target', threshold=0.95, method='multicollinearity'),

    # Stage 2: Ensemble for robustness
    StepSelectEnsemble(
        outcome='target',
        methods=['lasso', 'rf_importance', 'mutual_info'],
        aggregation='voting',
        min_votes=2,
        top_n=10
    )
]

# Research/exploration pipeline
research_selection = [
    # Compare multiple methods
    StepSelectPermutation(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
    StepSelectShap(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
    StepBoruta(outcome='target', max_iter=100, alpha=0.05)
]

# Interpretable pipeline
interpretable_selection = [
    # Causal selection
    StepSelectPCMCI(outcome='target', tau_max=3, pc_alpha=0.05),

    # Ensure monotonic relationships
    StepSelectMonotonic(outcome='target', threshold=0.5)
]
```

---

## 8. Causal Discovery Integration

### 8.1 PCMCI Configuration Guide

```python title="Illustrative: NameError. NameError: name 'StepSelectPCMCI' is not defined"
# Basic PCMCI
pcmci_basic = StepSelectPCMCI(
    outcome='target',
    tau_max=3,  # Maximum lag to consider
    pc_alpha=0.05  # Significance level
)

# Advanced PCMCI with non-linear dependencies
pcmci_nonlinear = StepSelectPCMCI(
    outcome='target',
    tau_max=5,
    pc_alpha=0.01,
    method='gpdc',  # Gaussian process distance correlation
    return_all_significant=True,  # Return all significant features
    min_effect_size=0.1  # Minimum effect size threshold
)

# PCMCI with CMI for complex dependencies
pcmci_cmi = StepSelectPCMCI(
    outcome='target',
    tau_max=3,
    pc_alpha=0.05,
    method='cmi_knn',  # Conditional mutual information with k-NN
    
)
```

### 8.2 VARLiNGAM Configuration Guide

```python title="Illustrative: NameError. NameError: name 'StepSelectVARLiNGAM' is not defined"
# Basic VARLiNGAM
varlingam_basic = StepSelectVARLiNGAM(
    outcome='target',
    lags=1,  # VAR lag order
    top_n=10
)

# Advanced VARLiNGAM
varlingam_advanced = StepSelectVARLiNGAM(
    outcome='target',
    lags=2,  # Higher lag order
    top_n=10,
    prune=True,  # Prune weak connections
    threshold=0.1  # Pruning threshold
)
```

### 8.3 Causal vs Predictive Feature Sets

```python title="Illustrative: NameError. NameError: name 'StepSelectPCMCI' is not defined"
from sklearn.ensemble import RandomForestRegressor
# Compare causal and predictive feature sets
causal_comparison = {
    # Causal features (interpretable, stable)
    "causal": [
        StepSelectPCMCI(outcome='target', tau_max=3, pc_alpha=0.05)
    ],

    # Predictive features (may include spurious correlations)
    "predictive": [
        StepSelectPermutation(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
    ],

    # Combined: causal + predictive
    "combined": [
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectPCMCI(outcome='target', tau_max=3),
                StepSelectPermutation(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
            ],
            aggregation='union'  # Include both
        )
    ]
}
```

---

## 9. Financial Time Series Patterns

### 9.1 Complete Financial Feature Engineering

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps import (
    StepLag, StepDiff, StepPctChange, StepRolling, StepEwm,
    StepOscillators, StepVolatility, StepTrend, StepNaOmit,
    StepNzv, StepNormalize, StepSelectPermutation
)

financial_pipeline = {
    # Returns
    "returns": [
        [StepPctChange(columns=['close'], periods=1),  # Daily returns
         StepPctChange(columns=['close'], periods=5),  # Weekly returns
         StepPctChange(columns=['close'], periods=20)]  # Monthly returns
    ],

    # Price lags
    "lags": [
        StepLag(columns=['close', 'volume'], lags=[1, 2, 5, 10, 20])
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Oscillators (momentum)
    "oscillators": [
        StepOscillators(
            date_col='date',
            close_col='close',
            rsi_periods=[7, 14, 21],  # Multiple RSI periods
            macd=True,
            stochastic=True
        )
    ],

    # Volatility
    "volatility": [
        StepVolatility(
            date_col='date',
            close_col='close',
            high_col='high',
            low_col='low',
            atr=True,  # Average True Range
            bbands=True,  # Bollinger Bands
            bbands_period=20
        )
    ],

    # Trend
    "trend": [
        StepTrend(
            date_col='date',
            close_col='close',
            high_col='high',
            low_col='low',
            adx=True,  # Average Directional Index
            adx_periods=[7, 14, 21]
        )
    ],

    # Rolling statistics
    "rolling": [
        StepRolling(
            columns=['close', 'volume'],
            window=[5, 10, 20, 50],
            stats=["mean", "std", "min", "max"],
            closed='left'
        )
    ],

    # Exponential smoothing
    "ewm": [
        StepEwm(columns=['close', 'volume'], span=10, statistics=["mean", "std"])
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.95)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Feature selection
    "fs": [
        StepSelectPermutation(outcome='target', top_n=15, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
    ]
}
```

### 9.2 Multi-Asset Financial Pipeline

```python title="Illustrative: NameError. NameError: name 'StepLag' is not defined"
# For panel data with multiple assets
multi_asset_pipeline = {
    # Per-asset features
    "asset_fe": [
        [StepLag(columns=['close'], lags=[1, 2, 5], by='asset_id'),
         StepPctChange(columns=['close'], periods=1, by='asset_id'),
         StepRolling(columns=['close', 'volume'], window=[5, 20],
                     stats=["mean", "std"], closed='left', by='asset_id')]
    ],

    # Cross-asset features
    "cross_asset": [
        StepOscillators(
            date_col='date',
            close_col='close',
            group_col='asset_id',  # Group by asset
            rsi_periods=[14],
            macd=True
        )
    ],

    # Rest of pipeline...
}
```

---

## 10. Performance Optimization

### 10.1 Parallel Processing

```python title="Illustrative: NameError. NameError: name 'step_options' is not defined"
from py_workflowsets import WorkflowSet, generate_recipe_grid

# Generate recipes
recipes = generate_recipe_grid(
    formula=["target ~ ."],
    step_options=step_options
)

# Create workflow set
wf_set = WorkflowSet.from_cross(
    preprocessors=recipes,
    models=[linear_reg(), rand_forest(), boost_tree()]
)

# Parallel execution
results = wf_set.fit_resamples(
    data=train_data,
    resamples=time_series_cv(data, date_column="date", initial=30, assess=5, skip=5, slice_limit=5),
    n_jobs=-1,  # Use all CPU cores
    verbose=True
)

# Or for nested models
nested_results = wf_set.fit_nested(
    data=train_data,
    group_col='group',
    n_jobs=-1  # Parallel across groups
)
```

### 10.2 Memory Optimization

```python title="Illustrative: NameError. NameError: name 'StepLag' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
# For large datasets, process in chunks
from py_recipes import Recipe

# Create lightweight recipe (fewer features)
lightweight_recipe = Recipe(
    formula="target ~ .",
    steps=[
        StepLag(all_numeric_predictors(), lags=[1, 2, 3]),  # Fewer lags
        StepNaOmit(),
        StepNzv(all_numeric_predictors(), unique_cut=0.95),
        StepSelectCorr(outcome='target', threshold=0.8),  # Aggressive filter
        StepNormalize(all_numeric_predictors()),
        StepSelectPermutation(outcome='target', top_n=5, model=RandomForestRegressor(n_estimators=10, random_state=0))  # Fewer features
    ]
)
```

### 10.3 Recipe Count Management

```python title="Illustrative: NameError. NameError: name 'step_options' is not defined"
# Check recipe count before generation
from itertools import product

def count_recipes(step_options):
    """Count recipes without generating them."""
    counts = []
    for key, options in step_options.items():
        counts.append(len(options))
    return prod(counts)

from math import prod
estimated_count = count_recipes(step_options)
print(f"Will generate {estimated_count} recipes")

# If too many, reduce options
if estimated_count > 100:
    print("Warning: Consider reducing step options")
```

---

## 11. Common Pitfalls & Solutions

### 11.1 Data Leakage

| Pitfall | Symptom | Solution |
|---------|---------|----------|
| Rolling without `closed='left'` | Overly optimistic CV scores | Always use `closed='left'` |
| Expanding without `exclude_current` | Target leakage | Always use `exclude_current=True` |
| Percentile on full data | Distribution leakage | Fit on train only |
| K-fold CV for time series | Future information leak | Use `cv_type='timeseries'` |

### 11.2 Feature Explosion

| Pitfall | Symptom | Solution |
|---------|---------|----------|
| Too many lag combinations | Memory errors | Use `StepLagAuto` |
| Many rolling windows | Slow training | Limit to 3-4 windows |
| All combinations | Exponential growth | Use strategic combinations |

### 11.3 Step Ordering Issues

| Pitfall | Symptom | Solution |
|---------|---------|----------|
| NaOmit at end | Selection on incomplete data | Move after lag/diff |
| Normalize after engineering | Scale issues | Normalize before |
| Corr filter before engineering | Removes useful features | Move after engineering |

### 11.4 Selection Method Issues

| Pitfall | Symptom | Solution |
|---------|---------|----------|
| Single method | Unstable selection | Use ensemble |
| No CV for importance | Biased importance | Use `cv_type='timeseries'` |
| Redundant steps | Wasted compute | Remove p-value after permutation |

### 11.5 Python/Pandas Gotchas

| Pitfall | Symptom | Solution |
|---------|---------|----------|
| `x is not np.nan` | Always True (identity check, not value) | Use `not np.isnan(x)` or `pd.isna(x)` |
| `durbin_watson()` with parens | TypeError (it is a property) | Use `results.durbin_watson` (no parens) |
| Datetime in `"y ~ ."` formula | Treated as categorical | Datetime columns auto-excluded; use `step_date()` |
| `I()` formula syntax | FormulaError | Use `I(x1*x2)` for interactions, `I(x1**2)` for polynomials |
| `n_jobs=-1` with 120+ groups | OOM kill | Use `n_jobs=1` or `n_jobs=-2` |

---

## 12. Ready-to-Use Configuration Templates

### 12.1 Template: Quick Start

```python
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Quick start template for time series forecasting.
Minimal configuration with good defaults.
"""
from py_recipes import Recipe
from py_recipes.selectors import all_numeric_predictors
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv,
    StepNormalize, StepSelectCorr, StepSelectPermutation
)
from py_workflowsets import generate_recipe_grid
from sklearn.ensemble import RandomForestRegressor

step_options_quickstart = {
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],
    "fs": [StepSelectPermutation(outcome='target', top_n=8,
                                  cv_type='timeseries',
                                  model=RandomForestRegressor(n_estimators=50))]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_quickstart)
print(f"Generated {len(recipes)} recipes")  # 1 recipe
```

### 12.2 Template: Production Ready

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Production-ready template with robust feature selection.
Prioritizes stability and interpretability.
"""
from py_recipes.steps import (
    StepStationary, StepRolling, StepFourier, StepNaOmit,
    StepNzv, StepNormalize, StepSelectCorr, StepSelectEnsemble,
    StepSelectMonotonic
)
from py_recipes.steps.timeseries_auto import StepLagAuto

step_options_production = {
    "stationary": [StepStationary(all_numeric_predictors(), test='both', max_diff=2)],
    "lag": [StepLagAuto(all_numeric_predictors(), outcome='target',
                        method='ccf', max_lag=12, min_lags=3)],
    "na": [StepNaOmit()],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "season": [StepFourier(date_column='date', period=12, K=3)],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],
    "fs": [StepSelectEnsemble(outcome='target', top_n=10,
                               methods=['lasso', 'rf_importance', 'mutual_info'],
                               aggregation='voting', min_votes=2)],
    "monotonic": [StepSelectMonotonic(outcome='target', threshold=0.5)]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_production)
print(f"Generated {len(recipes)} recipes")  # 1 recipe
```

### 12.3 Template: Research Exploration

```python title="Illustrative: NameError. NameError: name 'StepStationary' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Research template for comprehensive feature engineering exploration.
Generates many recipes for comparison.
"""
from py_workflowsets import all_combinations

step_options_research = {
    "stationary": [
        None,
        StepStationary(all_numeric_predictors(), test='adf'),
        StepFractionalDiff(all_numeric_predictors(), auto_d=True)
    ],
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
        StepLagAuto(all_numeric_predictors(), outcome='target', method='ccf')
    ],
    "na": [StepNaOmit()],
    "fe": all_combinations([
        StepRolling(all_numeric_predictors(), window=[6, 12],
                    stats=["mean", "std"], closed='left'),
        StepEwm(all_numeric_predictors(), span=5, statistics=["mean"]),
        StepFourier(date_column='date', period=12, K=3)
    ]),
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [
        StepNormalize(all_numeric_predictors()),
        StepRange(all_numeric_predictors(), min_val=0, max_val=1)
    ],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],
    "dr": [
        None,
        StepPls(all_numeric_predictors(), outcome='target', num_comp=5)
    ],
    "fs": [
        StepSelectPermutation(outcome='target', top_n=8, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
        StepSelectShap(outcome='target', top_n=8, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
        StepBoruta(outcome='target', max_iter=50)
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_research)
print(f"Generated {len(recipes)} recipes")  # ~252 recipes
```

### 12.4 Template: Causal Analysis

```python title="Illustrative: NameError. NameError: name 'StepBestLag' is not defined"
"""
Causal analysis template for interpretable forecasting.
Focus on causal feature selection.
"""
step_options_causal = {
    "lag": [StepBestLag(outcome='target', columns=all_numeric_predictors(),
                        max_lag=12, test='ssr_ftest')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "causal": [
        StepSelectPCMCI(outcome='target', tau_max=3, pc_alpha=0.05,
                        method='parcorr'),
        StepSelectVARLiNGAM(outcome='target', lags=2, top_n=8),
        StepSelectGranger(outcome='target', max_lag=5, alpha=0.05)
    ],
    "monotonic": [
        None,
        StepSelectMonotonic(outcome='target', threshold=0.5)
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_causal)
print(f"Generated {len(recipes)} recipes")  # 6 recipes
```

### 12.5 Template: Demand Forecasting (Retail/Supply Chain)

```python
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Demand forecasting template for retail and supply chain.
Handles promotional effects, holidays, and inventory patterns.
"""
from py_recipes import Recipe
from py_recipes.selectors import all_numeric_predictors
from py_recipes.steps import (
    StepLag, StepRolling, StepEwm, StepDate, StepHoliday, StepFourier,
    StepNaOmit, StepNzv, StepNormalize, StepSelectCorr,
    StepSelectPermutation, StepSelectEnsemble
)
from py_workflowsets import generate_recipe_grid
from sklearn.ensemble import GradientBoostingRegressor

step_options_demand = {
    # Lag features for demand patterns
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 7, 14, 28, 365])  # Daily, weekly, monthly, yearly
    ],

    # Handle NaN from lags
    "na": [StepNaOmit()],

    # Date features (day of week, month effects)
    "date": [
        StepDate(column='date', features=['dayofweek', 'month', 'quarter', 'is_weekend'])
    ],

    # Holiday effects
    "holiday": [
        StepHoliday(date_column='date', country='US',
                    holidays=['christmas', 'thanksgiving', 'black_friday',
                              'cyber_monday', 'memorial_day', 'labor_day'])
    ],

    # Seasonality
    "season": [
        [StepFourier(date_column='date', period=7, K=3),    # Weekly
         StepFourier(date_column='date', period=365, K=5)]  # Annual
    ],

    # Rolling demand statistics
    "roll": [
        StepRolling(columns=['sales', 'units'], window=[7, 14, 28],
                    stats=["mean", "std", "min", "max"], closed='left')
    ],

    # Trend smoothing
    "ewm": [
        StepEwm(columns=['sales', 'units'], span=7, statistics=["mean"])
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Feature selection
    "fs": [
        StepSelectEnsemble(outcome='target', top_n=15,
                           methods=['rf_importance', 'mutual_info', 'lasso'],
                           aggregation='voting', min_votes=2)
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_demand)
print(f"Generated {len(recipes)} recipes")  # 1 recipe
```

### 12.6 Template: Energy Load Forecasting

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Energy load forecasting template.
Handles temperature effects, calendar patterns, and peak demand.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepEwm, StepExpanding, StepDate,
    StepHoliday, StepFourier, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectPermutation
)
from py_recipes.steps.timeseries import StepCyclicEncode
from sklearn.ensemble import RandomForestRegressor

step_options_energy = {
    # Load and temperature lags
    "lag": [
        [StepLag(columns=['load'], lags=[1, 2, 24, 48, 168]),  # Hourly: 1h, 2h, 1d, 2d, 1w
         StepLag(columns=['temperature'], lags=[1, 2, 24])]
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Calendar features with cyclic encoding
    "calendar": [
        [StepDate(column='datetime', features=['hour', 'dayofweek', 'month', 'is_weekend']),
         StepCyclicEncode(column='datetime', features=['hour', 'dayofweek', 'month'])]
    ],

    # Holiday effects
    "holiday": [
        StepHoliday(date_column='datetime', country='US')
    ],

    # Multiple seasonality
    "season": [
        [StepFourier(date_column='datetime', period=24, K=5),      # Daily
         StepFourier(date_column='datetime', period=168, K=3),     # Weekly
         StepFourier(date_column='datetime', period=8760, K=5)]    # Annual (365*24)
    ],

    # Rolling statistics
    "roll": [
        StepRolling(columns=['load', 'temperature'], window=[24, 168],
                    stats=["mean", "std", "min", "max"], closed='left')
    ],

    # Expanding for cumulative patterns
    "expand": [
        StepExpanding(columns=['load'], statistics=["mean", "max"],
                      min_periods=24, exclude_current=True)
    ],

    # Temperature interaction features (heating/cooling degree days)
    "ewm": [
        StepEwm(columns=['temperature'], span=24, statistics=["mean"])
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.95)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.80,
                            method='multicollinearity')],

    # Feature selection
    "fs": [
        StepSelectPermutation(outcome='target', top_n=20, cv_type='timeseries',
                              model=RandomForestRegressor(n_estimators=100))
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_energy)
print(f"Generated {len(recipes)} recipes")  # 1 recipe
```

### 12.7 Template: Manufacturing/IoT Sensor Data

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Manufacturing and IoT sensor data template.
Focus on equipment monitoring, predictive maintenance signals.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepEwm, StepExpanding, StepDiff,
    StepCleanAnomalies, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectShap, StepSelectStability
)
from sklearn.ensemble import GradientBoostingRegressor

step_options_manufacturing = {
    # Anomaly cleaning (sensor noise)
    "clean": [
        StepCleanAnomalies(date_column='timestamp', value_columns=['sensor_1', 'sensor_2'],
                           method='stl', decomp='additive')
    ],

    # Sensor lags (high frequency)
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 5, 10, 30, 60])  # Minutes
    ],

    # Differencing for trend removal
    "diff": [
        None,
        StepDiff(all_numeric_predictors(), lag=1)
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Rolling statistics (multiple windows for different patterns)
    "roll": [
        StepRolling(all_numeric_predictors(), window=[5, 15, 30, 60],
                    stats=["mean", "std", "min", "max", "sum"], closed='left')
    ],

    # Exponential smoothing for trend
    "ewm": [
        StepEwm(all_numeric_predictors(), span=10, statistics=["mean", "std"])
    ],

    # Cumulative statistics
    "expand": [
        StepExpanding(all_numeric_predictors(), statistics=["mean", "std", "max"],
                      min_periods=30, exclude_current=True)
    ],

    # Aggressive variance filter (many constant sensors)
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.98)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity (correlated sensors)
    "corr": [StepSelectCorr(outcome='target', threshold=0.75,
                            method='multicollinearity')],

    # Stable feature selection (robust to noise)
    "fs": [
        StepSelectStability(outcome='target', n_bootstrap=20, threshold=0.8),
        StepSelectShap(outcome='target', top_n=15, cv_type='timeseries',
                       model=GradientBoostingRegressor(n_estimators=50))
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_manufacturing)
print(f"Generated {len(recipes)} recipes")  # 4 recipes
```

### 12.8 Template: Macroeconomic Forecasting

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Macroeconomic forecasting template.
Monthly/quarterly data with economic indicators.
"""
from py_recipes.steps import (
    StepLag, StepDiff, StepPctChange, StepStationary, StepRolling,
    StepFourier, StepNaOmit, StepNzv, StepNormalize, StepPls,
    StepSelectCorr, StepSelectPCMCI, StepSelectGranger
)

step_options_macro = {
    # Stationarity (economic series often non-stationary)
    "stationary": [
        StepStationary(all_numeric_predictors(), test='both', max_diff=2)
    ],

    # Percentage changes (growth rates)
    "pct": [
        StepPctChange(all_numeric_predictors(), periods=1)  # Month-over-month
    ],

    # Lags (economic lead-lag relationships)
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])  # Months
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Rolling statistics
    "roll": [
        StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                    stats=["mean", "std"], closed='left')
    ],

    # Seasonality (quarterly/annual patterns)
    "season": [
        None,
        StepFourier(date_column='date', period=12, K=2)  # Annual
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity (economic indicators often correlated)
    "corr": [StepSelectCorr(outcome='target', threshold=0.80,
                            method='multicollinearity')],

    # Dimensionality reduction (many indicators)
    "dr": [
        None,
        StepPls(all_numeric_predictors(), outcome='target', num_comp=5)
    ],

    # Causal selection (economic causality matters)
    "fs": [
        StepSelectPCMCI(outcome='target', tau_max=6, pc_alpha=0.05),
        StepSelectGranger(outcome='target', max_lag=6, alpha=0.05)
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_macro)
print(f"Generated {len(recipes)} recipes")  # 8 recipes
```

### 12.9 Template: Panel/Grouped Time Series

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Panel data template for multiple related time series.
E.g., multiple stores, products, regions.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepEwm, StepFourier, StepNaOmit, StepNzv,
    StepNormalize, StepSelectCorr, StepSelectPermutation
)
from py_workflowsets import WorkflowSet
from py_parsnip.models import linear_reg, rand_forest

step_options_panel = {
    # Group-aware lags
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 7, 14, 28])
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Group-aware rolling
    "roll": [
        StepRolling(all_numeric_predictors(), window=[7, 14, 28],
                    stats=["mean", "std"], closed='left')
    ],

    # EWM for trends
    "ewm": [
        StepEwm(all_numeric_predictors(), span=7, statistics=["mean"])
    ],

    # Seasonality (shared across groups)
    "season": [
        StepFourier(date_column='date', period=7, K=3)
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Feature selection
    "fs": [
        StepSelectPermutation(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_panel)

# For panel data, use nested fitting
wf_set = WorkflowSet.from_cross(
    preprocessors=recipes,
    models=[linear_reg(), rand_forest()]
)

# Fit per group with parallel execution
# nested_results = wf_set.fit_nested(
#     data=panel_data,
#     group_col='store_id',
#     n_jobs=-1
# )

print(f"Generated {len(recipes)} recipes for nested modeling")  # 1 recipe
```

### 12.10 Template: High-Frequency Trading

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
High-frequency trading template.
Tick/minute data with microstructure features.
"""
from py_recipes.steps import (
    StepLag, StepDiff, StepPctChange, StepRolling, StepEwm,
    StepOscillators, StepVolatility, StepNaOmit, StepNzv,
    StepNormalize, StepSelectCorr, StepSelectShap
)
from sklearn.ensemble import GradientBoostingRegressor

step_options_hft = {
    # Returns
    "returns": [
        [StepPctChange(columns=['mid_price'], periods=1),
         StepDiff(columns=['bid', 'ask'], lag=1)]
    ],

    # Very short lags (tick level)
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 5, 10, 20])
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Microstructure features
    "micro": [
        StepRolling(columns=['spread', 'volume', 'trade_count'],
                    window=[5, 10, 20, 50],
                    stats=["mean", "std", "sum"], closed='left')
    ],

    # Fast momentum
    "ewm": [
        StepEwm(columns=['mid_price', 'volume'], span=5, statistics=["mean", "std"])
    ],

    # Technical indicators (fast)
    "tech": [
        StepOscillators(date_col='timestamp', close_col='mid_price',
                        rsi_periods=[5, 10], macd=True, stochastic=False)
    ],

    # Volatility
    "vol": [
        StepVolatility(date_col='timestamp', close_col='mid_price',
                       high_col='high', low_col='low',
                       atr=True, bbands=True, bbands_period=10)
    ],

    # Aggressive variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.99)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.70,
                            method='multicollinearity')],

    # Fast feature selection
    "fs": [
        StepSelectShap(outcome='target', top_n=20, cv_type='timeseries',
                       model=GradientBoostingRegressor(n_estimators=30),
                       shap_samples=50)
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_hft)
print(f"Generated {len(recipes)} recipes")  # 1 recipe
```

### 12.11 Template: Anomaly Detection Pipeline

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Anomaly detection template.
Features for identifying unusual patterns.
"""
from py_recipes.steps import (
    StepLag, StepDiff, StepRolling, StepExpanding, StepEwm,
    StepStationary, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectPermutation
)
from sklearn.ensemble import IsolationForest

step_options_anomaly = {
    # Stationarity (deviations from normal)
    "stationary": [
        StepStationary(all_numeric_predictors(), test='adf', max_diff=1)
    ],

    # Lags for pattern comparison
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 7, 14, 28])
    ],

    # First differences (change detection)
    "diff": [
        StepDiff(all_numeric_predictors(), lag=1)
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Rolling statistics for baseline
    "roll": [
        StepRolling(all_numeric_predictors(), window=[7, 14, 28],
                    stats=["mean", "std", "min", "max", "median"], closed='left')
    ],

    # Expanding for historical baseline
    "expand": [
        StepExpanding(all_numeric_predictors(), statistics=["mean", "std", "min", "max"],
                      min_periods=28, exclude_current=True)
    ],

    # EWM for recent trends
    "ewm": [
        StepEwm(all_numeric_predictors(), span=7, statistics=["mean", "std"])
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize (critical for distance-based anomaly detection)
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Feature selection (for supervised anomaly detection)
    "fs": [
        StepSelectPermutation(outcome='target', top_n=15, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_anomaly)
print(f"Generated {len(recipes)} recipes")  # 1 recipe
```

### 12.12 Template: Multi-Step Ahead Forecasting

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Multi-step ahead forecasting template.
Optimized for recursive or direct multi-horizon prediction.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepEwm, StepFourier, StepStationary,
    StepNaOmit, StepNzv, StepNormalize, StepSelectCorr,
    StepSelectPermutation, StepSelectEnsemble
)
from py_parsnip.models import recursive_reg, linear_reg

step_options_multistep = {
    # Stationarity for stable long-horizon forecasts
    "stationary": [
        None,
        StepStationary(all_numeric_predictors(), test='both', max_diff=1)
    ],

    # Extended lags for multi-step
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12, 24])
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Rolling with larger windows
    "roll": [
        StepRolling(all_numeric_predictors(), window=[6, 12, 24],
                    stats=["mean", "std", "min", "max"], closed='left')
    ],

    # EWM for trend capture
    "ewm": [
        StepEwm(all_numeric_predictors(), span=12, statistics=["mean"])
    ],

    # Strong seasonality features
    "season": [
        [StepFourier(date_column='date', period=12, K=5),
         StepFourier(date_column='date', period=4, K=2)]  # Quarterly
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Robust feature selection
    "fs": [
        StepSelectEnsemble(outcome='target', top_n=12,
                           methods=['lasso', 'rf_importance', 'mutual_info'],
                           aggregation='voting', min_votes=2)
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_multistep)

# Use with recursive model for multi-step forecasting
# wf = Workflow().add_recipe(recipe).add_model(recursive_reg(horizon=12))

print(f"Generated {len(recipes)} recipes")  # 2 recipes
```

### 12.13 Template: Hybrid Model Pipeline

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Hybrid model template combining multiple approaches.
Explores statistical + ML combinations.
"""
from py_recipes.steps import (
    StepLag, StepDiff, StepStationary, StepFractionalDiff,
    StepRolling, StepEwm, StepFourier, StepDeseasonalize, StepNaOmit,
    StepNzv, StepNormalize, StepPls, StepSelectCorr,
    StepSelectPermutation, StepSelectShap, StepSelectEnsemble
)
from py_recipes.steps.timeseries_auto import StepLagAuto
from py_workflowsets import all_combinations

step_options_hybrid = {
    # Stationarity approaches
    "stationary": [
        None,  # Raw for ARIMA-like models
        StepStationary(all_numeric_predictors(), test='adf'),
        StepFractionalDiff(all_numeric_predictors(), auto_d=True),
        StepDeseasonalize(all_numeric_predictors(), period=12, method='stl')
    ],

    # Lag selection approaches
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
        StepLagAuto(all_numeric_predictors(), outcome='target', method='ccf', max_lag=12)
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Feature engineering combinations
    "fe": all_combinations([
        StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                    stats=["mean", "std"], closed='left'),
        StepEwm(all_numeric_predictors(), span=6, statistics=["mean"]),
        StepFourier(date_column='date', period=12, K=3)
    ]),

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Dimensionality reduction
    "dr": [
        None,
        StepPls(all_numeric_predictors(), outcome='target', num_comp=5)
    ],

    # Feature selection approaches
    "fs": [
        StepSelectPermutation(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
        StepSelectShap(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
        StepSelectEnsemble(outcome='target', top_n=10,
                           methods=['lasso', 'rf_importance'],
                           aggregation='voting')
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_hybrid)
print(f"Generated {len(recipes)} recipes")  # 4 × 2 × 1 × 7 × 1 × 1 × 1 × 2 × 3 = 336 recipes

# Combine with multiple model types
from py_parsnip.models import linear_reg, rand_forest, boost_tree, arima_reg

# wf_set = WorkflowSet.from_cross(
#     preprocessors=recipes,
#     models=[linear_reg(), rand_forest(), boost_tree(), arima_reg()]
# )
```

### 12.14 Template: SHAP-Optimized Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
SHAP-optimized template for maximum interpretability.
Focus on SHAP-based feature selection and validation.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepFourier, StepNaOmit, StepNzv,
    StepNormalize, StepSelectCorr, StepSelectShap, StepSelectMonotonic
)
from sklearn.ensemble import GradientBoostingRegressor

step_options_shap = {
    # Standard feature engineering
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Rolling features
    "roll": [
        StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                    stats=["mean", "std"], closed='left')
    ],

    # Seasonality
    "season": [
        StepFourier(date_column='date', period=12, K=3)
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity (more aggressive for SHAP interpretability)
    "corr": [StepSelectCorr(outcome='target', threshold=0.75,
                            method='multicollinearity')],

    # SHAP selection with different configurations
    "fs": [
        # Standard SHAP
        StepSelectShap(outcome='target', top_n=8, cv_type='timeseries',
                       model=GradientBoostingRegressor(n_estimators=50, max_depth=4),
                       shap_samples=100, random_state=42),

        # SHAP with more features
        StepSelectShap(outcome='target', top_n=12, cv_type='timeseries',
                       model=GradientBoostingRegressor(n_estimators=100, max_depth=5),
                       shap_samples=200, random_state=42),

        # SHAP with fewer features (sparse)
        StepSelectShap(outcome='target', top_n=5, cv_type='timeseries',
                       model=GradientBoostingRegressor(n_estimators=50, max_depth=3),
                       shap_samples=100, random_state=42)
    ],

    # Ensure monotonic relationships for interpretability
    "monotonic": [
        None,
        StepSelectMonotonic(outcome='target', threshold=0.4, direction='any')
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_shap)
print(f"Generated {len(recipes)} recipes")  # 6 recipes
```

### 12.15 Template: Genetic Algorithm with Constraints

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Genetic algorithm template with business constraints.
For regulated industries or specific model requirements.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepFourier, StepNaOmit, StepNzv,
    StepNormalize, StepSelectCorr, StepSelectGeneticAlgorithm
)
from py_parsnip.models import linear_reg

step_options_ga = {
    # Feature engineering
    "fe": [
        [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12]),
         StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                     stats=["mean", "std"], closed='left'),
         StepFourier(date_column='date', period=12, K=3)]
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Initial multicollinearity filter
    "corr": [StepSelectCorr(outcome='target', threshold=0.90,
                            method='multicollinearity')],

    # GA with different constraint configurations
    "ga": [
        # Conservative: strict constraints
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            metric='rmse',
            maximize=False,
            top_n=6,
            constraints={
                'p_value': {'max': 0.05, 'method': 'bonferroni'},
                'vif': {'max': 5.0, 'exclude_if_exceeded': True},
                'coef_stability': {'min': 0.7, 'method': 'correlation'}
            },
            cv_type='blocked',
            cv_gap=2,
            cv_folds=5,
            population_size=50,
            generations=100,
            n_ensemble=3,
            ensemble_strategy='voting',
            cache_fitness=True,
            n_jobs=-1,
            random_state=42
        ),

        # Moderate: balanced constraints
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            metric='rmse',
            maximize=False,
            top_n=8,
            constraints={
                'p_value': {'max': 0.10, 'method': 'fdr_bh'},
                'vif': {'max': 10.0, 'exclude_if_exceeded': True}
            },
            cv_type='blocked',
            cv_folds=5,
            population_size=40,
            generations=80,
            n_ensemble=1,
            cache_fitness=True,
            n_jobs=-1,
            random_state=42
        ),

        # Multi-objective: Pareto frontier
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            use_nsga2=True,
            nsga2_objectives=['performance', 'sparsity', 'stability'],
            nsga2_selection_method='knee_point',
            min_features=4,
            max_features=10,
            constraints={
                'vif': {'max': 10.0}
            },
            cv_type='blocked',
            cv_folds=5,
            population_size=60,
            generations=100,
            n_jobs=-1,
            random_state=42
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_ga)
print(f"Generated {len(recipes)} recipes")  # 3 recipes
```

### 12.16 Template: Minimal Features (Sparse Models)

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Minimal features template for sparse, interpretable models.
Focus on the most important 3-5 features only.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepBoruta, StepRfe, StepPvalue
)

step_options_sparse = {
    # Conservative feature engineering
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 3, 6])  # Fewer lags
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Minimal rolling
    "roll": [
        StepRolling(all_numeric_predictors(), window=[6],
                    stats=["mean"], closed='left')
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Aggressive multicollinearity removal
    "corr": [StepSelectCorr(outcome='target', threshold=0.70,
                            method='multicollinearity')],

    # Sparse feature selection
    "fs": [
        # RFE to exactly N features
        StepRfe(outcome='target', n_features=5, step=1),

        # Boruta (all-relevant, but typically sparse)
        StepBoruta(outcome='target', max_iter=50, alpha=0.01),

        # P-value threshold
        StepPvalue(outcome='target', threshold=0.01)
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_sparse)
print(f"Generated {len(recipes)} recipes")  # 3 recipes
```

### 12.17 Template: Weather/Climate Forecasting

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Weather and climate forecasting template.
Handles atmospheric variables, spatial patterns.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepEwm, StepExpanding, StepDate,
    StepFourier, StepDeseasonalize, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectPermutation
)
from py_recipes.steps.timeseries import StepCyclicEncode

step_options_weather = {
    # Lag atmospheric variables
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12, 24])  # Hours
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Calendar with cyclic encoding
    "calendar": [
        [StepDate(column='datetime', features=['hour', 'month', 'dayofyear']),
         StepCyclicEncode(column='datetime', features=['hour', 'month', 'dayofyear'])]
    ],

    # Strong seasonality
    "season": [
        [StepFourier(date_column='datetime', period=24, K=6),     # Daily
         StepFourier(date_column='datetime', period=8760, K=10)]  # Annual
    ],

    # Optional deseasonalization
    "deseason": [
        None,
        StepDeseasonalize(all_numeric_predictors(), period=24, method='stl')
    ],

    # Rolling statistics
    "roll": [
        StepRolling(all_numeric_predictors(), window=[6, 12, 24, 48],
                    stats=["mean", "std", "min", "max"], closed='left')
    ],

    # EWM for smoothing
    "ewm": [
        StepEwm(all_numeric_predictors(), span=6, statistics=["mean"])
    ],

    # Expanding for climatological baseline
    "expand": [
        StepExpanding(all_numeric_predictors(), statistics=["mean", "std"],
                      min_periods=168, exclude_current=True)  # 1 week minimum
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.95)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Feature selection
    "fs": [
        StepSelectPermutation(outcome='target', top_n=20, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_weather)
print(f"Generated {len(recipes)} recipes")  # 2 recipes
```

### 12.18 Template: Healthcare Time Series

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Healthcare time series template.
Patient monitoring, clinical outcomes, epidemiological data.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepExpanding, StepDiff, StepCleanAnomalies,
    StepDate, StepNaOmit, StepNzv, StepNormalize, StepSelectCorr,
    StepSelectStability, StepSelectMonotonic
)

step_options_healthcare = {
    # Clean anomalies (sensor errors, data entry errors)
    "clean": [
        None,
        StepCleanAnomalies(date_column='datetime', value_columns=all_numeric_predictors(),
                           method='stl', decomp='additive')
    ],

    # Lags for clinical patterns
    "lag": [
        StepLag(all_numeric_predictors(), lags=[1, 2, 6, 12, 24])  # Hours
    ],

    # Handle NaN
    "na": [StepNaOmit()],

    # Date features
    "date": [
        StepDate(column='datetime', features=['hour', 'dayofweek', 'is_weekend'])
    ],

    # Rolling vitals statistics
    "roll": [
        StepRolling(all_numeric_predictors(), window=[4, 8, 24],
                    stats=["mean", "std", "min", "max"], closed='left')
    ],

    # Expanding for baseline
    "expand": [
        StepExpanding(all_numeric_predictors(), statistics=["mean", "std"],
                      min_periods=24, exclude_current=True)
    ],

    # Trend detection
    "diff": [
        None,
        StepDiff(all_numeric_predictors(), lag=1)
    ],

    # Variance filter
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],

    # Normalize
    "std": [StepNormalize(all_numeric_predictors())],

    # Multicollinearity
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Stable feature selection (clinical interpretability)
    "fs": [
        StepSelectStability(outcome='target', n_bootstrap=20, threshold=0.8)
    ],

    # Ensure monotonic (clinical interpretability)
    "monotonic": [
        StepSelectMonotonic(outcome='target', threshold=0.5, direction='any')
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_healthcare)
print(f"Generated {len(recipes)} recipes")  # 4 recipes
```

---

## 13. Time Series Feature Selection Deep Dive

This section provides specialized configurations focusing specifically on feature selection
strategies for time series forecasting. Each template emphasizes different selection philosophies
and trade-offs.

### 13.1 Template: LOFO (Leave-One-Feature-Out) Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
LOFO selection template.
Evaluates feature importance by measuring performance drop when each feature is removed.
Best for: Small-medium feature sets, understanding individual feature contributions.

New in v1.0: embargo parameter drops N rows at fold boundaries to prevent autocorrelation
leakage. feature_groups evaluates correlated feature clusters jointly.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectLofo
)

step_options_lofo = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # LOFO selection variants
    "fs": [
        # Basic LOFO with time series CV
        StepSelectLofo(
            outcome='target',
            cv_type='timeseries',
            cv_folds=5,
            top_n=10,
        ),

        # LOFO with embargo (prevents autocorrelation leakage across fold boundary)
        StepSelectLofo(
            outcome='target',
            cv_type='timeseries',
            cv_folds=5,
            embargo=5,      # drop 5 rows at each fold boundary
            top_n=10,
        ),

        # LOFO with feature groups (evaluate correlated clusters jointly)
        StepSelectLofo(
            outcome='target',
            cv_type='timeseries',
            cv_folds=5,
            embargo=5,
            feature_groups={
                'price_cluster': ['price', 'discount', 'margin'],
                'demand_signals': ['volume', 'orders'],
            },
            top_n=5,
        ),

        # LOFO with threshold (keep features above importance threshold)
        StepSelectLofo(
            outcome='target',
            cv_type='timeseries',
            threshold=0.01,  # 1% performance drop threshold
            embargo=3,
            top_n=None       # use threshold instead of top_n
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_lofo)
print(f"Generated {len(recipes)} recipes")  # 4 recipes
```

### 13.2 Template: Stability Selection with Bootstrap

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Stability selection template.
Uses bootstrap sampling to identify consistently important features.
Best for: Noisy data, robust feature sets, production models.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectStability
)

step_options_stability = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Stability selection variants
    "fs": [
        # Conservative: high threshold (very stable features only)
        StepSelectStability(
            outcome='target',
            n_bootstrap=30,
            threshold=0.9,  # Selected in 90%+ of bootstrap samples
            sample_fraction=0.7,
            
            random_state=42
        ),

        # Moderate: balanced threshold
        StepSelectStability(
            outcome='target',
            n_bootstrap=20,
            threshold=0.7,  # Selected in 70%+ of bootstrap samples
            sample_fraction=0.8,
            
            random_state=42
        ),

        # Liberal: lower threshold (more features)
        StepSelectStability(
            outcome='target',
            n_bootstrap=20,
            threshold=0.5,  # Selected in 50%+ of bootstrap samples
            sample_fraction=0.8,
            
              # Maximum features
            random_state=42
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_stability)
print(f"Generated {len(recipes)} recipes")  # 3 recipes
```

### 13.3 Template: Boruta All-Relevant Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Boruta all-relevant selection template.
Identifies ALL features that are relevant, not just top-N.
Best for: Understanding full feature set, when you don't know how many features to keep.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepBoruta, StepSelectConsensusBoruta
)

step_options_boruta = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Boruta variants
    "fs": [
        # Standard Boruta (strict)
        StepBoruta(
            outcome='target',
            max_iter=100,
            perc=100,  # Use max shadow feature as threshold
            alpha=0.05,  # 5% significance
            random_state=42
        ),

        # Lenient Boruta (includes tentative features)
        StepBoruta(
            outcome='target',
            max_iter=100,
            perc=90,  # Lower percentile
            alpha=0.10,  # 10% significance
            
            random_state=42
        ),

        # Consensus Boruta (multiple runs for stability)
        StepSelectConsensusBoruta(
            outcome='target',
            n_runs=10,
            consensus_threshold=0.7,  # Selected in 70%+ of runs
            sample_fraction=0.8,
            max_iter=50,
            random_state=42
        ),

        # Fast Boruta (fewer iterations)
        StepBoruta(
            outcome='target',
            max_iter=50,
            perc=100,
            alpha=0.05,
            random_state=42
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_boruta)
print(f"Generated {len(recipes)} recipes")  # 4 recipes
```

### 13.4 Template: Two-Stage Screening Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
"""
Two-stage screening template.
First stage: fast filter to reduce dimensionality.
Second stage: refined selection on remaining features.
Best for: High-dimensional data (100+ features), computational efficiency.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectScreening
)

step_options_screening = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],

    # Two-stage screening variants
    "fs": [
        # Correlation screening → Lasso refinement
        StepSelectScreening(
            outcome='target',
            screening_method='correlation',
            screening_top_n=50,
            refined_method='lasso',
            refined_top_n=10
        ),

        # Mutual info screening → RF importance refinement
        StepSelectScreening(
            outcome='target',
            screening_method='mutual_info',
            screening_top_n=50,
            refined_method='rf_importance',
            refined_top_n=10
        ),

        # Variance screening → Boruta refinement
        StepSelectScreening(
            outcome='target',
            screening_method='variance',
            screening_top_n=100,
            refined_method='boruta',
            refined_top_n=15
        ),

        # ANOVA screening → RFE refinement
        StepSelectScreening(
            outcome='target',
            screening_method='anova',
            screening_top_n=50,
            refined_method='rfe',
            refined_top_n=8
        ),

        # Correlation screening → Stability refinement
        StepSelectScreening(
            outcome='target',
            screening_method='correlation',
            screening_top_n=40,
            refined_method='stability',
            refined_top_n=10,
            refined_threshold=0.7
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_screening)
print(f"Generated {len(recipes)} recipes")  # 5 recipes
```

### 13.5 Template: Multi-Method Ensemble Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Multi-method ensemble selection template.
Combines multiple selection methods via voting or aggregation.
Best for: Maximum robustness, production systems, reducing method-specific bias.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepFourier, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectEnsemble
)

step_options_ensemble_fs = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "season": [StepFourier(date_column='date', period=12, K=3)],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Ensemble selection variants
    "fs": [
        # Voting: majority vote across methods
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'mutual_info', 'correlation'],
            aggregation='voting',
            min_votes=2,  # At least 2 methods must agree
            top_n=10
        ),

        # Strict voting: unanimous agreement
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'mutual_info'],
            aggregation='voting',
            min_votes=3,  # All methods must agree
            top_n=None  # Keep all unanimous features
        ),

        # Borda count: rank aggregation
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'permutation', 'shap'],
            aggregation='borda',
            top_n=10
        ),

        # Rank sum: weighted by rank
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'mutual_info', 'correlation'],
            aggregation='rank_sum',
            top_n=12
        ),

        # Intersection: only features selected by ALL methods
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'boruta'],
            aggregation='intersection',
            top_n=None
        ),

        # Union: features selected by ANY method
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance'],
            aggregation='union',
            top_n=15  # Cap at 15
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_ensemble_fs)
print(f"Generated {len(recipes)} recipes")  # 6 recipes
```

### 13.6 Template: Meta-Aggregator Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Meta-aggregator selection template.
Combines heterogeneous pre-configured selection steps.
Best for: Custom selection pipelines, combining different step types.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectAggregator, StepSelectPermutation,
    StepSelectShap, StepSelectStability, StepSelectPCMCI
)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

step_options_aggregator = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Meta-aggregator variants
    "fs": [
        # Predictive methods intersection
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectPermutation(outcome='target', top_n=15,
                                      cv_type='timeseries',
                                      model=RandomForestRegressor(n_estimators=50)),
                StepSelectShap(outcome='target', top_n=15,
                               cv_type='timeseries',
                               model=GradientBoostingRegressor(n_estimators=50))
            ],
            aggregation='intersection',
            min_votes=2
        ),

        # Predictive + Stability union
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectPermutation(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
                StepSelectStability(outcome='target', n_bootstrap=15, threshold=0.7)
            ],
            aggregation='union',
            top_n=12
        ),

        # Predictive + Causal voting
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectPermutation(outcome='target', top_n=12, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
                StepSelectPCMCI(outcome='target', tau_max=3, pc_alpha=0.05)
            ],
            aggregation='voting',
            min_votes=1,
            top_n=10
        ),

        # Weighted aggregation (SHAP weighted higher)
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectShap(outcome='target', top_n=15, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
                StepSelectPermutation(outcome='target', top_n=15, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
                StepSelectStability(outcome='target', n_bootstrap=10, threshold=0.6)
            ],
            aggregation='weighted',
            weights=[2.0, 1.0, 1.0],  # SHAP counts double
            top_n=10
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_aggregator)
print(f"Generated {len(recipes)} recipes")  # 4 recipes
```

### 13.7 Template: Causal PCMCI Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
PCMCI causal discovery selection template.
Uses PC algorithm with Momentary Conditional Independence for causal feature selection.
Best for: Causal inference, understanding true drivers, regulatory requirements.
"""
from py_recipes.steps import (
    StepLag, StepStationary, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectPCMCI
)

step_options_pcmci = {
    # Stationarity (important for causal discovery)
    "stationary": [
        None,
        StepStationary(all_numeric_predictors(), test='adf', max_diff=1)
    ],

    # Lags
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6])],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # PCMCI variants
    "fs": [
        # Linear partial correlation (fast, assumes linearity)
        StepSelectPCMCI(
            outcome='target',
            tau_max=3,
            pc_alpha=0.05,
            method='parcorr',
            return_all_significant=False
        ),

        # Gaussian Process Distance Correlation (non-linear)
        StepSelectPCMCI(
            outcome='target',
            tau_max=3,
            pc_alpha=0.05,
            method='gpdc',
            return_all_significant=True
        ),

        # CMI with k-NN (information-theoretic, non-linear)
        StepSelectPCMCI(
            outcome='target',
            tau_max=3,
            pc_alpha=0.05,
            method='cmi_knn',
            
            return_all_significant=True
        ),

        # Conservative PCMCI (lower alpha)
        StepSelectPCMCI(
            outcome='target',
            tau_max=5,
            pc_alpha=0.01,
            method='parcorr',
            min_effect_size=0.1,
            return_all_significant=True
        ),

        # PCMCI with effect size filter
        StepSelectPCMCI(
            outcome='target',
            tau_max=3,
            pc_alpha=0.05,
            method='parcorr',
            min_effect_size=0.15,  # Only strong effects
            return_all_significant=True
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_pcmci)
print(f"Generated {len(recipes)} recipes")  # 10 recipes
```

### 13.8 Template: VARLiNGAM Causal Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
VARLiNGAM causal discovery selection template.
Uses VAR + Linear Non-Gaussian Acyclic Model for causal ordering.
Best for: Understanding causal structure, time series with non-Gaussian errors.
"""
from py_recipes.steps import (
    StepLag, StepStationary, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectVARLiNGAM
)

step_options_varlingam = {
    # Stationarity
    "stationary": [
        StepStationary(all_numeric_predictors(), test='both', max_diff=1)
    ],

    # Minimal lags (VARLiNGAM handles lags internally)
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2])],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # VARLiNGAM variants
    "fs": [
        # Standard VARLiNGAM
        StepSelectVARLiNGAM(
            outcome='target',
            lags=1,
            top_n=10,
            prune=True,
            threshold=0.1
        ),

        # Higher lag order
        StepSelectVARLiNGAM(
            outcome='target',
            lags=2,
            top_n=10,
            prune=True,
            threshold=0.1
        ),

        # Stricter pruning
        StepSelectVARLiNGAM(
            outcome='target',
            lags=1,
            top_n=8,
            prune=True,
            threshold=0.2  # Higher threshold
        ),

        # No pruning (all causal features)
        StepSelectVARLiNGAM(
            outcome='target',
            lags=1,
            top_n=15,
            prune=False
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_varlingam)
print(f"Generated {len(recipes)} recipes")  # 4 recipes
```

### 13.9 Template: Granger Causality Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Granger causality selection template.
Classical statistical test for predictive causality.
Best for: Traditional econometric analysis, well-understood method.
"""
from py_recipes.steps import (
    StepLag, StepStationary, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectGranger
)

step_options_granger = {
    # Stationarity (Granger requires stationary series)
    "stationary": [
        StepStationary(all_numeric_predictors(), test='both', max_diff=2)
    ],

    # Lags
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3])],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Granger variants
    "fs": [
        # Standard Granger
        StepSelectGranger(
            outcome='target',
            max_lag=6,
            alpha=0.05
        ),

        # Conservative Granger
        StepSelectGranger(
            outcome='target',
            max_lag=6,
            alpha=0.01  # Stricter significance
        ),

        # Bidirectional Granger (check both directions)
        StepSelectGranger(
            outcome='target',
            max_lag=6,
            alpha=0.05,
            bidirectional=True
        ),

        # Instantaneous Granger (contemporaneous effects)
        StepSelectGranger(
            outcome='target',
            max_lag=6,
            alpha=0.05,
            test_instantaneous=True
        ),

        # Long-lag Granger
        StepSelectGranger(
            outcome='target',
            max_lag=12,
            alpha=0.05
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_granger)
print(f"Generated {len(recipes)} recipes")  # 5 recipes
```

### 13.10 Template: RFE (Recursive Feature Elimination)

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
RFE selection template.
Recursively removes least important features.
Best for: Precise feature count control, understanding feature ranking.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepRfe
)
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

step_options_rfe = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # RFE variants
    "fs": [
        # RFE with Ridge (stable coefficients)
        StepRfe(
            outcome='target',
            estimator=Ridge(alpha=1.0),
            n_features=8,
            step=1
        ),

        # RFE with Lasso (sparse)
        StepRfe(
            outcome='target',
            estimator=Lasso(alpha=0.01),
            n_features=6,
            step=1
        ),

        # RFE with Random Forest
        StepRfe(
            outcome='target',
            estimator=RandomForestRegressor(n_estimators=50, random_state=42),
            n_features=10,
            step=2  # Remove 2 at a time (faster)
        ),

        # RFE with Gradient Boosting
        StepRfe(
            outcome='target',
            estimator=GradientBoostingRegressor(n_estimators=50, random_state=42),
            n_features=10,
            step=2
        ),

        # RFE with cross-validation (RFECV)
        StepRfe(
            outcome='target',
            estimator=Ridge(alpha=1.0),
            n_features=None,  # Auto-select via CV
            
            
            step=1
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_rfe)
print(f"Generated {len(recipes)} recipes")  # 5 recipes
```

### 13.11 Template: Permutation Importance Variants

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Permutation importance selection template.
Model-agnostic importance via feature shuffling.
Best for: Any model type, understanding prediction contribution.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepFourier, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectPermutation
)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

step_options_permutation = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "season": [StepFourier(date_column='date', period=12, K=3)],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Permutation variants
    "fs": [
        # Random Forest + time series CV
        StepSelectPermutation(
            outcome='target',
            model=RandomForestRegressor(n_estimators=100, random_state=42),
            top_n=10,
            cv_type='timeseries',
            n_repeats=5,
            random_state=42
        ),

        # Gradient Boosting + time series CV
        StepSelectPermutation(
            outcome='target',
            model=GradientBoostingRegressor(n_estimators=100, random_state=42),
            top_n=10,
            cv_type='timeseries',
            n_repeats=5,
            random_state=42
        ),

        # Ridge + more repeats (stable)
        StepSelectPermutation(
            outcome='target',
            model=Ridge(alpha=1.0),
            top_n=10,
            cv_type='timeseries',
            n_repeats=10,
            random_state=42
        ),

        # Blocked CV (for autocorrelated data)
        StepSelectPermutation(
            outcome='target',
            model=RandomForestRegressor(n_estimators=50, random_state=42),
            top_n=10,
            cv_type='blocked',
            cv_gap=2,
            n_repeats=5,
            random_state=42
        ),

        # Sparse selection
        StepSelectPermutation(
            outcome='target',
            model=RandomForestRegressor(n_estimators=50, random_state=42),
            top_n=5,  # Very few features
            cv_type='timeseries',
            n_repeats=10,
            random_state=42
        ),

        # Threshold-based (not top-N)
        StepSelectPermutation(
            outcome='target',
            model=RandomForestRegressor(n_estimators=50, random_state=42),
            threshold=0.01,  # 1% importance threshold
            top_n=None,
            cv_type='timeseries',
            n_repeats=5,
            random_state=42
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_permutation)
print(f"Generated {len(recipes)} recipes")  # 6 recipes
```

### 13.12 Template: SHAP Selection Variants

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
SHAP selection template.
Uses SHAP values for model-agnostic feature importance.
Best for: Interpretability, understanding feature contributions, tree models.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepFourier, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectShap
)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

step_options_shap_variants = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "season": [StepFourier(date_column='date', period=12, K=3)],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # SHAP variants
    "fs": [
        # Gradient Boosting SHAP (TreeExplainer, fast)
        StepSelectShap(
            outcome='target',
            model=GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
            top_n=10,
            cv_type='timeseries',
            shap_samples=100,
            random_state=42
        ),

        # XGBoost SHAP
        StepSelectShap(
            outcome='target',
            model=XGBRegressor(n_estimators=100, max_depth=5, random_state=42),
            top_n=10,
            cv_type='timeseries',
            shap_samples=100,
            random_state=42
        ),

        # LightGBM SHAP (fast)
        StepSelectShap(
            outcome='target',
            model=LGBMRegressor(n_estimators=100, max_depth=5, random_state=42),
            top_n=10,
            cv_type='timeseries',
            shap_samples=100,
            random_state=42
        ),

        # Random Forest SHAP
        StepSelectShap(
            outcome='target',
            model=RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            top_n=10,
            cv_type='timeseries',
            shap_samples=100,
            random_state=42
        ),

        # High-quality SHAP (more samples)
        StepSelectShap(
            outcome='target',
            model=GradientBoostingRegressor(n_estimators=150, max_depth=6, random_state=42),
            top_n=12,
            cv_type='timeseries',
            shap_samples=200,
            random_state=42
        ),

        # Sparse SHAP
        StepSelectShap(
            outcome='target',
            model=GradientBoostingRegressor(n_estimators=50, max_depth=4, random_state=42),
            top_n=5,
            cv_type='timeseries',
            shap_samples=100,
            random_state=42
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_shap_variants)
print(f"Generated {len(recipes)} recipes")  # 6 recipes
```

### 13.13 Template: Filter Method Comparison

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Filter method comparison template.
Fast, model-free selection methods.
Best for: Large datasets, quick prototyping, baseline selection.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepFilterAnova, StepFilterMutualInfo,
    StepFilterRfImportance, StepPvalue
)

step_options_filter = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],

    # Filter method variants
    "fs": [
        # Correlation with outcome
        StepSelectCorr(
            outcome='target',
            threshold=None,
            method='outcome'
        ),

        # ANOVA F-test
        StepFilterAnova(
            outcome='target',
            top_n=10,
            use_pvalue=False
        ),

        # ANOVA with p-value threshold
        StepFilterAnova(
            outcome='target',
            top_n=None,
            use_pvalue=True,
            threshold=0.05
        ),

        # Mutual Information
        StepFilterMutualInfo(
            outcome='target',
            top_n=10,
            n_neighbors=5
        ),

        # RF-based importance (fast filter)
        StepFilterRfImportance(
            outcome='target',
            top_n=10,
            trees=50
        ),

        # P-value threshold
        StepPvalue(
            outcome='target',
            threshold=0.05
        ),

        # Conservative P-value
        StepPvalue(
            outcome='target',
            threshold=0.01
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_filter)
print(f"Generated {len(recipes)} recipes")  # 7 recipes
```

### 13.14 Template: Regime-Aware Feature Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Regime-aware selection template.
Adapts feature selection to different market/data regimes.
Best for: Non-stationary data, structural breaks, changing relationships.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectRegimeAware
)

step_options_regime_fs = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Regime-aware variants
    "fs": [
        # HMM-based regimes
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=2,
            regime_method='hmm',
            selection_method='rf_importance',
            top_n_per_regime=10
        ),

        # Volatility-based regimes
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=2,
            regime_method='volatility',
            selection_method='lasso',
            top_n_per_regime=10
        ),

        # K-means clustering regimes
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=3,
            regime_method='kmeans',
            selection_method='rf_importance',
            top_n_per_regime=10
        ),

        # Trend-based regimes (bull/bear/sideways)
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=3,
            regime_method='trend',
            selection_method='correlation',
            top_n_per_regime=10
        ),

        # Two regimes with Lasso
        StepSelectRegimeAware(
            outcome='target',
            n_regimes=2,
            regime_method='hmm',
            selection_method='lasso',
            top_n_per_regime=8
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_regime_fs)
print(f"Generated {len(recipes)} recipes")  # 5 recipes
```

### 13.15 Template: Monotonic Feature Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Monotonic feature selection template.
Ensures selected features have monotonic relationship with target.
Best for: Interpretability, regulatory compliance, economic intuition.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectMonotonic, StepSelectPermutation
)

step_options_monotonic = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Monotonic selection variants
    "fs": [
        # Any direction monotonic (strict threshold)
        StepSelectMonotonic(
            outcome='target',
            threshold=0.7,
            direction='any',
            top_n=10
        ),

        # Any direction monotonic (moderate threshold)
        StepSelectMonotonic(
            outcome='target',
            threshold=0.5,
            direction='any',
            top_n=12
        ),

        # Positive monotonic only
        StepSelectMonotonic(
            outcome='target',
            threshold=0.5,
            direction='positive',
            top_n=10
        ),

        # Negative monotonic only
        StepSelectMonotonic(
            outcome='target',
            threshold=0.5,
            direction='negative',
            top_n=10
        ),

        # Monotonic as post-filter after permutation
        [StepSelectPermutation(outcome='target', top_n=15, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
         StepSelectMonotonic(outcome='target', threshold=0.4, direction='any')]
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_monotonic)
print(f"Generated {len(recipes)} recipes")  # 5 recipes
```

### 13.16 Template: Combined Predictive + Causal Selection

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Combined predictive and causal selection template.
Balances predictive power with causal validity.
Best for: Actionable insights, policy decisions, understanding AND prediction.
"""
from py_recipes.steps import (
    StepLag, StepStationary, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectPermutation, StepSelectShap,
    StepSelectPCMCI, StepSelectGranger, StepSelectAggregator
)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

step_options_combined = {
    # Stationarity for causal methods
    "stationary": [
        None,
        StepStationary(all_numeric_predictors(), test='adf', max_diff=1)
    ],

    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],

    # Combined selection strategies
    "fs": [
        # Intersection: only features that are BOTH predictive AND causal
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectPermutation(outcome='target', top_n=15, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
                StepSelectPCMCI(outcome='target', tau_max=3, pc_alpha=0.05)
            ],
            aggregation='intersection'
        ),

        # Union: features that are predictive OR causal
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectShap(outcome='target', top_n=10, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0)),
                StepSelectGranger(outcome='target', max_lag=6, alpha=0.05)
            ],
            aggregation='union',
            top_n=12
        ),

        # Weighted: causal features weighted higher
        StepSelectAggregator(
            outcome='target',
            steps=[
                StepSelectPCMCI(outcome='target', tau_max=3, pc_alpha=0.05),
                StepSelectPermutation(outcome='target', top_n=12, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))
            ],
            aggregation='weighted',
            weights=[2.0, 1.0],  # Causal counts double
            top_n=10
        ),

        # Causal first, then predictive filter
        [StepSelectPCMCI(outcome='target', tau_max=3, pc_alpha=0.10),  # Liberal causal
         StepSelectPermutation(outcome='target', top_n=8, cv_type='timeseries', model=RandomForestRegressor(n_estimators=10, random_state=0))]  # Predictive refinement
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_combined)
print(f"Generated {len(recipes)} recipes")  # 8 recipes
```

### 13.17 Template: Feature Selection for Different Horizons

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Horizon-specific feature selection template.
Different features for different forecast horizons.
Best for: Multi-horizon forecasting, understanding temporal decay of importance.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepFourier, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectPermutation, StepSelectEnsemble
)
from sklearn.ensemble import RandomForestRegressor

# Short horizon (1-3 steps)
step_options_short_horizon = {
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3])],  # Recent lags
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],
    "fs": [
        StepSelectPermutation(
            outcome='target',
            model=RandomForestRegressor(n_estimators=50),
            top_n=8,
            cv_type='timeseries'
        )
    ]
}

# Medium horizon (4-12 steps)
step_options_medium_horizon = {
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[6, 12],
                         stats=["mean", "std"], closed='left')],
    "season": [StepFourier(date_column='date', period=12, K=3)],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.85,
                            method='multicollinearity')],
    "fs": [
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'mutual_info'],
            aggregation='voting',
            min_votes=2,
            top_n=10
        )
    ]
}

# Long horizon (13+ steps)
step_options_long_horizon = {
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 6, 12, 24])],
    "roll": [StepRolling(all_numeric_predictors(), window=[12, 24],
                         stats=["mean", "std"], closed='left')],
    "season": [
        [StepFourier(date_column='date', period=12, K=5),
         StepFourier(date_column='date', period=4, K=2)]
    ],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.80,
                            method='multicollinearity')],
    "fs": [
        # Stability matters more for long horizons
        StepSelectEnsemble(
            outcome='target',
            methods=['lasso', 'rf_importance', 'correlation'],
            aggregation='intersection',  # Very stable features
            top_n=None
        )
    ]
}

print("Short horizon recipes:", len(generate_recipe_grid(formula=["target ~ ."],
                                                          step_options=step_options_short_horizon)))
print("Medium horizon recipes:", len(generate_recipe_grid(formula=["target ~ ."],
                                                           step_options=step_options_medium_horizon)))
print("Long horizon recipes:", len(generate_recipe_grid(formula=["target ~ ."],
                                                         step_options=step_options_long_horizon)))
```

### 13.18 Template: Feature Selection with Constraints

```python title="Illustrative: NameError. NameError: name 'all_numeric_predictors' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
"""
Constrained feature selection template.
Uses genetic algorithm with VIF, p-value, and stability constraints.
Best for: Regulated industries, when specific model requirements exist.
"""
from py_recipes.steps import (
    StepLag, StepRolling, StepNaOmit, StepNzv, StepNormalize,
    StepSelectCorr, StepSelectGeneticAlgorithm
)
from py_parsnip.models import linear_reg

step_options_constrained = {
    # Standard feature engineering
    "lag": [StepLag(all_numeric_predictors(), lags=[1, 2, 3, 6, 12])],
    "roll": [StepRolling(all_numeric_predictors(), window=[3, 6, 12],
                         stats=["mean", "std"], closed='left')],
    "na": [StepNaOmit()],
    "var": [StepNzv(all_numeric_predictors(), unique_cut=0.9)],
    "std": [StepNormalize(all_numeric_predictors())],
    "corr": [StepSelectCorr(outcome='target', threshold=0.90,
                            method='multicollinearity')],

    # Constrained selection variants
    "fs": [
        # VIF constraint only
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            metric='rmse',
            top_n=8,
            constraints={
                'vif': {'max': 5.0, 'exclude_if_exceeded': True}
            },
            cv_type='timeseries',
            cv_folds=5,
            population_size=40,
            generations=60,
            n_jobs=-1,
            random_state=42
        ),

        # P-value constraint only
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            metric='rmse',
            top_n=8,
            constraints={
                'p_value': {'max': 0.05, 'method': 'bonferroni'}
            },
            cv_type='timeseries',
            cv_folds=5,
            population_size=40,
            generations=60,
            n_jobs=-1,
            random_state=42
        ),

        # Stability constraint only
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            metric='rmse',
            top_n=8,
            constraints={
                'coef_stability': {'min': 0.7, 'method': 'correlation'}
            },
            cv_type='timeseries',
            cv_folds=5,
            population_size=40,
            generations=60,
            n_jobs=-1,
            random_state=42
        ),

        # All constraints (regulatory-grade)
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            metric='rmse',
            top_n=6,
            constraints={
                'vif': {'max': 5.0, 'exclude_if_exceeded': True},
                'p_value': {'max': 0.05, 'method': 'fdr_bh'},
                'coef_stability': {'min': 0.6, 'method': 'correlation'}
            },
            cv_type='blocked',
            cv_gap=2,
            cv_folds=5,
            population_size=50,
            generations=80,
            n_ensemble=3,
            ensemble_strategy='voting',
            n_jobs=-1,
            random_state=42
        ),

        # Multi-objective with Pareto frontier
        StepSelectGeneticAlgorithm(
            outcome='target',
            model=linear_reg(),
            use_nsga2=True,
            nsga2_objectives=['performance', 'sparsity', 'stability'],
            nsga2_selection_method='knee_point',
            min_features=4,
            max_features=10,
            constraints={
                'vif': {'max': 10.0}
            },
            cv_type='timeseries',
            cv_folds=5,
            population_size=60,
            generations=100,
            n_jobs=-1,
            random_state=42
        )
    ]
}

recipes = generate_recipe_grid(formula=["target ~ ."], step_options=step_options_constrained)
print(f"Generated {len(recipes)} recipes")  # 5 recipes
```

---

## Appendix A: Import Reference

```python
# Core
from py_recipes import Recipe
from py_recipes.selectors import all_numeric_predictors, all_predictors
from py_workflowsets import WorkflowSet, generate_recipe_grid, all_combinations

# Time Series Steps
from py_recipes.steps import (
    StepLag, StepDiff, StepPctChange, StepRolling, StepDate,
    StepHoliday, StepFourier, StepTimeseriesSignature, StepLead, StepEwm,
    StepExpanding, StepCleanAnomalies, StepStationary, StepDeseasonalize,
    StepDetrend, StepHStat, StepBestLag, StepFractionalDiff
)
from py_recipes.steps.timeseries_auto import StepLagAuto
from py_recipes.steps.timeseries import StepCyclicEncode

# Filter Steps
from py_recipes.steps import (
    StepNzv, StepZv, StepNaOmit, StepSelectCorr, StepPvalue,
    StepFilterAnova, StepFilterMutualInfo
)

# Normalization Steps
from py_recipes.steps import (
    StepNormalize, StepRange, StepCenter, StepScale
)

# Dimensionality Reduction
from py_recipes.steps import (
    StepPCA, StepPls, StepIca, StepKpca
)

# Feature Selection
from py_recipes.steps import (
    StepSelectPermutation, StepSelectShap, StepBoruta, StepRfe,
    StepSelectStability, StepSelectLofo, StepSelectEnsemble,
    StepSelectConsensusBoruta, StepSelectScreening, StepSelectAggregator,
    StepSelectMonotonic, StepSelectRegimeAware, StepSelectGeneticAlgorithm
)

# Causal Selection
from py_recipes.steps import (
    StepSelectPCMCI, StepSelectVARLiNGAM, StepSelectGranger
)

# Financial Steps
from py_recipes.steps import (
    StepOscillators, StepVolatility, StepTrend
)

# Discretization
from py_recipes.steps.discretization import StepPercentile, StepDiscretize

# Models
from py_parsnip.models import (
    linear_reg, rand_forest, boost_tree, arima_reg, prophet_reg
)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
```

---

## Appendix B: Quick Reference Card

| Task | Recommended Step | Key Parameter |
|------|------------------|---------------|
| Create lags | `StepLag` or `StepLagAuto` | `lags` or `method='ccf'` |
| Handle non-stationarity | `StepStationary` | `test='both'` |
| Add seasonality | `StepFourier` | `period`, `K` |
| Rolling features | `StepRolling` | `closed='left'` ⚠️ |
| Remove NaN | `StepNaOmit` | Place after lag/diff |
| Remove low variance | `StepNzv` | `unique_cut=0.9` |
| Normalize | `StepNormalize` | Before feature engineering |
| Remove multicollinearity | `StepSelectCorr` | `method='multicollinearity'` |
| Select features | `StepSelectPermutation` | `cv_type='timeseries'` ⚠️ |
| Robust selection | `StepSelectEnsemble` | `aggregation='voting'` |
| Causal selection | `StepSelectPCMCI` | `tau_max`, `pc_alpha` |
| Constrained selection | `StepSelectGeneticAlgorithm` | `constraints` |

---

## Appendix C: ACF / PACF Residual Diagnostic Plots

After fitting a time series model, use ACF and PACF plots from `py_visualize` to check whether residuals contain remaining autocorrelation. Well-specified models should produce residuals that look like white noise (all bars within the confidence bands).

### Functions

```python
from py_visualize import plot_acf, plot_pacf
```

| Function | Purpose | Diagnoses |
|----------|---------|-----------|
| `plot_acf(residuals, ...)` | Autocorrelation at each lag | MA order, seasonal spikes |
| `plot_pacf(residuals, ...)` | Partial autocorrelation at each lag | AR order |

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `residuals` | required | Array-like or pd.Series of model residuals |
| `max_lags` | 20 | Number of lags to display |
| `title` | `"ACF"` / `"PACF"` | Plot title |
| `alpha` | 0.05 | Significance level for CI bands |
| `theme` | `"dark"` | `"dark"` or `"light"` |

Returns: `plotly.graph_objects.Figure`

### Usage

```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
from py_visualize import plot_acf, plot_pacf

# Step 1: Extract residuals from a fitted model
outputs, coefs, stats = fit.extract_outputs(test_data)
residuals = outputs["residuals"]

# Step 2: Plot ACF (diagnose MA order)
fig_acf = plot_acf(residuals, max_lags=24, title="Residual ACF")
fig_acf.show()

# Step 3: Plot PACF (diagnose AR order)
fig_pacf = plot_pacf(residuals, max_lags=24, title="Residual PACF")
fig_pacf.show()

# Optional: tighter significance level or light theme
fig_acf = plot_acf(residuals, max_lags=36, alpha=0.01, theme="light")

# For nested models — check one group at a time
outputs_all, _, _ = nested_fit.extract_outputs()
group_residuals = outputs_all[outputs_all["group"] == "store_001"]["residuals"]
plot_acf(group_residuals, max_lags=12, title="ACF: Store 001 Residuals").show()
```

### Interpretation Guide

| ACF pattern | PACF pattern | Suggested model change |
|-------------|--------------|----------------------|
| Bars within CI at all lags | Bars within CI at all lags | Residuals are white noise — model adequate |
| Decays slowly (sinusoidal) | Spikes at lags 1…p, then cuts off | Add AR(p) terms |
| Cuts off after lag q | Decays slowly | Add MA(q) terms |
| Both decay slowly | Both decay slowly | Use ARMA(p,q) |
| Spike at seasonal lag m | Spike at seasonal lag m | Add seasonal differencing or seasonal AR/MA |
| Many significant bars | Many significant bars | Series may be non-stationary; apply `step_diff` |

### Workflow Integration Example

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_parsnip import arima_reg
from py_workflows import workflow
from py_visualize import plot_acf, plot_pacf

# Fit model
spec = arima_reg(seasonal_period=12, non_seasonal_ar=1,
                 non_seasonal_differences=1, non_seasonal_ma=1)
wf = workflow().add_formula("sales ~ date").add_model(spec)
fit = wf.fit(train_data)

# Extract and diagnose residuals
outputs, _, _ = fit.extract_outputs(test_data)
residuals = outputs["residuals"].dropna()

# Check for white noise
plot_acf(residuals, max_lags=24, title="ARIMA Residual ACF").show()
plot_pacf(residuals, max_lags=24, title="ARIMA Residual PACF").show()

# If spikes remain, try a higher-order model
spec2 = arima_reg(seasonal_period=12, non_seasonal_ar=2,
                  non_seasonal_differences=1, non_seasonal_ma=2,
                  seasonal_ar=1, seasonal_differences=1, seasonal_ma=1)
```

---

**Document Version:** 1.3
**Last Updated:** 2026-03-07
**Author:** py-tidymodels Documentation
**Templates:** 18 ready-to-use configurations
