# Complete Recipe Steps Reference

**py-tidymodels Recipe Step Library - Comprehensive Documentation**

*Last Updated: 2026-12-04 | Library Version: v1.1.0 | 1028 test files under `tests/`, 78 model spec files, 99 engines on the default import, 184 recipe step methods, recipe combination generator*

This reference covers all recipe steps with complete parameter signatures, usage examples, and recent enhancements including the new recipe combination generator for systematic preprocessing comparison.

---

## Table of Contents

1. [Overview](#overview)
2. [Recent Enhancements (2025-11-09)](#recent-enhancements-2025-11-09)
3. [Time Series Steps](#time-series-steps)
4. [Financial Steps](#financial-steps)
5. [Imputation Steps](#imputation-steps)
6. [Normalization & Scaling](#normalization--scaling)
7. [Transformations](#transformations)
8. [Categorical Encoding](#categorical-encoding)
9. [Feature Selection](#feature-selection)
10. [Supervised Filters](#supervised-filters)
11. [Advanced Selection Steps](#advanced-feature-selection)
12. [Practical Selection Steps](#practical-selection-steps)
13. [Adaptive Transformations](#adaptive-transformations)
14. [Data Quality Filters](#data-quality-filters)
15. [Dimensionality Reduction](#dimensionality-reduction)
16. [Basis Functions](#basis-functions)
17. [Discretization](#discretization)
18. [Interactions & Ratios](#interactions--ratios)
19. [Row Operations](#row-operations)
20. [Column Selectors](#column-selectors)
21. [Recipe Lifecycle](#recipe-lifecycle)
22. [Per-Group Recipe Preparation](#per-group-recipe-preparation)
23. [Common Recipe Patterns](#common-recipe-patterns)
24. [Recipe Combination Generator](#recipe-combination-generator)
25. [Performance Optimization](#performance-optimization)

---

## Overview

The `py_recipes` module provides 184 recipe step methods, organized into categories:
- **Imputation** (7 steps): Handle missing values
- **Normalization** (4 steps): Scale features
- **Encoding** (6 steps): Convert categorical to numeric
- **Feature Engineering** (20+ steps): Create new features
- **Feature Selection** (15+ steps): Supervised and unsupervised selection
- **Filtering** (5 steps): Remove problematic features
- **Row Operations** (a handful of steps): `step_naomit`, `step_rm`, `step_select`, `step_mutate`; row filtering, sampling and sorting happen in pandas before the recipe
- **Transformations** (5+ steps): Apply custom transformations
- **Time Series** (10+ steps): Lags, diffs, rolling, seasonality
- **Financial** (5+ steps): Technical indicators
- **Selectors** (8 functions): Select columns programmatically

**Key Design Philosophy:**
- **Chainable methods**: `recipe().step_A().step_B().step_C()`
- **Lazy evaluation**: Steps recorded, not executed until `prep()`
- **Reusable transformations**: `prep()` once, `bake()` many times
- **Type-safe selectors**: `all_numeric()`, `all_nominal()`, etc.
- **Systematic comparison**: `generate_recipe_combinations()` for preprocessing grid search

![184 step methods in five families: impute/scale, non-overwrite transforms, TS (lag/rolling/fourier), selection, and panel guards. Default selector excludes the outcome.](../images/quickstart/qs_recipe_categories.png)

![Style A: multivariate recipes exclude y via all_numeric_predictors(); a univariate series with zero predictors falls back to all_numeric() so step_lag can hit the target.](../images/style-a/sa_ch35_selector.png)

![Omitted columns resolve to all_numeric_predictors(); a univariate series with zero predictors falls back to all_numeric() so lags can hit the target.](../images/quickstart/qs_selector_policy.png)

---

## Recent Enhancements (2025-11-09)

### Datetime Exclusion in Discretization Steps

**Problem:** Discretization steps (`step_dummy()`, `step_discretize()`, `step_cut()`) attempted to process datetime columns, causing errors.

**Solution:** These steps now automatically exclude datetime columns.

**Affected Steps:**
- `step_dummy()` - One-hot encoding
- `step_discretize()` - Binning with equal-frequency or equal-width
- `step_cut()` - Custom breakpoint binning

**Example:**
```python
from py_recipes import recipe
import pandas as pd

data = pd.DataFrame({
    'date': pd.date_range('2020-01-01', periods=100),
    'category': ['A', 'B', 'C'] * 33 + ['A'],
    'value': range(100)
})

# Datetime column automatically excluded
rec = (
    recipe()
    .step_dummy(['category'])  # Only encodes 'category', skips 'date'
    .step_discretize(['value'], num_breaks=5)  # Only bins 'value', skips 'date'
)

prepped = rec.prep(data)
result = prepped.bake(data)
# result has: date (unchanged), category_B, category_C, value_binned
```

**Why This Matters:**
- Prevents `FormulaError` when formulas include datetime columns
- Allows datetime columns to remain in data for time series models
- Automatic handling - no manual exclusion needed

---

### Infinity Handling in step_naomit()

**Enhancement:** `step_naomit()` now removes rows with both `NaN` and `±Inf` values.

**Previous Behavior:**
```python title="Illustrative: syntax. invalid syntax"
# Only removed NaN
.step_naomit()  # Removed NaN only, left ±Inf
```

**New Behavior:**
```python title="Illustrative: syntax. invalid syntax"
# Removes both NaN and ±Inf
.step_naomit()  # Removes NaN and ±Inf
```

**Example:**
```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
import numpy as np

data = pd.DataFrame({
    'x1': [1, 2, np.nan, 4, np.inf, -np.inf, 7],
    'x2': [1, 2, 3, 4, 5, 6, 7]
})

rec = recipe().step_naomit()
prepped = rec.prep(data)
result = prepped.bake(data)

# Rows 2, 4, 5 removed (NaN, Inf, -Inf)
# result has 4 rows: [0, 1, 3, 6]
```

**Why This Matters:**
- Infinite values cause errors in many models
- Consistent data quality (removes all non-finite values)
- Single step handles both missing and infinite data

---

### Selector Support in Reduction Steps

**Enhancement:** Dimensionality reduction steps now support selector functions.

**Affected Steps:**
- `step_ica()` - Independent Component Analysis
- `step_kpca()` - Kernel PCA
- `step_pls()` - Partial Least Squares

**Previous Behavior:**
```python title="Illustrative: syntax. invalid syntax"
# Required explicit column lists
.step_ica(['x1', 'x2', 'x3', 'x4'], num_comp=2)
```

**New Behavior:**
```python title="Illustrative: syntax. invalid syntax"
from py_recipes import all_numeric_predictors

# Use selectors for flexibility
.step_ica(all_numeric_predictors(), num_comp=2)
.step_kpca(all_numeric(), num_comp=3)
.step_pls(all_predictors(), num_comp=2)
```

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe()
    .step_normalize(all_numeric())
    .step_ica(all_numeric_predictors(), num_comp=5)  # Selector support!
)

prepped = rec.prep(train_data)
result = prepped.bake(test_data)
# Automatically selects all numeric predictors, excludes outcome
```

**Why This Matters:**
- More flexible recipes (works with different datasets)
- Automatic column selection based on type/role
- Consistent with other steps' API

---

### step_poly() Column Name Fix

**Problem:** Polynomial features created column names with `^` character (e.g., `x^2`), which the formula parser interpreted as XOR operator, causing errors.

**Previous Behavior:**
```python title="Illustrative: syntax. invalid syntax"
.step_poly(['x'], degree=2)
# Created columns: x^2
# Formula error: FormulaError: Cannot perform 'xor' with array
```

**New Behavior:**
```python title="Illustrative: syntax. invalid syntax"
.step_poly(['x'], degree=2)
# Creates columns: x_pow_2  (sanitized name)
# Formula works: y ~ x_pow_2
```

**Column Name Transformations:**
- `x^2` → `x_pow_2` (quadratic)
- `x^3` → `x_pow_3` (cubic)
- `x y` → `x_y` (interaction, spaces replaced)

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_poly(['brent', 'dubai'], degree=2)
prepped = rec.prep(data)
result = prepped.bake(data)

# Columns: brent, dubai, brent_pow_2, dubai_pow_2
# Can use in formulas: "y ~ brent + brent_pow_2"
```

**Why This Matters:**
- Prevents formula parser XOR errors in formulas
- Column names are valid Python identifiers
- Compatible with auto-generated formulas in workflows

**Code Reference:**
- `py_recipes/steps/basis.py:361-368` - Column name sanitization

---

### step_corr() and step_select_corr()

`step_corr()` is the unsupervised filter (`recipes::step_corr`). It does not take an outcome. On a pair above `threshold`, it removes the column with the higher mean absolute correlation, and the earlier column on a tie.

`step_select_corr(outcome)` is the supervised filter. `method="multicollinearity"` uses the outcome and removes the later column on a tie. The Studio executor still maps the palette name `step_corr` onto `step_select_corr`. In the library the two methods are distinct. Chapter 9 runs both.

---

## Time Series Steps

### Data Leakage Prevention in Time Series Steps

**Critical:** Time series preprocessing steps have built-in data leakage prevention to ensure models do not "see the future" during training. The following steps have parameters that control this behavior:

| Step | Parameter | Default | Behavior |
|------|-----------|---------|----------|
| `step_rolling` | `closed='left'` | Yes | Excludes current observation from rolling window |
| `step_expanding` | `exclude_current=True` | Yes | Excludes current observation from expanding calculation |

**Why this matters:**
- For forecasting, features should only use information available *before* the prediction point
- Including the current observation's value in aggregations creates target leakage
- Both steps default to excluding the current observation, which is the correct behavior for forecasting

**Override for non-forecasting use cases:**
```python title="Illustrative: syntax. invalid syntax"
# If you explicitly want to include current observation (not recommended for forecasting):
.step_rolling(["price"], window=5, stats=["mean"], closed='right')
.step_expanding(["value"], statistics=["mean"], exclude_current=False)
```

---

### Basic Time Series Features

#### `step_lag(columns=None, lags=[1])`
Create lagged features for autoregressive modeling.

**Parameters:**
- `columns` (list or None): Columns to lag (None = all numeric)
- `lags` (list): List of lag periods (e.g., [1, 2, 7, 30])

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Multiple lags for autoregressive features
.step_lag(["sales", "temperature"], lags=[1, 2, 3, 7])

# Weekly and monthly lags
.step_lag(["target"], lags=[7, 14, 28, 30])
```

**Creates:** Original column with `_lag_N` suffix

---

#### `step_diff(columns=None, lag=1, differences=1)`
Difference features for stationarity.

**Parameters:**
- `columns` (list or None): Columns to difference (None = all numeric)
- `lag` (int): Period for differencing (default: 1)
- `differences` (int): Number of differencing operations (default: 1)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# First difference for trend removal
.step_diff(["sales"], lag=1, differences=1)

# Seasonal differencing
.step_diff(["sales"], lag=12, differences=1)

# Second-order differencing
.step_diff(["sales"], lag=1, differences=2)
```

**Creates:** Original column with `_diff` suffix

---

#### `step_pct_change(columns=None, periods=1)`
Percentage change features.

**Parameters:**
- `columns` (list or None): Columns to transform (None = all numeric)
- `periods` (int): Periods for change calculation (default: 1)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Daily percent change
.step_pct_change(["price"], periods=1)

# Week-over-week percent change
.step_pct_change(["sales"], periods=7)
```

**Creates:** Original column with `_pct_change` suffix

---

#### `step_rolling(columns=None, window=1, stats=["mean"], closed='left')`
Rolling window statistics with data leakage prevention.

**Parameters:**
- `columns` (list or None): Columns to apply rolling windows (None = all numeric)
- `window` (int): Size of rolling window
- `stats` (list): Statistics to compute - options: "mean", "std", "min", "max", "sum"
- `closed` (str): Which side of interval to close (default: 'left')
  - `'left'`: Exclude current observation (default, prevents data leakage)
  - `'right'`: Include current observation (standard pandas behavior)
  - `'both'`: Include all observations in window
  - `'neither'`: Exclude both endpoints

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# 7-day moving average and std (excludes current observation by default)
.step_rolling(["sales"], window=7, stats=["mean", "std"])

# Multiple windows for different horizons
.step_rolling(["temperature"], window=3, stats=["mean", "min", "max"])
.step_rolling(["temperature"], window=7, stats=["mean"])

# Include current observation (not recommended for forecasting)
.step_rolling(["price"], window=5, stats=["mean"], closed='right')
```

**Data Leakage Prevention:**
With `closed='left'` (default), the rolling window at each row excludes the current observation. This is critical for time series forecasting to prevent the model from "seeing the future" during training.

**Creates:** Original column with `_rolling_{window}_{stat}` suffix

---

#### `step_date(column, features=["year", "month", "day", "dayofweek"], keep_original_date=False)`
Extract datetime features from a date column.

**Parameters:**
- `column` (str): Datetime column to extract features from
- `features` (list): Features to extract
- `keep_original_date` (bool): Keep original date column (default: False)

**Available Features:**
- Basic: `year`, `month`, `day`, `hour`, `minute`, `second`
- Calendar: `dayofweek`, `dayofyear`, `quarter`, `week`
- Flags: `is_weekend`, `is_month_start`, `is_month_end`, `is_quarter_start`, `is_quarter_end`, `is_year_start`, `is_year_end`

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Common calendar features
.step_date("date", features=["year", "month", "quarter", "dayofweek"])

# Weekend and month-end flags
.step_date("date", features=["is_weekend", "is_month_end"])

# Keep original date column
.step_date("date", features=["year", "month"], keep_original_date=True)
```

**Creates:** New columns with feature names

---

### Extended Time Series Features

#### `step_lead(columns, leads, prefix="lead_")`
Create lead (future) features.

**Parameters:**
- `columns` (list): Columns to create leads for
- `leads` (list): List of lead periods (e.g., [1, 2, 7])
- `prefix` (str): Prefix for created columns (default: "lead_")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Future values for target planning
.step_lead(["demand"], leads=[1, 2, 3, 7], prefix="future_")

# Multiple horizons
.step_lead(["price"], leads=[1, 7, 30])
```

**Creates:** `{prefix}{column}_lead_{N}`

---

#### `step_ewm(columns, span=10, statistics=["mean"], prefix="ewm_")`
Exponentially weighted moving features.

**Parameters:**
- `columns` (list): Columns to apply EWM
- `span` (int): Span for exponential weighting (default: 10)
- `statistics` (list): Statistics to compute - "mean", "std", "var"
- `prefix` (str): Prefix for created columns (default: "ewm_")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Exponentially weighted moving average
.step_ewm(["sales"], span=7, statistics=["mean"])

# EWM mean and std for volatility
.step_ewm(["price"], span=20, statistics=["mean", "std"])

# Short-term vs long-term EWM
.step_ewm(["target"], span=5, statistics=["mean"], prefix="short_")
.step_ewm(["target"], span=20, statistics=["mean"], prefix="long_")
```

**Creates:** `{prefix}{statistic}_{column}_span_{span}`

---

#### `step_expanding(columns, statistics=["mean"], prefix="expanding_", min_periods=1, exclude_current=True)`
Expanding window (cumulative) features with data leakage prevention.

**Parameters:**
- `columns` (list): Columns to apply expanding window
- `statistics` (list): Statistics to compute - "mean", "std", "sum", "min", "max"
- `prefix` (str): Prefix for created columns (default: "expanding_")
- `min_periods` (int): Minimum periods required (default: 1)
- `exclude_current` (bool): If True (default), exclude current observation from calculation to prevent data leakage. Similar to `closed='left'` in rolling windows.

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Cumulative average (excludes current observation by default)
.step_expanding(["revenue"], statistics=["mean"])

# Running total (excludes current observation)
.step_expanding(["orders"], statistics=["sum"])

# Cumulative min/max range
.step_expanding(["price"], statistics=["min", "max"], min_periods=5)

# Include current observation (not recommended for forecasting)
.step_expanding(["value"], statistics=["mean"], exclude_current=False)
```

**Data Leakage Prevention:**
With `exclude_current=True` (default), each row's expanding statistic is computed from all prior observations only, excluding the current row. This prevents the model from using future information during training.

**Creates:** `{prefix}{column}_{statistic}`

---

#### `step_fourier(date_column, period, K=5, prefix="fourier_")`
Fourier features for seasonality patterns.

**Parameters:**
- `date_column` (str or list): Date or numeric time index column
- `period` (int/float): Seasonality period (e.g., 365 for yearly, 12 for monthly)
- `K` (int): Number of Fourier term pairs (default: 5)
- `prefix` (str): Prefix for created columns (default: "fourier_")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Annual seasonality (daily data)
.step_fourier("date", period=365, K=5)

# Monthly seasonality
.step_fourier("date", period=12, K=3)

# Multiple seasonal patterns
.step_fourier("date", period=7, K=2, prefix="weekly_")
.step_fourier("date", period=365, K=5, prefix="yearly_")
```

**Creates:** `{prefix}sin_{period}_{k}` and `{prefix}cos_{period}_{k}` pairs

---

#### `step_timeseries_signature(date_column, features=None, prefix="")`
Comprehensive time-based features from a single date column.

**Parameters:**
- `date_column` (str or list): Column containing dates
- `features` (list or None): List of features to extract (None = all)
- `prefix` (str): Prefix for created columns (default: "")

**Default Features:** year, month, day, hour, minute, second, quarter, day_of_week, day_of_year, week_of_year, is_weekend, is_month_start, is_month_end, is_quarter_start, is_quarter_end, is_year_start, is_year_end

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# All time features at once
.step_timeseries_signature("date")

# Selected features with prefix
.step_timeseries_signature("date",
    features=["month", "quarter", "is_weekend"],
    prefix="ts_")
```

**Creates:** Multiple feature columns based on selections

---

#### `step_holiday(date_column, country="US", holidays=None, prefix="holiday_")`
Add holiday indicator features.

**Parameters:**
- `date_column` (str or list): Column containing dates
- `country` (str): Country code (e.g., "US", "UK", "CA", "DE")
- `holidays` (list or None): List of specific holidays (None = all major holidays)
- `prefix` (str): Prefix for created columns (default: "holiday_")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# US holidays
.step_holiday("date", country="US")

# UK holidays with custom prefix
.step_holiday("date", country="UK", prefix="uk_hol_")

# Specific holidays only
.step_holiday("date", country="US",
    holidays=["Christmas", "Thanksgiving"])
```

**Requires:** `pytimetk` package
**Creates:** Binary indicator columns for each holiday

---

### Advanced Time Series Transformations

These advanced transformations provide anomaly detection, stationarity testing, decomposition, and interaction detection for time series data.

#### `step_clean_anomalies(date_column, value_columns=None, period=None, trend=None, method='stl', decomp='additive', clean='min_max', iqr_alpha=0.05, clean_alpha=0.75, max_anomalies=0.2)`
Detect and clean anomalies in time series using STL decomposition or Twitter's method.

**Algorithm:**
Uses STL (Seasonal-Trend decomposition using LOESS) or Twitter's AnomalyDetection to identify anomalies in the remainder component after removing trend and seasonality. Anomalies are cleaned using min/max bounds or linear interpolation.

**Parameters:**
- `date_column` (str): Name of the date/time column
- `value_columns` (selector or None): Columns to check for anomalies (None = all numeric)
- `period` (int or None): Seasonal period (auto-detected if None)
- `trend` (int or None): Trend window (auto-detected if None)
- `method` (str): 'stl' or 'twitter' anomaly detection
- `decomp` (str): 'additive' or 'multiplicative' decomposition
- `clean` (str): 'min_max' (replace with bounds) or 'linear' (interpolate)
- `iqr_alpha` (float): IQR sensitivity (lower = more sensitive, default: 0.05)
- `clean_alpha` (float): Cleaning strength 0-1 (default: 0.75)
- `max_anomalies` (float): Maximum proportion of data as anomalies (default: 0.2)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Clean anomalies in sales data
.step_clean_anomalies(
    date_column='date',
    value_columns=['sales', 'revenue'],
    method='stl',
    clean='min_max'
)

# More aggressive detection
.step_clean_anomalies(
    date_column='date',
    iqr_alpha=0.01,      # More sensitive
    clean_alpha=0.9,     # More aggressive cleaning
    max_anomalies=0.15
)

# Twitter method with multiplicative decomposition
.step_clean_anomalies(
    date_column='timestamp',
    method='twitter',
    decomp='multiplicative'
)
```

**Use case:** Robust forecasting by removing outliers and anomalous observations that could distort model training.

**Requires:** `pytimetk` package

---

#### `step_stationary(columns=None, max_diff=2, test='adf', alpha=0.05, seasonal_diff=False, seasonal_period=None, group_by=None, suffix='_diff', keep_original=True)`
Transform time series to achieve stationarity using differencing, verified by statistical tests.

**Algorithm:**
Applies differencing operations (with optional seasonal differencing) until the series becomes stationary according to Augmented Dickey-Fuller (ADF) or KPSS tests. Stops when stationary or max_diff reached.
- ADF test: H0 = non-stationary (reject if p < alpha)
- KPSS test: H0 = stationary (accept if p >= alpha)

**Parameters:**
- `columns` (selector or None): Columns to transform (None = all numeric)
- `max_diff` (int): Maximum differencing order, 1 or 2 (default: 2)
- `test` (str): 'adf', 'kpss', or 'both' stationarity test
- `alpha` (float): Significance level (default: 0.05)
- `seasonal_diff` (bool): Apply seasonal differencing first (default: False)
- `seasonal_period` (int or None): Period for seasonal differencing (required if seasonal_diff=True)
- `group_by` (str, list, or None): Panel id column(s); differencing resets per group
- `suffix` (str or None): Default `'_diff'` writes `<col>_diff` and preserves the original. Pass `suffix=None` for legacy in-place overwrite
- `keep_original` (bool): When a suffix is set, drop the undifferenced column if `False`

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Make series stationary with ADF test
.step_stationary(
    columns=['sales', 'revenue'],
    max_diff=2,
    test='adf'
)

# Seasonal differencing for monthly data
.step_stationary(
    seasonal_diff=True,
    seasonal_period=12,
    max_diff=1
)

# Strict stationarity (both tests must agree)
.step_stationary(
    test='both',
    alpha=0.01  # More strict
)
```

**Use case:** Pre-processing for ARIMA models and time series forecasting. Most statistical time series models require stationary data.

**Requires:** `statsmodels` package

---

#### `step_deseasonalize(columns=None, period=None, model='additive', method='stl', extrapolate_trend=0)`
Remove seasonal component from time series using decomposition.

**Algorithm:**
Uses seasonal decomposition to separate time series into trend + seasonal + residual components:
- Additive model: y = trend + seasonal + residual → deseasonalized = y - seasonal
- Multiplicative model: y = trend × seasonal × residual → deseasonalized = y / seasonal
STL decomposition is more robust to outliers than classical decomposition.

**Parameters:**
- `columns` (selector or None): Columns to deseasonalize (None = all numeric)
- `period` (int or None): Seasonal period (auto-detected if None, e.g., 12 for monthly, 7 for daily)
- `model` (str): 'additive' or 'multiplicative'
- `method` (str): 'stl' (robust) or 'classical'
- `extrapolate_trend` (int): Points to extrapolate trend at edges (default: 0)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove monthly seasonality
.step_deseasonalize(
    columns=['sales'],
    period=12,
    model='additive'
)

# Robust STL for weekly data
.step_deseasonalize(
    period=7,
    method='stl'
)

# Multiplicative for percentage-based seasonality
.step_deseasonalize(
    model='multiplicative',
    period=4  # Quarterly
)
```

**Use case:** Extract trend and random components by removing predictable seasonal patterns. Useful when seasonality is already captured by other features.

**Requires:** `statsmodels` package
**Note:** Requires at least 2 full seasonal periods of data

---

#### `step_detrend(columns=None, method='linear', breakpoints=0)`
Remove systematic trend from time series.

**Algorithm:**
Fits and removes trend component:
- Linear: Fits line y = slope × t + intercept, subtracts it
- Constant: Subtracts mean (centers data)
- Piecewise: Multiple linear segments for changing trends (specify breakpoints)

**Parameters:**
- `columns` (selector or None): Columns to detrend (None = all numeric)
- `method` (str): 'linear' or 'constant' (mean removal)
- `breakpoints` (int or list): Number or positions of breakpoints for piecewise (0 = single line)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Simple linear detrending
.step_detrend(
    columns=['sales', 'revenue'],
    method='linear'
)

# Piecewise with 2 breakpoints (3 segments)
.step_detrend(
    method='linear',
    breakpoints=2
)

# Remove mean (center data)
.step_detrend(
    method='constant'
)
```

**Use case:** Remove long-term trends to focus on short-term dynamics and seasonal patterns. Often used before fitting stationary models.

**Requires:** `scipy` package

---

#### `step_h_stat(outcome, columns=None, top_n=10, threshold=None, n_estimators=100, max_depth=5, random_state=None)`
Detect and create interaction features using Friedman's H-statistic.

**Algorithm:**
Uses gradient boosting to measure interaction strength between feature pairs via H-statistic:
- H-statistic measures how much the joint partial dependence deviates from the sum of individual partial dependences
- Values range from 0 (no interaction) to 1 (strong interaction)
- Creates interaction features: x1 × x2 for detected pairs

**Parameters:**
- `outcome` (str): Outcome variable name
- `columns` (selector or None): Columns to check (None = all numeric except outcome)
- `top_n` (int): Keep top N interactions (default: 10)
- `threshold` (float or None): H-statistic threshold (alternative to top_n)
- `n_estimators` (int): Number of trees in gradient boosting (default: 100)
- `max_depth` (int): Maximum tree depth (default: 5)
- `random_state` (int or None): Random seed

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Find top 10 interactions
.step_h_stat(
    outcome='target',
    top_n=10
)

# Use threshold instead
.step_h_stat(
    outcome='sales',
    threshold=0.1,
    n_estimators=200
)

# Specific features only
.step_h_stat(
    outcome='price',
    columns=['feature1', 'feature2', 'feature3'],
    top_n=5
)
```

**Use case:** Automatic interaction detection for linear models. Captures non-linear relationships by creating multiplicative features.

**Requires:** `scikit-learn` package
**Performance:** O(n_features²) complexity - can be slow for many features

---

#### `step_best_lag(outcome, columns=None, max_lag=12, test='ssr_ftest', alpha=0.05, add_const=True)`
Select optimal lag features using Granger causality test.

**Algorithm:**
Tests Granger causality for each lag from 1 to max_lag:
- Granger causality: X Granger-causes Y if past values of X help predict Y
- Tests whether adding lagged X improves prediction of Y beyond lagged Y alone
- Keeps lags with p-value < alpha (statistically significant)
Creates lag features: x_lag1, x_lag2, ... for selected lags

**Parameters:**
- `outcome` (str): Outcome variable name
- `columns` (selector or None): Columns to create lags for (None = all numeric except outcome)
- `max_lag` (int): Maximum lag to test (default: 12)
- `test` (str): 'ssr_ftest', 'ssr_chi2test', 'lrtest', or 'params_ftest'
- `alpha` (float): Significance level (default: 0.05)
- `add_const` (bool): Add constant to regression (default: True)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Find best lags up to 12 periods
.step_best_lag(
    outcome='target',
    max_lag=12,
    alpha=0.05
)

# Test specific predictors
.step_best_lag(
    outcome='sales',
    columns=['price', 'advertising'],
    max_lag=6
)

# More strict test
.step_best_lag(
    outcome='revenue',
    max_lag=24,
    alpha=0.01,     # More conservative
    test='lrtest'   # Likelihood ratio test
)
```

**Use case:** Automatic lag selection for time series regression. Better than using all lags (reduces overfitting) or arbitrary lag choice.

**Requires:** `statsmodels` package
**Note:** Requires stationary data for valid results. Consider using after step_stationary()

---

#### `step_detect_regime(columns=None, model='l2', n_bkps=None, penalty=3.0, min_size=10, prefix='regime_', date_column=None)`
Detect structural breaks and regime changes in time series using changepoint detection.

**Parameters:**
- `columns` (selector or None): Columns to analyze for regime changes (None = all numeric)
- `model` (str): Ruptures cost model (default: 'l2'). Options: 'l2', 'l1', 'rbf', 'normal', 'ar'
- `n_bkps` (int or None): Number of breakpoints to detect. If None, uses penalty-based detection.
- `penalty` (float): Penalty for penalty-based detection (default: 3.0). Higher = fewer breakpoints.
- `min_size` (int): Minimum segment size between breakpoints (default: 10)
- `prefix` (str): Prefix for output column names (default: 'regime_')
- `date_column` (str or None): Date column for date-based breakpoint storage

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Detect regime changes with penalty-based detection
.step_detect_regime(
    columns=['sales'],
    model='l2',
    penalty=5.0
)

# Detect exactly 3 breakpoints
.step_detect_regime(
    columns=['sales', 'revenue'],
    model='l2',
    n_bkps=3
)

# With date column for interpretable breakpoint dates
.step_detect_regime(
    columns=['price'],
    date_column='date',
    penalty=3.0,
    min_size=20
)
```

**Creates:** Categorical column `{prefix}{column}` indicating the regime (0, 1, 2, ...) for each observation.

**Use case:** Identify structural breaks in time series for regime-aware modeling. Useful as a preprocessing step before regime-aware feature selection (`step_select_regime_aware`).

**Requires:** `ruptures` package

---

#### `step_vmd(columns, K=3, alpha=2000, tau=0.0, tol=1e-7, max_iter=500, init=1, drop_original=False, prefix=None)`
Variational Mode Decomposition for multi-scale time series features.

Decomposes each selected time series column into K intrinsic mode functions (IMFs), each capturing a distinct frequency band. VMD is more stable than EMD (no mode mixing) and allows precise control of the decomposition.

**Parameters:**
- `columns` (list of str or selector): Time series columns to decompose
- `K` (int): Number of modes (IMFs) to extract per column (default: 3)
- `alpha` (float): Bandwidth constraint penalty — higher = narrower bandwidth per mode (default: 2000)
- `tau` (float): Noise tolerance for dual variable update (0 = exact, >0 = soft thresholding) (default: 0.0)
- `tol` (float): Convergence tolerance for ADMM optimization (default: 1e-7)
- `max_iter` (int): Maximum ADMM iterations (default: 500)
- `init` (int): Initialization of center frequencies: 0 = all zeros, 1 = uniform, 2 = random (default: 1)
- `drop_original` (bool): Whether to drop original columns after decomposition (default: False)
- `prefix` (str or None): Prefix for new column names — defaults to original column name

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Decompose sales into 3 IMFs (trend + seasonal + residual)
.step_vmd(["sales"], K=3, alpha=2000)

# More modes for complex signals
.step_vmd(["price"], K=5, alpha=5000)

# Drop original column (replace with IMFs)
.step_vmd(["demand"], K=3, drop_original=True)
```

**Creates:** New columns `{col}_vmd_1`, `{col}_vmd_2`, ..., `{col}_vmd_K` for each input column.

**Use case:** Multi-scale time series feature extraction; separating trend, seasonal, and residual components without requiring explicit seasonality specification. No external dependencies (native ADMM implementation).

---

#### `step_breakpoint_dummies(columns=None, n_breakpoints='auto', method='pelt', cost_model='l2', min_segment_size=10, penalty=None, encoding='dummies')`
Create dummy features from detected structural breakpoints in numeric predictors.

For each selected numeric predictor, detects structural breakpoints (changes in mean/variance) and creates binary dummy variables indicating which segment each observation belongs to. Extends `step_detect_regime` (which operates on the response) to predictor variables.

**Parameters:**
- `columns` (list of str or selector, optional): Numeric columns to analyze — defaults to all numeric predictors
- `n_breakpoints` (int or str): Number of breakpoints per column. `'auto'` uses penalty-based selection; integer specifies exact count (default: `'auto'`)
- `method` (str): Change point detection algorithm: `'pelt'` (default, fast exact), `'binseg'` (fast approximate), `'bottomup'`, `'window'`
- `cost_model` (str): Cost function: `'l2'` (mean shift, default), `'l1'` (median shift), `'rbf'` (kernel-based), `'normal'` (mean+variance shift)
- `min_segment_size` (int): Minimum number of observations per segment (default: 10)
- `penalty` (float or None): Penalty for adding a breakpoint when `n_breakpoints='auto'`. Default uses BIC penalty = log(n) × 2 × σ².
- `encoding` (str): Output encoding: `'dummies'` (one-hot per segment, default), `'ordinal'` (integer 0..K)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Auto-detect breakpoints (recommended)
.step_breakpoint_dummies(["gdp_growth", "inflation"], n_breakpoints='auto')

# Exactly 2 breakpoints per column
.step_breakpoint_dummies(["price"], n_breakpoints=2, method='binseg')

# Ordinal segment encoding
.step_breakpoint_dummies(["revenue"], encoding='ordinal')
```

**Creates:** Binary dummy columns `{col}_seg_{k}` (one-hot, with reference segment dropped) or ordinal column `{col}_segment`.

**Use case:** Capture structural changes in predictor variables (e.g., policy changes, market regimes) as explicit features. Works natively without the `ruptures` package for `'pelt'` + `'l2'`; other combinations optionally use `ruptures`.

---

## Financial Steps

#### `step_oscillators(date_col, close_col, group_col=None, rsi_periods=[14], macd=True, macd_fast=12, macd_slow=26, macd_signal=9, stochastic=False, stoch_period=14, stoch_smooth_k=3, high_col=None, low_col=None, handle_na="keep")`
Financial momentum indicators (RSI, MACD, Stochastic Oscillator).

**Parameters:**
- `date_col` (str): Name of date/time column
- `close_col` (str): Name of close price column
- `group_col` (str or None): Optional grouping column (e.g., ticker symbol)
- `rsi_periods` (list): RSI periods to calculate (default: [14])
- `macd` (bool): Calculate MACD indicators (default: True)
- `macd_fast/slow/signal` (int): MACD parameters (default: 12/26/9)
- `stochastic` (bool): Calculate Stochastic Oscillator (default: False)
- `stoch_period` (int): Stochastic period (default: 14)
- `stoch_smooth_k` (int): Stochastic smoothing (default: 3)
- `high_col/low_col` (str or None): Required for Stochastic
- `handle_na` (str): How to handle NaN - "keep", "drop", "fill_forward"

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# RSI only
.step_oscillators("date", "close", rsi_periods=[7, 14, 21])

# MACD and RSI
.step_oscillators("date", "close",
    rsi_periods=[14],
    macd=True,
    macd_fast=12, macd_slow=26, macd_signal=9)

# Full technical indicators including Stochastic
.step_oscillators("date", "close",
    group_col="ticker",
    rsi_periods=[14],
    macd=True,
    stochastic=True,
    high_col="high",
    low_col="low",
    handle_na="fill_forward")
```

**Requires:** `pytimetk` package
**Creates:** RSI, MACD, MACD Signal, MACD Histogram, Stochastic %K/%D columns

---

## Imputation Steps

#### `step_impute_mean(columns=None)`
Replace missing values with training mean.

**Parameters:**
- `columns` (list, str, or None): Columns to impute (None = all numeric with NA)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# All numeric columns with missing values
.step_impute_mean()

# Specific columns
.step_impute_mean(["age", "income"])

# With selector
.step_impute_mean(all_numeric_predictors())
```

---

#### `step_impute_median(columns=None)`
Replace missing values with training median (robust to outliers).

**Parameters:**
- `columns` (list, str, or None): Columns to impute (None = all numeric with NA)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# All numeric columns (preferred over mean for skewed data)
.step_impute_median()

# Specific columns
.step_impute_median(["price", "quantity"])
```

---

#### `step_impute_mode(columns=None)`
Replace missing values with most frequent value.

**Parameters:**
- `columns` (list, str, or None): Columns to impute (None = all columns with NA)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Works for both numeric and categorical
.step_impute_mode(["category", "region"])

# All columns with missing values
.step_impute_mode()
```

---

#### `step_impute_knn(columns=None, neighbors=5, weights="uniform")`
K-Nearest Neighbors imputation based on similar observations.

**Parameters:**
- `columns` (list, str, or None): Columns to impute (None = all numeric with NA)
- `neighbors` (int): Number of neighbors to use (default: 5)
- `weights` (str): Weight function - "uniform" or "distance"

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic KNN imputation
.step_impute_knn(["temperature", "humidity"], neighbors=5)

# Distance-weighted neighbors
.step_impute_knn(all_numeric_predictors(),
    neighbors=10,
    weights="distance")
```

**Note:** More computationally expensive than mean/median

---

#### `step_impute_linear(columns=None, limit=None, limit_direction="both")`
Linear interpolation for time series data.

**Parameters:**
- `columns` (list, str, or None): Columns to impute (None = all numeric with NA)
- `limit` (int or None): Maximum consecutive NAs to fill (None = no limit)
- `limit_direction` (str): Direction - "forward", "backward", "both"

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic interpolation
.step_impute_linear(["sensor_reading"])

# Limit consecutive fills
.step_impute_linear(["temperature"], limit=3, limit_direction="forward")

# All numeric columns
.step_impute_linear()
```

**Best for:** Time series with missing values in sequences

---

#### `step_impute_bag(columns=None, trees=25, seed_val=None)`
Bagged tree models for sophisticated imputation.

**Parameters:**
- `columns` (list, str, or None): Columns to impute (None = all columns with NA)
- `trees` (int): Number of bagged trees (default: 25)
- `seed_val` (int or None): Random seed for reproducibility

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Impute two columns with 50 bagged trees
.step_impute_bag(["income", "age"], trees=50)

# Reproducible imputation
.step_impute_bag(["salary"], trees=100, seed_val=42)

# The step has no `impute_with` argument: every other column is a predictor.
```

**Note:** Most sophisticated but slowest imputation method

---

#### `step_impute_roll(columns=None, window=5, statistic=None)`
Rolling window statistic imputation for time series.

**Parameters:**
- `columns` (list, str, or None): Columns to impute (None = all numeric with NA)
- `window` (int): Size of rolling window (must be odd integer >= 3, default: 5)
- `statistic` (callable or None): Function to compute (default: np.nanmedian)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Default median rolling imputation
.step_impute_roll(["sensor_data"], window=7)

# Custom statistic
.step_impute_roll(["temperature"],
    window=5,
    statistic=np.nanmean)
```

**Best for:** Time series with sporadic missing values

---

## Normalization & Scaling

#### `step_normalize(columns=None, method="zscore")`
Normalize using sklearn scalers.

**Parameters:**
- `columns` (list, str, or None): Columns to normalize (None = all numeric)
- `method` (str): "zscore" (StandardScaler) or "minmax" (MinMaxScaler)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Z-score normalization (mean=0, std=1)
.step_normalize(all_numeric_predictors())

# Min-max scaling (0 to 1)
.step_normalize(all_numeric_predictors(), method="minmax")

# Specific columns
.step_normalize(["age", "income", "score"])
```

**Note:** Automatically excludes datetime columns

---

#### `step_center(columns=None)`
Center to have mean of zero (subtracts mean).

**Parameters:**
- `columns` (list, str, or None): Columns to center (None = all numeric)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Center all numeric predictors
.step_center(all_numeric_predictors())

# Center specific columns
.step_center(["x1", "x2", "x3"])
```

**Note:** Does not scale variance

---

#### `step_scale(columns=None)`
Scale to have standard deviation of one (divides by std).

**Parameters:**
- `columns` (list, str, or None): Columns to scale (None = all numeric)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Scale all numeric predictors
.step_scale(all_numeric_predictors())

# Often combined with step_center for full normalization
.step_center(all_numeric_predictors())
.step_scale(all_numeric_predictors())
```

**Note:** Does not center mean

---

#### `step_best_normalize(columns=None, cv_folds=5, cv_type='timeseries', date_col=None, normality_test='shapiro', transforms=None, standardize=True)`
Automatically select the best normalizing transformation per column.

For each selected predictor, tries multiple normalizing transformations and selects the one that produces the most normal-looking output via cross-validated normality testing. Data-adaptive alternative to manually choosing between log, sqrt, Yeo-Johnson, etc.

**Parameters:**
- `columns` (list of str or selector, optional): Numeric columns to transform — defaults to all numeric predictors
- `transforms` (list of str or None): Candidate transformations to try. Default: all available. Options: `'yeo_johnson'`, `'box_cox'`, `'log1p'`, `'sqrt'`, `'arcsinh'`, `'quantile_normal'`, `'identity'` (no transform)
- `cv_folds` (int): Number of CV folds for transformation selection (default: 5)
- `normality_test` (str): Test statistic for normality: `'shapiro'` (default), `'dagostino'`, `'anderson'`
- `standardize` (bool): Whether to z-score after transformation (default: True)
- `cv_type` (str): `'timeseries'` (default) or `'blocked'` score each transform only on rows after the ones it was fitted on; `'kfold'` shuffles the rows and warns
- `date_col` (str or None): Column giving the time order; rows are sorted by it before the folds are cut (row order is used when omitted)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Auto-select best transform for all numeric predictors
.step_best_normalize(all_numeric_predictors())

# Only try monotone transforms (safer for interpretation)
.step_best_normalize(
    columns=["income", "price"],
    transforms=["yeo_johnson", "log1p", "sqrt", "identity"]
)

# Use D'Agostino test for normality (better for large samples)
.step_best_normalize(normality_test='dagostino')
```

**Use case:** Automatic normalization when you don't know which transformation is appropriate. Avoids manual trial-and-error between log, sqrt, Yeo-Johnson, and other options.

---

#### `step_range(columns=None, min_val=0.0, max_val=1.0)`
Scale to custom range.

**Parameters:**
- `columns` (list, str, or None): Columns to scale (None = all numeric)
- `min_val` (float): Target minimum (default: 0)
- `max_val` (float): Target maximum (default: 1)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Scale to [0, 1]
.step_range(all_numeric_predictors())

# Scale to [-1, 1]
.step_range(all_numeric_predictors(), min_val=-1, max_val=1)

# Scale to custom range
.step_range(["probability"], min_val=0, max_val=100)
```

---

## Transformations

#### `step_log(columns=None, base=np.e, offset=0.0, signed=False, inplace=False, suffix='_log')`
Logarithmic transformation for skewed data.

> **Policy (2026-06-24):** `step_log`, `step_sqrt`, `step_inverse`, `step_boxcox`, `step_yeojohnson`, and `step_stationary` now PRESERVE the original column and emit `<col><suffix>` by default. Pass `inplace=True` (transformations) / `suffix=None` (stationary) for legacy in-place overwrite.

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `base` (float): Logarithm base (default: np.e for natural log)
- `offset` (float): Value added before transformation (default: 0)
- `signed` (bool): If True, preserves sign for negative values (default: False)
- `inplace` (bool): Replace original columns (`True`) or create new (`False`, default)
- `suffix` (str): Suffix for the new column when `inplace=False` (default: `_log`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Natural log with offset for zeros
.step_log(["price", "quantity"], offset=1, inplace=True)

# Log base 10
.step_log(["sales"], base=10, offset=1)

# Signed log for data with negatives
.step_log(["returns"], signed=True, inplace=True)

# Create new columns (keeps originals)
.step_log(["income"], inplace=False)  # Creates income_log
```

---

#### `step_sqrt(columns=None, inplace=False, suffix='_sqrt')`
Square root transformation.

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `inplace` (bool): Replace original columns (`True`) or create new (`False`, default)
- `suffix` (str): Suffix for the new column when `inplace=False` (default: `_sqrt`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Transform in place
.step_sqrt(["count", "total"], inplace=True)

# Create new columns
.step_sqrt(["area"], inplace=False)  # Creates area_sqrt
```

**Note:** Only works on non-negative values

---

#### `step_inverse(columns=None, offset=0.0, inplace=False, suffix='_inverse')`
Inverse transformation (1/x).

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `offset` (float): Value added before inversion to avoid division by zero
- `inplace` (bool): Replace original columns (`True`) or create new (`False`, default)
- `suffix` (str): Suffix for the new column when `inplace=False` (default: `_inverse`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic inverse
.step_inverse(["rate"], offset=0.001, inplace=True)

# Create new columns
.step_inverse(["frequency"], inplace=False)  # Creates frequency_inv
```

---

#### `step_boxcox(columns=None, lambdas=None, limits=(-5, 5), inplace=False, suffix='_boxcox')`
Box-Cox power transformation for positive values.

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `lambdas` (dict or None): Column → lambda mapping (None = estimate from data)
- `limits` (tuple): (lower, upper) limits for lambda search (default: (-5, 5))
- `inplace` (bool): Replace original columns (`True`) or create new (`False`, default)
- `suffix` (str): Suffix for the new column when `inplace=False` (default: `_boxcox`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Auto-estimate lambda
.step_boxcox(all_numeric_predictors(), inplace=True)

# Specify lambdas
.step_boxcox(["sales"], lambdas={"sales": 0.5})

# Custom lambda search range
.step_boxcox(["price"], limits=(-2, 2))
```

**Requirement:** All values must be positive

---

#### `step_yeojohnson(columns=None, lambdas=None, limits=(-5, 5), inplace=False, suffix='_yeojohnson')`
Yeo-Johnson transformation (handles negative values).

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `lambdas` (dict or None): Column → lambda mapping (None = estimate from data)
- `limits` (tuple): (lower, upper) limits for lambda search (default: (-5, 5))
- `inplace` (bool): Replace original columns (`True`) or create new (`False`, default)
- `suffix` (str): Suffix for the new column when `inplace=False` (default: `_yeojohnson`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Preferred over Box-Cox when data has negatives
.step_yeojohnson(all_numeric_predictors(), inplace=True)

# Specify lambdas
.step_yeojohnson(["profit"], lambdas={"profit": 1.5})

# Create new columns
.step_yeojohnson(["returns"], inplace=False)
```

**Advantage:** Works with negative values (unlike Box-Cox)

---

## Categorical Encoding

#### `step_dummy(columns, one_hot=True)`
Create dummy variables from categorical columns.

**Parameters:**
- `columns` (list, str, or callable): Categorical columns to encode
- `one_hot` (bool): Use one-hot encoding (True) or integer encoding (False)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# One-hot encoding (creates k-1 columns)
.step_dummy(["region", "category"])

# Integer encoding
.step_dummy(["status"], one_hot=False)

# With selector
.step_dummy(all_nominal_predictors())
```

**Note:** Automatically excludes datetime columns, handles novel levels in forge

---

#### `step_other(columns=None, threshold=0.05, other_label="other")`
Pool infrequent categorical levels into "other" category.

**Parameters:**
- `columns` (list, str, or None): Columns to process (None = all categorical)
- `threshold` (float): Minimum frequency to keep level (default: 0.05)
- `other_label` (str): Label for pooled category (default: "other")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Pool levels below 5% frequency
.step_other(["city", "occupation"], threshold=0.05)

# More aggressive pooling (10% threshold)
.step_other(["product_type"], threshold=0.10, other_label="rare")

# All categorical columns
.step_other()
```

**Use case:** Reduce dimensionality from high-cardinality categoricals

---

#### `step_novel(columns=None, novel_label="new")`
Handle novel categorical levels in new data.

**Parameters:**
- `columns` (list, str, or None): Columns to process (None = all categorical)
- `novel_label` (str): Label assigned to novel levels (default: "new")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Assign novel levels to "new"
.step_novel(["category", "region"])

# Custom label
.step_novel(["product"], novel_label="unknown")
```

**Use case:** Prevent errors when test data has unseen categories

---

#### `step_unknown(columns=None, unknown_label="_unknown_")`
Assign missing categorical values to specific level.

**Parameters:**
- `columns` (list, str, or None): Columns to process (None = all categorical)
- `unknown_label` (str): Label for missing values (default: "_unknown_")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Replace NA with "_unknown_"
.step_unknown(["category", "status"])

# Custom label
.step_unknown(["product_type"], unknown_label="missing")
```

**Difference from impute_mode:** Explicitly treats NA as a category level

---

#### `step_indicate_na(columns=None, prefix="na_ind")`
Create binary indicator columns for missing values.

**Parameters:**
- `columns` (list, str, or None): Columns to check (None = all with NA)
- `prefix` (str): Prefix for indicator columns (default: "na_ind")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Create indicators before imputing
.step_indicate_na(["income", "age"])
.step_impute_median(["income", "age"])

# Custom prefix
.step_indicate_na(all_numeric_predictors(), prefix="missing_")
```

**Use case:** Preserve "missingness" as a signal before imputation

---

#### `step_integer(columns=None, zero_based=True)`
Integer encode categorical variables.

**Parameters:**
- `columns` (list, str, or None): Categorical columns (None = all categorical)
- `zero_based` (bool): Use zero-based indexing (default: True)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Zero-based encoding (0, 1, 2, ...)
.step_integer(["priority", "status"])

# One-based encoding (1, 2, 3, ...)
.step_integer(["grade"], zero_based=False)
```

**Use case:** Tree-based models, ordinal relationships

---

#### `step_quantile_encode(outcome, columns=None, quantile=0.5, smoothing=1.0, handle_unknown='global', min_samples=1)`
Quantile-based target encoding for categorical variables.

Encodes categorical features using target quantiles instead of means, providing more robust encoding for skewed targets.

**Parameters:**
- `outcome` (str): Name of the target/outcome variable (required — supervised step)
- `columns` (list of str or selector, optional): Categorical columns to encode — defaults to all non-numeric columns
- `quantile` (float): Quantile to compute (0.5 = median encoding, default: 0.5)
- `smoothing` (float): Bayesian smoothing weight — higher = more shrinkage toward global quantile (default: 1.0). Formula: `(n × cat_q + smoothing × global_q) / (n + smoothing)`
- `handle_unknown` (str): How to handle unseen categories at bake time: `'global'` (use global quantile, default), `'nan'` (insert NaN), `'raise'` (raise error)
- `min_samples` (int): Minimum samples per category to compute category-specific quantile — categories with fewer samples use the global quantile (default: 1)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Median encoding (robust to outliers)
.step_quantile_encode(outcome='price', columns=['city', 'region'])

# 75th percentile encoding
.step_quantile_encode(outcome='revenue', quantile=0.75)

# With smoothing toward global median
.step_quantile_encode(outcome='sales', smoothing=5.0)
```

**Use case:** Robust alternative to mean target encoding for skewed or heavy-tailed targets. The median encoding (default) is not distorted by outliers within each category.

---

## Feature Selection

#### `step_pca(columns=None, num_comp=None, threshold=None)`
Principal Component Analysis for dimensionality reduction.

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `num_comp` (int or None): Number of components to keep
- `threshold` (float or None): Variance threshold (alternative to num_comp)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep 5 components
.step_pca(all_numeric_predictors(), num_comp=5)

# Keep components explaining 95% variance
.step_pca(all_numeric_predictors(), threshold=0.95)

# Specific columns
.step_pca(["x1", "x2", "x3", "x4"], num_comp=2)
```

**Creates:** PC1, PC2, ... columns

---

#### `step_select_corr(outcome, threshold=0.9, method="multicollinearity", corr_method="pearson", drop_policy="lower_corr")`
Correlation-based feature selection.

**Parameters:**
- `outcome` (str): Outcome column name (required)
- `threshold` (float): Correlation threshold (default: 0.9)
- `method` (str): `"multicollinearity"` (remove inter-feature correlation) or `"outcome"` (keep features correlated with outcome)
- `corr_method` (str): `"pearson"`, `"spearman"`, `"kendall"`, or `"spearman_ts"` — `"spearman_ts"` applies first-differencing before Spearman rank correlation, removing trend/autocorrelation-induced false correlations between lag features
- `drop_policy` (str): Tie-breaking rule when a correlated pair is detected — `"lower_corr"` (default, drops the feature with lower target correlation), `"second"` (always drops the second feature in the pair, legacy behaviour, column-order dependent)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove multicollinear features
.step_select_corr(outcome="target", threshold=0.9, method="multicollinearity")

# Keep features correlated with outcome
.step_select_corr(outcome="target", threshold=0.3, method="outcome")

# TS-safe: first-difference before Spearman, drop the less target-relevant feature
.step_select_corr(outcome="target", corr_method="spearman_ts", drop_policy="lower_corr")
```

---

## Supervised Filters

#### `step_filter_anova(outcome, threshold=None, top_n=None, top_p=None, use_pvalue=True, combine='and', case_weights=None)`
ANOVA F-test feature selection (fast, linear relationships).

**Parameters:**
- `outcome` (str): Outcome variable name (required)
- `threshold` (float or None): Minimum score to keep feature
- `top_n` (int or None): Keep top N features
- `top_p` (float or None): Keep top proportion (e.g., 0.5 for top 50%)
- `use_pvalue` (bool): Use -log10(p-value) as score (default: True)
- `combine` (str): How `threshold` combines with `top_n`/`top_p` when both are given: `'and'` (default, intersection) or `'or'` (union)
- `case_weights` (str or None): Name of a non-negative numeric case-weight column; it is never scored, passes through `bake` untouched, and zero-weight rows are ignored when scoring

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep top 50% of features
.step_filter_anova(outcome="target", top_p=0.5)

# Keep top 10 features
.step_filter_anova(outcome="target", top_n=10)

# Threshold on F-statistic
.step_filter_anova(outcome="target", threshold=5.0, use_pvalue=False)
```

**Best for:** Quick linear feature selection

---

#### `step_filter_rf_importance(outcome, threshold=None, top_n=None, top_p=None, trees=100, mtry=None, min_n=2, random_state=None, combine='and', case_weights=None)`
Random Forest feature importance filter (powerful, captures non-linearity).

**Parameters:**
- `outcome` (str): Outcome variable name (required)
- `threshold/top_n/top_p` (specify ONE): Selection mode
- `trees` (int): Number of trees (default: 100)
- `mtry` (int or None): Features per split (None = sqrt(n_features))
- `min_n` (int): Min samples per leaf (default: 2)
- `random_state` (int or None): Random seed
- `combine` (str): `'and'` (default, intersection) or `'or'` (union) when `threshold` is combined with `top_n`/`top_p`
- `case_weights` (str or None): Name of a non-negative numeric case-weight column (never scored, passes through `bake`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep top 10 most important features
.step_filter_rf_importance(outcome="target", top_n=10, trees=200)

# Keep top 30% of features
.step_filter_rf_importance(outcome="target", top_p=0.3, trees=100)

# Reproducible results
.step_filter_rf_importance(outcome="target", top_n=15, random_state=42)
```

**Best for:** Non-linear relationships, interactions

---

#### `step_filter_mutual_info(outcome, threshold=None, top_n=None, top_p=None, n_neighbors=3, random_state=None, combine='and', case_weights=None)`
Mutual information filter (captures non-linear dependencies).

**Parameters:**
- `outcome` (str): Outcome variable name (required)
- `threshold/top_n/top_p` (specify ONE): Selection mode
- `n_neighbors` (int): Neighbors for MI estimation (default: 3)
- `random_state` (int or None): Random seed
- `combine` (str): `'and'` (default, intersection) or `'or'` (union) when `threshold` is combined with `top_n`/`top_p`
- `case_weights` (str or None): Name of a non-negative numeric case-weight column (never scored, passes through `bake`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep features with MI > 0.1
.step_filter_mutual_info(outcome="target", threshold=0.1)

# Keep top 20 features
.step_filter_mutual_info(outcome="target", top_n=20, n_neighbors=5)

# Keep top 40% of features
.step_filter_mutual_info(outcome="target", top_p=0.4)
```

**Best for:** Non-linear relationships, doesn't assume linearity

---

#### `step_filter_roc_auc(outcome, threshold=None, top_n=None, top_p=None, multiclass_strategy='ovr', combine='and', case_weights=None)`
ROC AUC filter for classification tasks.

**Parameters:**
- `outcome` (str): Outcome variable name (required, must be categorical)
- `threshold/top_n/top_p` (specify ONE): Selection mode
- `multiclass_strategy` (str): "ovr" (one-vs-rest) or "ovo" (one-vs-one)
- `combine` (str): `'and'` (default, intersection) or `'or'` (union) when `threshold` is combined with `top_n`/`top_p`
- `case_weights` (str or None): Name of a non-negative numeric case-weight column (never scored, passes through `bake`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep features with AUC > 0.7
.step_filter_roc_auc(outcome="class", threshold=0.7)

# Keep top 15 discriminative features
.step_filter_roc_auc(outcome="class", top_n=15)

# Multiclass with one-vs-one strategy
.step_filter_roc_auc(outcome="species",
    top_n=10,
    multiclass_strategy='ovo')
```

**Use case:** Binary or multiclass classification

---

#### `step_filter_chisq(outcome, threshold=None, top_n=None, top_p=None, method='chisq', use_pvalue=True, combine='and', case_weights=None)`
Chi-squared/Fisher exact test for categorical outcomes.

**Parameters:**
- `outcome` (str): Outcome variable name (required, categorical)
- `threshold/top_n/top_p` (specify ONE): Selection mode
- `method` (str): "chisq" or "fisher"
- `use_pvalue` (bool): Use -log10(p-value) as score (default: True)
- `combine` (str): `'and'` (default, intersection) or `'or'` (union) when `threshold` is combined with `top_n`/`top_p`
- `case_weights` (str or None): Name of a non-negative numeric case-weight column (never scored, passes through `bake`)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Chi-squared test, keep top 50%
.step_filter_chisq(outcome="diagnosis", top_p=0.5)

# Fisher exact test for small samples
.step_filter_chisq(outcome="rare_event", method='fisher', top_n=10)

# Threshold on chi-square statistic
.step_filter_chisq(outcome="category",
    threshold=10.0,
    use_pvalue=False)
```

**Use case:** Categorical predictors and outcomes

---

#### `step_select_shap(outcome, model, threshold=None, top_n=None, top_p=None, cv_folds=5, cv_type='timeseries', cv_gap=0, shap_samples=None, random_state=None)`
SHAP (SHapley Additive exPlanations) value-based feature selection using game theory.

**IMPORTANT:** By default, uses time series CV (`cv_type='timeseries'`) to prevent temporal data leakage. SHAP values are computed on CV test sets and averaged across folds for robust importance estimates.

**Parameters:**
- `outcome` (str): Outcome variable name (required)
- `model` (object): **UNFITTED** sklearn-compatible model (cloned and fitted automatically during prep)
- `threshold/top_n/top_p` (specify ONE): Selection mode
  - `threshold` (float): Keep features with mean |SHAP| >= threshold
  - `top_n` (int): Keep top N features by importance
  - `top_p` (float): Keep top proportion (0-1) of features
- `cv_folds` (int, default=5): Number of cross-validation folds
- `cv_type` (str, default='timeseries'): Type of cross-validation
  - `'timeseries'`: TimeSeriesSplit (default, prevents temporal leakage)
  - `'blocked'`: BlockedTimeSeriesSplit with gap between train/test
  - `'kfold'`: Standard KFold (use only for non-time-series data)
- `cv_gap` (int, default=0): Gap between train and test sets for 'blocked' cv_type
- `shap_samples` (int or None): Sample size for KernelExplainer (None = use all data)
- `random_state` (int or None): Random seed for sampling

**Important:**
- Pass an **UNFITTED** model - it will be cloned and fitted internally during prep()
- **Automatically excludes datetime columns** to prevent sklearn DTypePromotionError
- Each group in per-group preprocessing gets its own fitted model and feature selection

**Example:**
```python title="Illustrative: syntax. invalid syntax"
from sklearn.ensemble import RandomForestRegressor

# Create UNFITTED model
rf = RandomForestRegressor(n_estimators=100, random_state=42)

# Default: uses time series CV to prevent data leakage
.step_select_shap(
    outcome='price',
    model=rf,
    top_n=10
)

# Use blocked CV with gap for stronger temporal separation
.step_select_shap(
    outcome='sales',
    model=rf,
    threshold=0.1,
    cv_type='blocked',
    cv_gap=5
)

# Use kfold for non-time-series data
.step_select_shap(
    outcome='target',
    model=rf,
    top_p=0.3,
    cv_type='kfold'
)
```

**How it works:**
- Uses TreeExplainer for tree models (fast) - XGBoost, LightGBM, RandomForest, etc.
- Falls back to KernelExplainer for other models (slower, model-agnostic)
- Trains model on each CV fold's training data and computes SHAP on test data
- Calculates mean absolute SHAP value for each feature across folds
- Handles multi-class classification by averaging across classes
- One-hot encodes categorical features and aggregates importance

**Use case:** Feature selection with interpretable importance scores. SHAP values explain how each feature contributes to predictions.

**Requirements:** Requires `shap` package: `pip install shap`

**Performance:** Fast for tree models, slower for others. Use `shap_samples` to limit computation on large datasets.

---

#### `step_select_permutation(outcome, model, threshold=None, top_n=None, top_p=None, n_repeats=10, scoring=None, cv_folds=5, cv_type='timeseries', cv_gap=0, random_state=None, n_jobs=-1)`
Permutation importance-based feature selection with time series CV support (model-agnostic).

**Parameters:**
- `outcome` (str): Outcome variable name (required)
- `model` (object): **UNFITTED** sklearn-compatible model (fitted automatically during prep)
- `threshold/top_n/top_p` (specify ONE): Selection mode
  - `threshold` (float): Keep features with importance >= threshold
  - `top_n` (int): Keep top N features by importance
  - `top_p` (float): Keep top proportion (0-1) of features
- `n_repeats` (int): Number of permutations per feature per CV fold (default: 10)
- `scoring` (str or callable): Scoring metric (None = use model's default scorer)
  - Examples: 'neg_mean_squared_error', 'r2', 'accuracy', 'roc_auc'
- `cv_folds` (int): Number of cross-validation folds (default: 5)
- `cv_type` (str): Type of cross-validation (default: 'timeseries')
  - `'timeseries'`: TimeSeriesSplit (default, prevents temporal leakage)
  - `'blocked'`: BlockedTimeSeriesSplit with gap between train/test
  - `'kfold'`: Standard KFold (use only for non-time-series data)
- `cv_gap` (int): Gap between train and test sets for 'blocked' cv_type (default: 0)
- `random_state` (int or None): Random seed for permutations and CV splits
- `n_jobs` (int): Number of parallel jobs (-1 = use all cores)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
from sklearn.ensemble import RandomForestRegressor

# Create UNFITTED model
rf = RandomForestRegressor(n_estimators=100, random_state=42)

# Default: Time series CV to prevent temporal leakage
.step_select_permutation(
    outcome='price',
    model=rf,
    top_n=15,
    n_repeats=10,
    n_jobs=-1
)

# Blocked time series CV with gap (for highly correlated series)
.step_select_permutation(
    outcome='sales',
    model=rf,
    top_n=10,
    cv_type='blocked',
    cv_gap=7,  # 7-day gap between train and test
    cv_folds=5
)

# Standard k-fold (for non-time-series data)
.step_select_permutation(
    outcome='target',
    model=rf,
    top_p=0.4,
    cv_type='kfold',
    random_state=42
)
```

**How it works:**
- Uses cross-validation to prevent data leakage during importance estimation
- For each CV fold: trains model on training data, computes permutation importance on test data
- Averages importance scores across all folds for robust estimates
- Shuffles each feature and measures performance drop
- Larger drop = more important feature
- Model-agnostic: works with any sklearn-compatible model

**Time Series CV (Default):**
By default, uses `TimeSeriesSplit` which respects temporal ordering. Each fold's test set comes after its training set chronologically. This prevents temporal data leakage and ensures importance estimates are realistic for forecasting tasks.

**Use case:** Model-agnostic feature importance. Works with any model type (linear, tree, SVM, neural networks, etc.). The time series CV default makes it ideal for forecasting applications.

**Performance:** Computationally expensive - runs `cv_folds × n_repeats × n_features` model evaluations. Use parallel execution (`n_jobs=-1`) for large datasets.

**Comparison with SHAP:**
- **SHAP:** Game theory-based, explains individual predictions, faster for tree models
- **Permutation:** Simpler concept, model-agnostic, slower but works with any model

---

### Feature-Engine Selection Steps

These selection steps use feature-engine library for supervised discretization, outlier handling, and intelligent correlation-based selection.

#### `step_dt_discretiser(outcome, columns=None, cv=3, scoring='neg_mean_squared_error', regression=True, random_state=None)`
Discretize continuous variables using decision tree splits optimized for predicting the outcome.

**Algorithm:**
Uses DecisionTreeDiscretiser to bin numeric variables based on decision tree splits:
- Fits decision tree to predict outcome from each continuous feature
- Uses CV to find optimal tree complexity
- Bin boundaries are tree split points
- Creates discrete intervals optimized for outcome prediction

**Parameters:**
- `outcome` (str): Outcome variable name
- `columns` (selector or None): Columns to discretize (None = all numeric except outcome)
- `cv` (int): Cross-validation folds (default: 3)
- `scoring` (str): Scoring metric - regression ('neg_mean_squared_error', 'r2') or classification ('roc_auc', 'f1', 'accuracy')
- `regression` (bool): True for regression tree, False for classification tree (default: True)
- `random_state` (int or None): Random seed

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Discretize numeric features for regression
.step_dt_discretiser(
    outcome='target',
    columns=['age', 'income', 'credit_score'],
    cv=5
)

# Classification with specific scoring
.step_dt_discretiser(
    outcome='species',
    regression=False,
    scoring='roc_auc',
    cv=10
)

# Auto-discretize all numeric predictors
.step_dt_discretiser(
    outcome='price'
)
```

**Use case:** Supervised binning that preserves relationship with outcome. Better than equal-width/equal-frequency binning for predictive modeling.

**Requires:** `feature-engine` package
**Creates:** Replaces continuous columns with discrete bins (categories)

---

#### `step_winsorizer(columns=None, capping_method='iqr', tail='both', fold=1.5, quantiles=None)`
Cap extreme values using Winsorization (outlier capping).

**Algorithm:**
Replaces outliers with less extreme values at specified thresholds:
- **IQR method**: Caps at Q1 - fold×IQR and Q3 + fold×IQR
- **Gaussian method**: Caps at mean ± fold×std
- **Quantiles method**: Caps at specified quantiles
Learns capping values from training data, applies same bounds to test data.

**Parameters:**
- `columns` (selector or None): Columns to winsorize (None = all numeric)
- `capping_method` (str): 'iqr', 'gaussian', or 'quantiles'
- `tail` (str): 'right' (upper only), 'left' (lower only), or 'both'
- `fold` (float): Multiplier for IQR (1.5 = standard) or std for gaussian (default: 1.5)
- `quantiles` (tuple or None): (lower, upper) quantiles for 'quantiles' method (e.g., (0.05, 0.95))

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Standard IQR winsorization (1.5×IQR)
.step_winsorizer(
    columns=['income', 'age'],
    capping_method='iqr',
    fold=1.5
)

# Quantile-based capping (5th and 95th percentile)
.step_winsorizer(
    capping_method='quantiles',
    quantiles=(0.05, 0.95)
)

# Upper tail only using gaussian (mean + 3σ)
.step_winsorizer(
    columns=['score'],
    capping_method='gaussian',
    tail='right',
    fold=3.0
)
```

**Use case:** Reduce impact of outliers without removing observations. Preserves sample size while making models more robust.

**Requires:** `feature-engine` package
**Note:** Preserves all observations (unlike outlier removal)

---

#### `step_outlier_trimmer(columns=None, capping_method='iqr', tail='both', fold=1.5, quantiles=None)`
Remove observations containing outliers.

**Algorithm:**
Identifies and removes rows with outlier values:
- Uses same detection methods as Winsorizer (IQR, Gaussian, Quantiles)
- Removes entire row if ANY selected column contains outlier
- Outlier thresholds learned from training data

**Parameters:**
- `columns` (selector or None): Columns to check for outliers (None = all numeric)
- `capping_method` (str): 'iqr', 'gaussian', or 'quantiles' detection method
- `tail` (str): 'right', 'left', or 'both' tails to check
- `fold` (float): IQR multiplier or std multiplier (default: 1.5)
- `quantiles` (tuple or None): (lower, upper) quantiles for 'quantiles' method

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove rows with IQR outliers
.step_outlier_trimmer(
    columns=['income', 'age'],
    capping_method='iqr',
    fold=1.5
)

# Remove extreme upper values only
.step_outlier_trimmer(
    columns=['score'],
    capping_method='gaussian',
    tail='right',
    fold=3.0
)

# Quantile-based trimming
.step_outlier_trimmer(
    capping_method='quantiles',
    quantiles=(0.01, 0.99)
)
```

**Use case:** Aggressive outlier handling for clean training data. Use with caution on test data (may remove valid observations).

**Requires:** `feature-engine` package
**Warning:** Modifies row count - use early in recipe pipeline to avoid index misalignment

---

#### `step_dt_features(outcome, columns=None, features_to_combine=None, cv=3, scoring='neg_mean_squared_error', regression=True, random_state=None)`
Create new features using decision tree leaf membership.

**Algorithm:**
Uses DecisionTreeFeatures to create engineered features:
- Fits decision trees on feature combinations
- Each tree leaf becomes a binary feature
- Features capture non-linear interactions between inputs
- Optimized via CV for predicting outcome

**Parameters:**
- `outcome` (str): Outcome variable name
- `columns` (selector or None): Columns to use (None = all numeric except outcome)
- `features_to_combine` (int or None): Number of feature combinations (None = all possible, can be expensive)
- `cv` (int): Cross-validation folds (default: 3)
- `scoring` (str): Scoring metric for regression or classification
- `regression` (bool): True for regression, False for classification (default: True)
- `random_state` (int or None): Random seed

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Create decision tree features for regression
.step_dt_features(
    outcome='price',
    features_to_combine=5,
    cv=5
)

# Classification with limited combinations
.step_dt_features(
    outcome='species',
    columns=['sepal_length', 'sepal_width'],
    regression=False,
    features_to_combine=3
)

# All possible combinations (computationally expensive)
.step_dt_features(
    outcome='target'
)
```

**Use case:** Automatic non-linear feature engineering. Captures complex interactions between features using tree-based transformations.

**Requires:** `feature-engine` package
**Performance:** Can be slow with many features. Use `features_to_combine` to limit complexity.
**Creates:** Multiple binary indicator columns (original_col_tree_N)

---

#### `step_select_smart_corr(outcome, columns=None, threshold=0.8, method='pearson', selection_method='variance')`
Intelligent correlation-based feature selection keeping most predictive features.

**Algorithm:**
Smart correlation selection that considers relationship with outcome:
1. Identifies correlated feature groups (correlation > threshold)
2. Within each group, selects one feature to keep based on selection_method:
   - **variance**: Keep feature with highest variance
   - **cardinality**: Keep categorical with most categories
   - **model_performance**: Keep feature most correlated with outcome

**Parameters:**
- `outcome` (str): Outcome variable name
- `columns` (selector or None): Columns to consider (None = all numeric except outcome)
- `threshold` (float): Correlation threshold (0-1, default: 0.8)
- `method` (str): 'pearson', 'spearman', or 'kendall' correlation
- `selection_method` (str): 'variance', 'cardinality', or 'model_performance'

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove highly correlated features, keep most predictive
.step_select_smart_corr(
    outcome='target',
    threshold=0.9,
    selection_method='model_performance'
)

# Variance-based selection
.step_select_smart_corr(
    columns=['feature1', 'feature2', 'feature3'],
    threshold=0.85,
    method='spearman',
    selection_method='variance'
)

# Conservative threshold
.step_select_smart_corr(
    outcome='price',
    threshold=0.95,
    method='pearson'
)
```

**Use case:** Smarter than simple correlation filtering. Reduces multicollinearity while preserving predictive power by considering outcome relationship.

**Requires:** `feature-engine` package

---

#### `step_select_psi(columns=None, threshold=0.25, bins=10, strategy='equal_frequency')`
Remove features with high Population Stability Index (PSI) indicating distribution shift.

**Algorithm:**
Detects features with significant distribution changes between train and test:
1. Splits training data to estimate train/test distributions
2. Discretizes features into bins
3. Calculates PSI: Σ (% test - % train) × ln(% test / % train)
4. Removes features with PSI > threshold
- PSI < 0.1: No significant change
- PSI 0.1-0.25: Moderate change
- PSI > 0.25: Significant change (drop)

**Parameters:**
- `columns` (selector or None): Columns to check (None = all numeric)
- `threshold` (float): PSI threshold for dropping features (default: 0.25)
- `bins` (int): Number of bins for discretization (default: 10)
- `strategy` (str): 'equal_frequency' or 'equal_width' binning

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove features with significant drift
.step_select_psi(
    threshold=0.25,
    bins=10
)

# More conservative threshold
.step_select_psi(
    columns=['feature1', 'feature2'],
    threshold=0.15,
    strategy='equal_width'
)

# Fine-grained binning
.step_select_psi(
    threshold=0.2,
    bins=20
)
```

**Use case:** Detect and remove features with data drift. Critical for production models where train/test distributions may shift over time.

**Requires:** `feature-engine` package
**Note:** Requires sufficient data in both splits for reliable PSI estimation

---

xs## Advanced Selection Steps

These advanced selection methods provide statistical, model-based, and time series-specific feature selection beyond basic filtering.

#### `step_vif(threshold=10.0, columns=None, outcome=None, method='standard')`
Remove features with high Variance Inflation Factor (multicollinearity detection).

**Parameters:**
- `threshold` (float): VIF threshold — features above this are removed (default: 10.0)
- `columns` (list, str, or None): Columns to check (None = all numeric predictors)
- `outcome` (str or None): Outcome column to exclude from VIF calculation
- `method` (str): `'standard'` (default) or `'ts'` — use `'ts'` for time-series data to apply HAC-corrected VIF (Newey-West covariance), which prevents lag features from being spuriously removed due to autocorrelation-inflated VIF scores

**Algorithm:**
Iteratively calculates VIF for each feature and removes the one with highest VIF until all remaining features have VIF ≤ threshold.  When `method='ts'`, each auxiliary regression uses `cov_type='HAC'` (Newey-West with auto lag selection), so VIF = 1/(1 - R²_HAC).

**VIF Interpretation:**
- VIF = 1: No correlation with other features
- VIF = 1-5: Moderate correlation (acceptable)
- VIF = 5-10: High correlation (concerning)
- VIF > 10: Severe multicollinearity (remove)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Standard VIF for cross-sectional data
.step_vif(threshold=10.0, outcome='target')

# HAC-corrected VIF for time-series (recommended after step_lag / step_rolling)
.step_vif(threshold=5.0, outcome='target', method='ts')

# Specific columns only
.step_vif(threshold=10.0, columns=['x1', 'x2', 'x3'], outcome='y')
```

**Use case:** Remove redundant features before linear regression; use `method='ts'` when the dataset contains lag or rolling features, as autocorrelation inflates standard VIF causing legitimate TS predictors to be discarded.

**Note:** VIF requires at least 2 features; outcome column is always preserved

---

#### `step_pvalue(outcome, threshold=0.05, model_type='linear', fdr_method='by', columns=None)`
Select features based on statistical significance (p-values from regression), with optional FDR correction.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `threshold` (float): P-value threshold - keep features with adjusted p < threshold (default: 0.05)
- `model_type` (str): Regression type - `'linear'` (OLS) or `'logistic'` (default: `'linear'`)
- `fdr_method` (str or None): False discovery rate correction method (default: `'by'`)
  - `'by'` (**default**): Benjamini-Yekutieli — valid under arbitrary test-statistic dependence; recommended for correlated predictors and time series
  - `'bh'`: Benjamini-Hochberg — slightly less conservative, valid only under independence or positive dependence (deprecated, emits `DeprecationWarning`)
  - `None`: No FDR correction — applies `threshold` directly to raw p-values
- `columns` (list, str, or None): Columns to test (None = all numeric predictors)

**Algorithm:**
1. Fits statsmodels regression (OLS or Logit) with all features
2. Extracts p-values for each coefficient
3. Applies BY-FDR correction (or BH, or none) to control for multiple comparisons
4. Keeps features with adjusted p-value < threshold; fallback keeps at least 1 feature

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep significant features with BY-FDR correction (default, α = 0.05)
.step_pvalue(outcome='target', threshold=0.05)

# Explicit BY-FDR — same as default, use when being explicit is important
.step_pvalue(outcome='target', threshold=0.05, fdr_method='by')

# No FDR correction — raw p-value threshold
.step_pvalue(outcome='target', threshold=0.05, fdr_method=None)

# More conservative threshold
.step_pvalue(outcome='sales', threshold=0.01)

# Logistic regression for classification
.step_pvalue(outcome='diagnosis', threshold=0.05, model_type='logistic')

# Specific columns
.step_pvalue(outcome='price', threshold=0.05, columns=['x1', 'x2', 'x3'])
```

**Why BY-FDR?** Standard p-values from OLS/Logit are positively correlated when predictors are correlated (common in time series). BH assumes independence or positive dependence; BY is valid under **arbitrary** dependence and is the safer default.

**Use case:** Statistical feature selection, identify significant predictors, multiple-testing correction

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_stability(outcome, threshold=0.8, n_bootstrap=100, sample_fraction=0.5, estimator=None, n_features_per_bootstrap=None, cv_type='timeseries', block_size=None, columns=None, random_state=None)`
Bootstrap-based stability selection - select features consistently important across samples.

**IMPORTANT:** By default, uses block bootstrap (`cv_type='timeseries'`) to preserve temporal structure in time series data. Block bootstrap samples contiguous blocks of time points rather than individual observations.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `threshold` (float): Frequency threshold - keep features selected in ≥ threshold fraction of bootstraps (default: 0.8)
- `n_bootstrap` (int): Number of bootstrap samples (default: 100)
- `sample_fraction` (float): Fraction of data to use in each bootstrap sample (default: 0.5)
- `estimator` (sklearn model or None): Base estimator (default: RandomForestRegressor)
- `n_features_per_bootstrap` (int or None): Features to select per bootstrap (None = half of features)
- `cv_type` (str, default='timeseries'): Type of bootstrap sampling
  - `'timeseries'`: Block bootstrap (default, preserves temporal structure)
  - `'blocked'`: Block bootstrap with gap between blocks
  - `'kfold'`: Standard random bootstrap (use only for non-time-series data)
- `block_size` (int or None): Size of blocks for block bootstrap (None = auto-calculated as n^(1/3))
- `columns` (list, str, or None): Columns to consider (None = all numeric predictors)
- `random_state` (int or None): Random seed for reproducibility

**Algorithm:**
1. Generate n_bootstrap bootstrap samples (using block bootstrap for time series)
2. Fit estimator on each sample
3. Select top n_features_per_bootstrap features by importance per bootstrap
4. Keep features appearing in ≥ threshold fraction of bootstraps

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Default: uses block bootstrap for time series data
.step_select_stability(
    outcome='target',
    threshold=0.8,
    n_bootstrap=100,
    random_state=42
)

# More conservative (90% threshold) with specific block size
.step_select_stability(
    outcome='sales',
    threshold=0.90,
    n_bootstrap=50,
    n_features_per_bootstrap=10,
    block_size=20,
    random_state=42
)

# Use standard bootstrap for non-time-series data
.step_select_stability(
    outcome='price',
    threshold=0.70,
    cv_type='kfold',
    random_state=42
)
```

**Use case:** Robust feature selection, identify consistently important features

**Performance:** Computationally expensive - fits n_bootstrap models. Reduce n_bootstrap for speed.

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_lofo(outcome, threshold=None, top_n=None, top_p=None, estimator=None, cv_folds=5, cv_type='timeseries', cv_gap=0, scoring=None, embargo=0, feature_groups=None, columns=None, random_state=None)`
Leave-One-Feature-Out importance - measure performance drop when each feature is removed.

**IMPORTANT:** By default, uses time series CV (`cv_type='timeseries'`) to prevent temporal data leakage when working with time series data.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `threshold` (float or None): Minimum importance - keep features with importance ≥ threshold
- `top_n` (int or None): Keep top N features by importance
- `top_p` (float or None): Keep top proportion of features (0-1)
- `estimator` (sklearn model or None): Base estimator (default: RandomForestRegressor)
- `cv_folds` (int, default=5): Number of cross-validation folds
- `cv_type` (str, default='timeseries'): Type of cross-validation
  - `'timeseries'`: TimeSeriesSplit (default, prevents temporal leakage)
  - `'blocked'`: BlockedTimeSeriesSplit with gap between train/test
  - `'kfold'`: Standard KFold (use only for non-time-series data)
- `cv_gap` (int, default=0): Gap between train and test sets for 'blocked' cv_type
- `scoring` (str or None): Metric for evaluation (None = model's default)
- `embargo` (int, default=0): Number of rows to drop on each side of every train/test fold boundary. Prevents autocorrelation leakage when adjacent observations in different folds are temporally correlated. Typical: 1–5× the autocorrelation horizon of the data.
- `feature_groups` (dict or None): Group correlated features for joint LOFO evaluation. Format: `{'group_name': ['col_a', 'col_b'], ...}`. Ungrouped features are evaluated per-feature. The group's joint importance is split equally among its members.
- `columns` (list, str, or None): Columns to consider (None = all numeric predictors)
- `random_state` (int or None): Random seed

**Algorithm:**
1. Calculate baseline CV score with all features
2. For each feature (or feature group):
   - Remove feature / group
   - Calculate CV score without it (with embargo rows dropped at fold boundaries)
   - Importance = baseline_score - lofo_score
3. Select features by threshold, top_n, or top_p

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Default: uses time series CV to prevent data leakage
.step_select_lofo(
    outcome='target',
    top_n=10,
    random_state=42
)

# With embargo to prevent autocorrelation leakage across folds
.step_select_lofo(
    outcome='target',
    top_n=10,
    embargo=5,          # drop 5 rows at each fold boundary
    random_state=42
)

# Group correlated features for joint LOFO evaluation
.step_select_lofo(
    outcome='sales',
    top_n=5,
    feature_groups={
        'price_cluster': ['price', 'discount', 'margin'],
        'weather':       ['temp', 'rain'],
    },
    embargo=3,
    random_state=42
)

# Use blocked CV with gap for stronger temporal separation
.step_select_lofo(
    outcome='sales',
    threshold=0.01,
    cv_type='blocked',
    cv_gap=5,
    embargo=5,
    scoring='neg_mean_squared_error',
    random_state=42
)

# Use kfold for non-time-series data
from sklearn.linear_model import Ridge
.step_select_lofo(
    outcome='price',
    top_n=15,
    cv_type='kfold',
    estimator=Ridge(alpha=1.0),
    random_state=42
)
```

**Why embargo?** Without an embargo, the last observation of a training fold and the first observation of the test fold are adjacent in time. For autocorrelated data (e.g., daily returns, weather), this adjacency contaminates LOFO importance scores — the model "leaks" information across the fold boundary. Setting `embargo=k` removes `k` rows from the end of each training fold and/or beginning of each test fold.

**Why feature_groups?** Correlated predictors (e.g., a cluster of price-related features) can individually appear unimportant under LOFO when one is removed but the others compensate. Evaluating the group jointly bypasses this masking effect.

**Use case:** Model-agnostic feature importance, identify impactful features, autocorrelated time series

**Performance:** Very expensive - fits (n_features + 1) × cv models. Use smaller cv for speed.

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_granger(outcome, max_lag=5, test='ssr_ftest', alpha=0.05, bidirectional=False, columns=None, skip=False, id=None)`
Granger causality test - select features that Granger-cause the outcome (time series).

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `max_lag` (int): Maximum lag to test (default: 5)
- `test` (str): `'ssr_ftest'` (default), `'ssr_chi2test'`, `'lrtest'` or `'params_ftest'`
- `alpha` (float): Significance level (default: 0.05)
- `bidirectional` (bool): Also test the outcome → feature direction and flag feedback (default: False)
- `columns` (list, str, or None): Columns to test (None = all numeric predictors)

**Algorithm:**
1. For each feature:
   - Run Granger causality test with outcome
   - Test lags from 1 to max_lag
   - Check if any lag has p-value < alpha
2. Keep features that Granger-cause outcome at any lag

**Granger Causality:**
Tests if past values of X help predict Y beyond Y's own history.
- X Granger-causes Y: Past X improves Y prediction
- Does NOT imply true causation

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic Granger test
.step_select_granger(
    outcome='sales',
    max_lag=7,
    alpha=0.05
)

# Bidirectional testing (flag feedback loops)
.step_select_granger(
    outcome='stock_price',
    max_lag=10,
    bidirectional=True
)

# Likelihood-ratio test
.step_select_granger(outcome='demand', max_lag=30, test='lrtest')
```

**Use case:** Time series feature selection, identify leading indicators

**Requirements:** Requires statsmodels package

**Note:** This is a supervised step designed for time series data - requires outcome during prep()

---

#### `step_select_stepwise(outcome, direction='both', criterion='aic', columns=None)`
Stepwise feature selection using information criteria (AIC/BIC).

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `direction` (str): Selection direction - 'forward', 'backward', or 'both' (default: 'both')
- `criterion` (str): Information criterion - 'aic' or 'bic' (default: 'aic')
- `columns` (list, str, or None): Columns to consider (None = all numeric predictors)

**Algorithm:**
- **Forward:** Start empty, add features that improve criterion
- **Backward:** Start full, remove features that improve criterion
- **Both:** Alternates forward addition and backward elimination

**AIC vs BIC:**
- **AIC:** More features selected (less penalty)
- **BIC:** Fewer features selected (stronger penalty for complexity)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Bidirectional stepwise with AIC
.step_select_stepwise(
    outcome='target',
    direction='both',
    criterion='aic'
)

# Forward selection only
.step_select_stepwise(
    outcome='sales',
    direction='forward',
    criterion='bic'
)

# Backward elimination with BIC (more conservative)
.step_select_stepwise(
    outcome='price',
    direction='backward',
    criterion='bic'
)

# Specific columns
.step_select_stepwise(
    outcome='revenue',
    direction='both',
    columns=['x1', 'x2', 'x3', 'x4'],
    criterion='aic'
)
```

**Use case:** Classic statistical feature selection, model selection

**Performance:** Can be slow for many features (tests many model combinations)

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_probe(outcome, n_probes=10, threshold_percentile=100, estimator=None, random_state=None, columns=None)`
Probe feature selection - use random features to determine importance threshold.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `n_probes` (int): Number of random probe features to create (default: 10)
- `threshold_percentile` (int): Percentile of probe importances for threshold (default: 100 = max)
- `estimator` (sklearn model or None): Base estimator (default: RandomForestRegressor)
- `random_state` (int or None): Random seed
- `columns` (list, str, or None): Columns to consider (None = all numeric predictors)

**Algorithm:**
1. Create n_probes random features by permuting existing features
2. Fit estimator on real + probe features
3. Calculate feature importances
4. Set threshold = percentile of probe importances
5. Keep real features with importance > threshold

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Use maximum probe importance as threshold
.step_select_probe(
    outcome='target',
    n_probes=10,
    threshold_percentile=100,  # Max probe importance
    random_state=42
)

# More lenient (95th percentile)
.step_select_probe(
    outcome='sales',
    n_probes=20,
    threshold_percentile=95,
    random_state=42
)

# Custom estimator
from sklearn.ensemble import GradientBoostingRegressor
.step_select_probe(
    outcome='price',
    n_probes=10,
    threshold_percentile=100,
    estimator=GradientBoostingRegressor(n_estimators=100),
    random_state=42
)

# Specific columns
.step_select_probe(
    outcome='revenue',
    n_probes=15,
    columns=['x1', 'x2', 'x3', 'x4', 'x5'],
    random_state=42
)
```

**Use case:** Data-driven threshold selection, robust to importance scale

**Interpretation:** Features more important than random noise are kept

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_autocorr_filter(outcome, threshold=0.1, max_lag_ccf=5)`
Remove features whose ACF (autocorrelation function) profile doesn't match the target's temporal dynamics.

**Parameters:**
- `lags` (List[int], default=[1,2,3]): Lags to compute ACF at
- `threshold` (float, default=0.5): Minimum Pearson correlation between feature ACF and target ACF
- `method` (str, default='pearson'): Correlation method — `'pearson'` or `'spearman'`

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe("sales ~ .", data)
    .step_select_autocorr_filter(outcome='sales', threshold=0.6, max_lag_ccf=14)
)
```

**Best for:** Time series data; removes predictors with unrelated temporal dynamics.

---

#### `step_select_ts_stability(outcome, base_step, cv_folds=5, initial=100, assess=20, frequency_threshold=0.6, pool_mode='independent', columns=None)`
Wraps any supervised selection step and retains only features selected consistently across rolling time-series CV folds. Features below the frequency threshold are discarded as unstable.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `base_step`: Any supervised selection step instance (e.g., `StepSelectFoldAwareImportance(outcome='y')`)
- `cv_folds` (int, default=5): Number of rolling CV folds
- `initial` (int or str, default=100): Initial training window size (rows or pandas offset string like `'2 years'`)
- `assess` (int or str, default=20): Assessment window size per fold
- `frequency_threshold` (float, default=0.6): Fraction of folds a feature must be selected in to be retained
- `pool_mode` (str, default=`'independent'`): `'independent'` — each fold runs base_step independently; `'pooled'` — fit base_step once on all folds then evaluate frequency
- `columns` (list or None): Restrict stability tracking to these columns (None = all predictors)

**Attributes (post-prep):** `selection_frequencies` (dict: feature → fraction), `_effective_threshold`

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from py_recipes.steps.ts_stability_selection import StepSelectTsStability
from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance

rec = (
    recipe("y ~ .", data)
    .step_select_ts_stability(
        outcome='y',
        base_step=StepSelectFoldAwareImportance(outcome='y', n_features_to_select=10),
        cv_folds=5,
        frequency_threshold=0.6,
    )
)
```

**FoldContext:** Threshold automatically tightens for early (data-scarce) folds when used inside `fit_resamples` or `tune_grid`.

---

#### `step_select_fold_aware_importance(outcome, method='permutation', guard='inner_cv', n_splits=3, holdout_frac=0.2, threshold=0.0, n_features_to_select=None, estimator=None, random_state=None)`
Leakage-safe feature importance for time series. Splits the training fold chronologically before evaluating importance, preventing the importance estimate from seeing any data the model will be validated on.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `method` (str, default=`'permutation'`): Importance method — `'permutation'`, `'shap'`, or `'rf_importance'`
- `guard` (str, default=`'inner_cv'`): Leakage guard — `'inner_cv'` (inner time-series CV with `n_splits` folds) or `'holdout'` (chronological holdout of `holdout_frac` at the end of each fold)
- `n_splits` (int, default=3): Number of inner CV folds when `guard='inner_cv'`
- `holdout_frac` (float, default=0.2): Fraction of training data held out when `guard='holdout'`
- `threshold` (float, default=0.0): Minimum importance score; features at or below this are removed
- `n_features_to_select` (int or None): Keep exactly this many top features (overrides `threshold`)
- `estimator`: sklearn-compatible estimator (default: RandomForestRegressor)
- `random_state` (int, optional): Random seed

**Attributes (post-prep):** `_importances` (dict: feature → importance), `_selected_features`

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe("y ~ .", data)
    # Inner 3-fold CV to evaluate importance — recommended default
    .step_select_fold_aware_importance(outcome='y', guard='inner_cv', n_features_to_select=15)
)

# Holdout mode: chronological 20% holdout
rec = (
    recipe("y ~ .", data)
    .step_select_fold_aware_importance(outcome='y', guard='holdout', holdout_frac=0.2)
)
```

**FoldContext:** Holdout boundary aligns to `as_of_date` in vintage backtests — prevents look-ahead leakage.

---

#### `step_select_block_permutation(outcome, feature_groups=None, block_size='auto', n_repeats=30, threshold=0.0, n_features_to_select=None, fdr_method='by', alpha=0.1, estimator=None, scoring='neg_mean_squared_error', cv_splitter=None, random_state=None)`
Block permutation importance for time series — shuffles contiguous blocks to preserve autocorrelation structure. Supports grouped permutation (for correlated feature clusters), FDR-controlled selection, and stability assessment across CV folds.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**) — extracted internally from the full DataFrame passed to `prep()`
- `n_features_to_select` (int or None): Keep exactly this many features (or feature groups)
- `threshold` (float, default=0.0): Keep a feature (group) when its mean importance is above this value
- `block_size` (int or `'auto'`, default=`'auto'`): Size of contiguous blocks shuffled during permutation. `'auto'` estimates the block size from the data (see the class docstring for the `arch` dependency)
- `n_repeats` (int, default=30): Permutation repeats per feature / group
- `estimator` (sklearn-compatible estimator or None): Model used to score the permutations
- `scoring` (str, default=`'neg_mean_squared_error'`): sklearn scoring string
- `fdr_method` (str or None, default=`'by'`): FDR correction applied to block-PIMP permutation p-values
  - `'by'` (**default**): Benjamini-Yekutieli — recommended for correlated/dependent features
  - `'bh'`: Benjamini-Hochberg
  - `None`: No FDR correction; use `threshold` directly on raw importance scores
- `alpha` (float, default=0.10): FDR significance level (must be in (0, 1]). Used when `fdr_method` is not None.
- `feature_groups` (dict, `'auto'`, or None):
  - `dict`: `{'group_name': ['col_a', 'col_b'], ...}` — permute and score group columns jointly
  - `'auto'`: Auto-detect clusters via Spearman rank correlation + agglomerative clustering (distance threshold 0.3, i.e. |ρ| ≥ 0.7 within cluster). Requires `scipy`.
  - `None` (default): Per-feature permutation (backward-compatible singleton groups)
- `cv_splitter` (sklearn CV splitter or None): If provided, computes per-fold importances for stability analysis. Populates `stability_` and `fold_importances_`.
- `random_state` (int or None): Random seed

**Attributes (post-prep):**
- `_importances` (dict): Mean importance per feature / group
- `_effective_block_size` (int): Block size actually used (may differ from `block_size` when FoldContext auto-scales it)
- `_resolved_groups` (dict): Final group → [column list] mapping (populated for `'auto'` and explicit groups)
- `_pvalues` (dict or None): BY/BH-adjusted p-values per group (None when `fdr_method=None`)
- `_selected_features` (list): Feature columns retained after selection
- `stability_` (dict or None): When `cv_splitter` provided — `{'phi_hat': float, 'ci_lo': float, 'ci_hi': float, 'passes_gate': bool}` (Nogueira-Brown φ stability index)
- `fold_importances_` (pd.DataFrame or None): Shape `(n_groups, n_folds)` when `cv_splitter` provided

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Basic: weekly blocks for daily time series
rec = (
    recipe("y ~ .", data)
    .step_select_block_permutation(
        outcome='y',
        n_features_to_select=10,
        block_size=7,
    )
)

# BY-FDR controlled selection (recommended default)
rec = (
    recipe("y ~ .", data)
    .step_select_block_permutation(
        outcome='y',
        fdr_method='by',
        alpha=0.10,
        block_size=7,
        n_repeats=10,
    )
)

# Auto-detect correlated feature clusters, then select by group
from sklearn.model_selection import TimeSeriesSplit
rec = (
    recipe("y ~ .", data)
    .step_select_block_permutation(
        outcome='y',
        feature_groups='auto',   # Spearman clustering (requires scipy)
        n_features_to_select=5,
        block_size=7,
        n_repeats=10,
    )
)

# Explicit feature groups (for domain knowledge clusters)
rec = (
    recipe("y ~ .", data)
    .step_select_block_permutation(
        outcome='y',
        feature_groups={
            'price_cluster': ['price', 'discount'],
            'weather':       ['temp', 'rain'],
        },
        fdr_method='by',
        alpha=0.05,
        block_size=5,
    )
)

# With stability assessment across CV folds
from sklearn.model_selection import TimeSeriesSplit
rec = (
    recipe("y ~ .", data)
    .step_select_block_permutation(
        outcome='y',
        block_size=7,
        n_repeats=5,
        cv_splitter=TimeSeriesSplit(n_splits=5),
        random_state=42,
    )
)
# After prep:  step.stability_['phi_hat'], step.fold_importances_
```

**Why grouped permutation?** Permuting a single feature from a highly correlated cluster leaves the cluster signal intact (other cluster members compensate), making the feature appear unimportant. Permuting the whole cluster simultaneously reveals its true joint importance.

**Why BY-FDR on permutation p-values?** Block-PIMP p-values for correlated features are positively dependent. BY-FDR is valid under arbitrary dependence and controls the false discovery rate more reliably than BH for typical predictor correlation structures.

**FoldContext:** `block_size` scales proportionally to fold training length — prevents over-permutation on short early vintage folds.

---

#### `step_select_purged_background_shap(outcome, n_background=256, embargo_rows=0, background_mode='expanding', rolling_window=500, feature_perturbation='interventional', threshold=0.0, n_features_to_select=None, estimator=None, cv_splitter=None, random_state=None)`
Purged background SHAP importance — computes SHAP values using a time-purged background dataset to prevent look-ahead contamination. Uses SHAP's TreeExplainer on a tree-based estimator.

**Requires:** `pip install shap`

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `n_background` (int, default=256): Number of background samples drawn from the purged background set
- `embargo_rows` (int, default=0): Rows dropped from the end of the training fold before the background is sampled (match the CV embargo)
- `background_mode` (str, default=`'expanding'`): `'expanding'` or `'rolling'`
- `rolling_window` (int, default=500): Background pool size when `background_mode='rolling'`
- `feature_perturbation` (str, default=`'interventional'`): `'interventional'` or `'tree_path_dependent'`. **`'auto'` is forbidden** (removed to prevent silent fallback to non-interventional SHAP).
- `threshold` (float, default=0.0): Minimum mean |SHAP| to retain a feature
- `n_features_to_select` (int or None): Keep exactly this many top features
- `estimator` (sklearn tree estimator or None): Model whose SHAP values are computed
- `cv_splitter` (time-series CV splitter or None): Optional, for per-fold stability diagnostics
- `random_state` (int or None): Random seed

**Attributes (post-prep):**
- `_importances` (dict): Mean |SHAP| per feature
- `_selected_features` (list): Retained feature names

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Default: purged background SHAP with tree model
from sklearn.ensemble import RandomForestRegressor
rec = (
    recipe("y ~ .", data)
    .step_select_purged_background_shap(
        outcome='y',
        estimator=RandomForestRegressor(n_estimators=100, random_state=42),
        n_features_to_select=10,
        embargo_rows=5,
    )
)

# Rolling background pool instead of an expanding one
rec = (
    recipe("y ~ .", data)
    .step_select_purged_background_shap(
        outcome='y',
        background_mode='rolling',
        rolling_window=500,
        n_features_to_select=10,
        embargo_rows=5,
    )
)
```

**Why purged background?** Standard SHAP uses background samples drawn from the full training set, including observations temporally adjacent to test points. For time series, those "future-adjacent" background observations leak information. Purging removes `embargo_rows` rows before each test window, ensuring background samples are causally prior.

**Why ban `feature_perturbation='auto'`?** SHAP's `'auto'` mode silently falls back to `'tree_path_dependent'` for certain tree structures, changing the SHAP semantics without warning. Explicit `'interventional'` or `'tree_path_dependent'` is required.

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_sage(outcome, estimator=None, loss='mse', n_background=256, n_permutations=512, top_n=None, threshold=0.0, embargo_rows=0, feature_groups=None, random_state=None)`
SAGE (Shapley Additive Global importancE) feature selection — marginal-imputer-based global Shapley values that correctly handle correlated features. Unlike TreeSHAP, SAGE uses a model-agnostic permutation approach that respects feature marginals.

**Requires:** `pip install sage-importance`

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `estimator` (sklearn model or None): Fitted or unfitted estimator (default: RandomForestRegressor). SAGE calls `estimator.predict()` so any sklearn-compatible model works.
- `loss` (str, default=`'mse'`): Loss function — `'mse'` (regression) or `'cross_entropy'` (classification)
- `n_background` (int, default=256): Background dataset size used by `MarginalImputer`
- `n_permutations` (int, default=512): Number of feature permutations for estimating SAGE values
- `top_n` (int or None): Keep top N features by SAGE value
- `threshold` (float, default=0.0): Minimum SAGE value to retain a feature
- `embargo_rows` (int, default=0): Rows to remove at the train/background boundary to prevent temporal leakage in SAGE's marginal imputer
- `feature_groups` (dict or None): Group features for joint SAGE evaluation. Format: `{'group_name': ['col_a', 'col_b'], ...}`. Group SAGE value split equally among members.
- `random_state` (int or None): Random seed

**Attributes (post-prep):**
- `_importances` (dict): SAGE value per feature
- `_selected_features` (list): Retained feature names

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Basic SAGE selection (requires: pip install sage-importance)
rec = (
    recipe("y ~ .", data)
    .step_select_sage(
        outcome='y',
        top_n=10,
        n_background=256,
        n_permutations=512,
        random_state=42,
    )
)

# With embargo for time series
from sklearn.ensemble import GradientBoostingRegressor
rec = (
    recipe("y ~ .", data)
    .step_select_sage(
        outcome='y',
        estimator=GradientBoostingRegressor(n_estimators=100),
        top_n=10,
        embargo_rows=5,
        n_background=200,
        random_state=42,
    )
)

# Classification with grouped features
rec = (
    recipe("churn ~ .", data)
    .step_select_sage(
        outcome='churn',
        loss='cross_entropy',
        feature_groups={'engagement': ['logins', 'pages', 'time_on_site']},
        top_n=5,
        random_state=42,
    )
)
```

**Why SAGE over SHAP?** SHAP (particularly TreeSHAP) computes conditional expectations over observed data, which can assign spurious importance to correlated features. SAGE uses a model-agnostic marginal imputer: features are masked by sampling from their marginal (not conditional) distribution — avoiding spurious correlation-driven importance inflation.

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_hsic_lasso(n_features=10, B=0, M=1, kernel='Gaussian')`
HSIC Lasso feature selection — detects nonlinear dependencies missed by correlation-based methods.

**Requires:** `pip install -e ".[hsic]"` (pyHSICLasso)

**Parameters:**
- `n_features` (int, default=10): Number of features to select
- `B` (int, default=0): Block size for scalable HSIC (0 = full batch)
- `M` (int, default=1): Number of permutations for block HSIC
- `kernel` (str, default='Gaussian'): `'Gaussian'` for continuous targets, `'Delta'` for discrete

**Attributes (post-prep):** `_hsic_scores` (dict: feature → HSIC score)

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe("y ~ .", data)
    .step_select_hsic_lasso(n_features=15, kernel='Gaussian', outcome='y')
)
```

**Best for:** Nonlinear relationships; when standard LASSO misses important features.

---

#### `step_select_domain_constraints(must_keep=None, forbidden=None, monotonic_increasing=None, monotonic_decreasing=None, on_violation='remove')`
Enforce domain knowledge rules on feature selection. Guarantees must-keep features are retained and forbidden features are removed. Optionally validates monotonicity constraints.

**Note:** `y` is optional — works in both supervised and unsupervised recipes. Not in `supervised_step_types`.

**Parameters:**
- `must_keep` (List[str], optional): Features always retained
- `forbidden` (List[str], optional): Features always removed
- `monotonicity` (Dict[str, str], optional): `{'feature': 'positive'|'negative'}` — monotonicity direction requirement
- `on_violation` (str, default='remove'): `'remove'`, `'warn'`, or `'error'` on monotonicity violation

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe("sales ~ .", data)
    .step_select_fold_aware_importance(n_features_to_select=20, outcome='sales')
    .step_select_domain_constraints(
        must_keep=['price', 'promo'],
        forbidden=['internal_id'],
        monotonic_decreasing=['price'],
        on_violation='warn',
    )
)
```

---

#### `step_select_for_model(outcome, model_type, top_n=20, vif_threshold=5.0)`
Model-type-aware routing — selects features using the method most appropriate for the downstream model.

**Routing logic:**
- `'tree'` → Random Forest importance
- `'linear'` → VIF-based (remove multicollinear)
- `'ts'` → ADF stationarity test
- `'neural'` → F-regression (fast univariate)
- `'unknown'` → passthrough with warning

**Parameters:**
- `model_type` (str): `'tree'`, `'linear'`, `'ts'`, `'neural'`, or `'unknown'`
- `top_n` (int, optional): Keep top N features
- `threshold` (float, optional): Importance/VIF threshold

**Attributes (post-prep):** `_strategy` (str), `_selection_info` (dict)

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe("y ~ .", data)
    .step_select_for_model(model_type='linear', vif_threshold=5.0, outcome='y')  # VIF < 5
)
```

---

#### `step_select_knockoff(fdr_level=0.1, ko_type='gaussian', statistic='lasso', seed=None)`
Knockoff-based FDR-controlled feature selection. Provides statistical guarantees on false discovery rate.

**Requires:** `pip install -e ".[knockoff]"` (knockpy)

**Parameters:**
- `fdr_level` (float, default=0.1): Target false discovery rate (e.g., 0.1 = ≤10% false positives)
- `ko_type` (str, default='gaussian'): Knockoff construction — `'gaussian'` or `'sdp'`
- `statistic` (str, default='lasso'): W-statistic type — `'lasso'`, `'ridge'`, `'dlasso'`
- `seed` (int, optional): Random seed

**Attributes (post-prep):** `_knockoff_stats` (dict: feature → W-statistic)

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe("y ~ .", data)
    .step_select_knockoff(fdr_level=0.05, ko_type='gaussian', outcome='y')
)
```

**Best for:** Regulatory or publication contexts requiring statistical FDR guarantees.

---

#### `step_select_grouped(outcome, group_col, global_step, local_step=None, min_global_features=3, min_local_features=1, pool_mode='pooled_then_prune', columns=None, skip=False, id=None)`
Two-phase panel data feature selection — pooled selection followed by optional per-group pruning.

**Parameters:**
- `outcome` (str): Outcome column name
- `group_col` (str): Name of the group/entity column (e.g., `'store_id'`)
- `global_step`: A selection step instance (e.g. `StepSelectCorr(...)`) run on the pooled data
- `local_step` (step instance or None): Optional selection step run inside each group
- `min_global_features` (int, default=3) / `min_local_features` (int, default=1): Floors on how many features are kept globally / per group
- `pool_mode` (str, default='pooled_then_prune'): `'pooled_then_prune'` or `'pooled_only'`
- `columns` (list or None): Candidate columns

**Attributes (post-prep):** `_group_selections` (dict: group → feature list), `_n_groups_processed` (int)

**Example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from py_recipes.steps.feature_selection import StepSelectCorr
rec = (
    recipe("sales ~ .", panel_data)
    .step_select_grouped(
        group_col='store_id',
        pool_mode='pooled_then_prune',
        outcome='sales',
        global_step=StepSelectCorr(outcome='sales', threshold=0.9, method='outcome'),
    )
)
# group_col is always preserved in bake() output
```

**Note:** Groups with fewer than 10 rows skip per-group pruning.

---

## Practical Selection Steps

These practical selection methods provide efficient, production-ready feature selection using regularization, statistical tests, variance filtering, and time series analysis. All steps use standard dependencies (sklearn, statsmodels, scipy) with no additional requirements.

**Use sklearn 1.2+:** The `normalize` parameter has been removed from Lasso/Ridge/ElasticNet in sklearn 1.2+. If normalization is needed, use `step_normalize()` before these steps.

### Regularization-Based Selection

#### `step_select_lasso(outcome, alpha=None, n_alphas=100, cv=5, cv_type='timeseries', cv_initial=None, cv_assess=None, cv_skip=0, cv_slice_limit=None, cv_window='expanding', threshold='mean', top_n=None, max_iter=10000, columns=None)`
Select features using Lasso (L1 regularization) regression coefficients.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `alpha` (float or None): Regularization strength. `None` (default) chooses it by cross-validation over `n_alphas` candidates; larger values = more regularization
- `n_alphas` (int): Number of alphas tried when `alpha=None` (default: 100)
- `cv` (int): Number of CV folds used to choose alpha (default: 5); `cv_type` (`'timeseries'` default), `cv_initial`, `cv_assess`, `cv_skip`, `cv_slice_limit`, `cv_window` (`'expanding'` default) shape the time-series folds
- `threshold` (float or str): Keep features with |coefficient| above this value; the default `'mean'` uses the mean |coefficient|
- `top_n` (int or None): Keep top N features by |coefficient| (default: None)
- `max_iter` (int): Maximum iterations for solver (default: 10000)
- `columns` (list, str, callable, or None): Columns to consider (default: None = all numeric predictors)

**Algorithm:**
Lasso performs automatic feature selection by shrinking coefficients to exactly zero through L1 penalty.
1. Fits Lasso regression: `minimize ||y - Xβ||² + α||β||₁`
2. Features with non-zero coefficients are selected
3. Optional filtering by threshold or top_n

**L1 Regularization:**
- **α = 0**: No regularization (OLS)
- **α small (0.001-0.1)**: Mild feature selection
- **α moderate (0.1-10)**: Aggressive feature selection
- **α large (>10)**: Very few features selected

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic Lasso selection (all non-zero coefficients)
.step_select_lasso(outcome='target', alpha=0.1)

# Top 10 features by coefficient magnitude
.step_select_lasso(outcome='sales', alpha=1.0, top_n=10)

# Threshold-based selection
.step_select_lasso(outcome='price', alpha=0.5, threshold=0.1)

# Strong regularization for aggressive selection
.step_select_lasso(outcome='revenue', alpha=10.0, top_n=5)

# Specific columns only
.step_select_lasso(
    outcome='target',
    alpha=0.1,
    columns=['x1', 'x2', 'x3', 'x4', 'x5'],
    top_n=3
)
```

**Use case:** Fast coefficient-based selection, highly correlated features, sparse solutions

**Performance:** Fast (single model fit)

**sklearn 1.2+ Note:** The `normalize` parameter is ignored. Use `step_normalize()` before this step if normalization is needed.

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_ridge(outcome, alpha=1.0, threshold=None, top_n=None, normalize=True, columns=None)`
Select features using Ridge (L2 regularization) regression coefficients.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `alpha` (float): Regularization strength (default: 1.0). Larger values = more regularization
- `threshold` (float or None): Keep features with |coefficient| ≥ threshold (default: None = all features)
- `top_n` (int or None): Keep top N features by |coefficient| (default: None)
- `normalize` (bool): Normalize features before fitting (default: True) - **Note:** Ignored in sklearn 1.2+
- `columns` (list, str, callable, or None): Columns to consider (default: None = all numeric predictors)

**Algorithm:**
Ridge provides stable coefficient estimates through L2 penalty. Unlike Lasso, Ridge does NOT zero out coefficients.
1. Fits Ridge regression: `minimize ||y - Xβ||² + α||β||²`
2. Ranks features by absolute coefficient magnitude
3. Selects features by threshold or top_n

**L2 Regularization:**
- **α = 0**: No regularization (OLS)
- **α small (0.01-1)**: Mild shrinkage
- **α moderate (1-100)**: Strong shrinkage
- **α large (>100)**: Extreme shrinkage (all coefficients near zero)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Top 15 features by Ridge coefficients
.step_select_ridge(outcome='target', alpha=1.0, top_n=15)

# Threshold-based selection
.step_select_ridge(outcome='sales', alpha=10.0, threshold=0.05)

# Mild regularization for stability
.step_select_ridge(outcome='price', alpha=0.1, top_n=20)

# Strong regularization
.step_select_ridge(outcome='revenue', alpha=100.0, threshold=0.1)
```

**Use case:** Stable coefficient ranking, multicollinear features, when feature count is needed

**Performance:** Fast (single model fit)

**sklearn 1.2+ Note:** The `normalize` parameter is ignored. Use `step_normalize()` before this step if normalization is needed.

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_elastic_net(outcome, alpha=1.0, l1_ratio=0.5, threshold=None, top_n=None, normalize=True, max_iter=1000, columns=None)`
Select features using Elastic Net (L1 + L2 regularization) regression.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `alpha` (float): Overall regularization strength (default: 1.0)
- `l1_ratio` (float): L1 vs L2 balance (default: 0.5). Range: [0, 1]
  - `l1_ratio = 1.0`: Pure Lasso (L1)
  - `l1_ratio = 0.0`: Pure Ridge (L2)
  - `l1_ratio = 0.5`: Equal L1 and L2
- `threshold` (float or None): Keep features with |coefficient| ≥ threshold (default: None = all non-zero)
- `top_n` (int or None): Keep top N features by |coefficient| (default: None)
- `normalize` (bool): Normalize features before fitting (default: True) - **Note:** Ignored in sklearn 1.2+
- `max_iter` (int): Maximum iterations for solver (default: 1000)
- `columns` (list, str, callable, or None): Columns to consider (default: None = all numeric predictors)

**Algorithm:**
Elastic Net combines Lasso and Ridge penalties for balanced feature selection.
1. Fits Elastic Net: `minimize ||y - Xβ||² + α(l1_ratio||β||₁ + (1-l1_ratio)||β||²)`
2. Balances feature selection (L1) with stability (L2)
3. Selects features by threshold or top_n

**l1_ratio Selection:**
- **0.9-1.0**: Aggressive feature selection (Lasso-like)
- **0.5-0.7**: Balanced selection and stability
- **0.1-0.3**: Mild selection, strong stability (Ridge-like)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Balanced L1/L2 (default)
.step_select_elastic_net(outcome='target', alpha=1.0, l1_ratio=0.5, top_n=10)

# Lasso-like (aggressive selection)
.step_select_elastic_net(outcome='sales', alpha=1.0, l1_ratio=0.9, top_n=5)

# Ridge-like (mild selection)
.step_select_elastic_net(outcome='price', alpha=1.0, l1_ratio=0.1, top_n=20)

# Threshold-based
.step_select_elastic_net(
    outcome='revenue',
    alpha=0.5,
    l1_ratio=0.5,
    threshold=0.05
)

# Strong regularization with balance
.step_select_elastic_net(
    outcome='demand',
    alpha=10.0,
    l1_ratio=0.5,
    top_n=8
)
```

**Use case:** Best of both worlds - feature selection with multicollinearity handling

**Performance:** Fast (single model fit)

**sklearn 1.2+ Note:** The `normalize` parameter is ignored. Use `step_normalize()` before this step if normalization is needed.

**Note:** This is a supervised step - requires outcome during prep()

---

### Statistical Selection

#### `step_select_univariate(outcome, score_func='f_regression', threshold=None, top_n=None, top_p=None, columns=None)`
Select features using univariate statistical tests.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `score_func` (str): Scoring function (default: 'f_regression')
  - **'f_regression'**: ANOVA F-test for regression (linear relationships)
  - **'f_classif'**: ANOVA F-test for classification
  - **'chi2'**: Chi-squared test (classification, non-negative features)
  - **'mutual_info_classif'**: Mutual information for classification
  - **'mutual_info_regression'**: Mutual information for regression (non-linear)
- `threshold` (float or None): Keep features with score ≥ threshold (default: None)
- `top_n` (int or None): Keep top N features by score (default: None)
- `top_p` (float or None): Keep top proportion of features (e.g., 0.5 = top 50%) (default: None)
- `columns` (list, str, callable, or None): Columns to consider (default: None = all numeric predictors)

**Algorithm:**
Tests each feature independently against the outcome.
1. Computes univariate score for each feature-outcome pair
2. Ranks features by score
3. Selects features by threshold, top_n, or top_p

**Score Function Selection:**
- **f_regression/f_classif**: Fast, detects linear relationships
- **chi2**: For classification with non-negative features (e.g., counts, TF-IDF)
- **mutual_info**: Detects non-linear relationships, slower

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Top 15 features by F-test
.step_select_univariate(
    outcome='target',
    score_func='f_regression',
    top_n=15
)

# Top 50% of features
.step_select_univariate(
    outcome='sales',
    score_func='f_regression',
    top_p=0.5
)

# Mutual information for non-linear relationships
.step_select_univariate(
    outcome='price',
    score_func='mutual_info_regression',
    top_n=20
)

# Classification with chi-squared
.step_select_univariate(
    outcome='diagnosis',
    score_func='chi2',
    top_n=10
)

# Threshold-based selection
.step_select_univariate(
    outcome='revenue',
    score_func='f_regression',
    threshold=10.0
)
```

**Use case:** Fast univariate screening, large feature sets, baseline feature selection

**Performance:** Very fast - no model fitting, independent feature tests

**Note:** This is a supervised step - requires outcome during prep()

---

### Variance-Based Selection

#### `step_select_variance_threshold(threshold=0.0, columns=None)`
Remove low-variance features.

**Parameters:**
- `threshold` (float): Variance threshold (default: 0.0 = remove only constants)
- `columns` (list, str, callable, or None): Columns to consider (default: None = all numeric)

**Algorithm:**
1. Computes variance for each feature: `Var(X) = E[(X - μ)²]`
2. Removes features with `Var(X) ≤ threshold`

**Variance Interpretation:**
- **Var = 0**: Constant feature (no variation)
- **Var < 0.01**: Very low variance (nearly constant)
- **Var < 0.1**: Low variance (limited variation)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove only constants (default)
.step_select_variance_threshold(threshold=0.0)

# Remove low-variance features
.step_select_variance_threshold(threshold=0.01)

# More aggressive filtering
.step_select_variance_threshold(threshold=0.1)

# Specific columns
.step_select_variance_threshold(
    threshold=0.05,
    columns=['x1', 'x2', 'x3', 'x4', 'x5']
)
```

**Use case:** Preprocessing step, remove uninformative features, improve computational efficiency

**Performance:** Very fast (simple variance calculation)

**Recommendation:** Use as first step before more expensive selection methods

**Note:** This is an unsupervised step - no outcome required

---

### Time Series Selection

#### `step_select_stationary(alpha=0.05, max_lag=None, columns=None)`
Select stationary time series features using ADF test.

**Parameters:**
- `alpha` (float): Significance level for ADF test (default: 0.05)
- `max_lag` (int or None): Maximum lag for ADF test (default: None = auto-selected)
- `columns` (list, str, callable, or None): Columns to test (default: None = all numeric)

**Algorithm:**
Uses Augmented Dickey-Fuller (ADF) test for unit root.
1. Tests null hypothesis: "Series has unit root (non-stationary)"
2. If p-value < alpha: Reject null → Series is stationary → Keep feature
3. If p-value ≥ alpha: Fail to reject → Series is non-stationary → Remove feature

**Stationarity:**
- **Stationary**: Mean, variance, autocorrelation constant over time
- **Non-stationary**: Trends, seasonality, changing variance

**ADF Test Interpretation:**
- **p-value < 0.01**: Strong evidence of stationarity
- **p-value < 0.05**: Evidence of stationarity (default threshold)
- **p-value < 0.10**: Weak evidence of stationarity
- **p-value ≥ 0.10**: No evidence of stationarity

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic stationarity test (α = 0.05)
.step_select_stationary(alpha=0.05)

# More lenient (α = 0.10)
.step_select_stationary(alpha=0.10)

# Stricter (α = 0.01)
.step_select_stationary(alpha=0.01)

# Specific lag
.step_select_stationary(alpha=0.05, max_lag=12)

# Specific columns
.step_select_stationary(
    alpha=0.05,
    columns=['feature1', 'feature2', 'feature3']
)
```

**Use case:** Time series preprocessing, remove non-stationary features, improve model stability

**Requirements:** Requires statsmodels package

**Note:** Requires at least 12 observations per feature

**Note:** This is an unsupervised step - no outcome required

---

#### `step_select_cointegration(outcome, alpha=0.05, max_lag=None, columns=None)`
Select features cointegrated with outcome (time series).

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `alpha` (float): Significance level (default: 0.05)
- `max_lag` (int or None): Maximum lag for cointegration test (default: None = auto-selected)
- `columns` (list, str, callable, or None): Columns to test (default: None = all numeric predictors)

**Algorithm:**
Uses Engle-Granger cointegration test.
1. Tests null hypothesis: "No cointegration between feature and outcome"
2. If p-value < alpha: Reject null → Cointegrated → Keep feature
3. If p-value ≥ alpha: Fail to reject → Not cointegrated → Remove feature

**Cointegration:**
- Two non-stationary series that maintain long-run relationship
- Linear combination of series is stationary
- Example: Stock prices of similar companies move together

**Cointegration vs Correlation:**
- **Correlation**: Short-term linear relationship
- **Cointegration**: Long-term equilibrium relationship (more stable)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic cointegration test
.step_select_cointegration(outcome='sales', alpha=0.05)

# More lenient
.step_select_cointegration(outcome='stock_price', alpha=0.10)

# Stricter
.step_select_cointegration(outcome='demand', alpha=0.01)

# Specific lag
.step_select_cointegration(
    outcome='revenue',
    alpha=0.05,
    max_lag=24
)

# Specific columns
.step_select_cointegration(
    outcome='target',
    alpha=0.05,
    columns=['feature1', 'feature2', 'feature3']
)
```

**Use case:** Time series with long-run relationships, economic/financial data, pair trading

**Requirements:** Requires statsmodels package

**Note:** Requires at least 12 observations per feature

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_select_seasonal(period=None, threshold=0.1, columns=None)`
Select features with significant seasonal patterns.

**Parameters:**
- `period` (int or None): Expected seasonal period (e.g., 12 for monthly, 7 for daily). If None, automatically detects dominant period
- `threshold` (float): Minimum spectral power ratio to consider seasonal (default: 0.1)
- `columns` (list, str, callable, or None): Columns to test (default: None = all numeric)

**Algorithm:**
Uses Fast Fourier Transform (FFT) to detect periodic patterns.
1. Applies FFT to decompose series into frequency components
2. Calculates spectral power at each frequency
3. If `period` specified:
   - Checks power at frequency = 1/period
   - Strength = power(1/period) / mean(power)
4. If `period` = None:
   - Finds dominant frequency (excluding DC component)
   - Strength = max(power) / mean(power)
5. Keep features with strength > threshold

**Seasonality Strength Interpretation:**
- **Strength < 0.05**: No seasonality
- **Strength 0.05-0.1**: Weak seasonality
- **Strength 0.1-0.5**: Moderate seasonality (default threshold)
- **Strength > 0.5**: Strong seasonality

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Auto-detect seasonality
.step_select_seasonal(threshold=0.1)

# Check for weekly pattern (7-day)
.step_select_seasonal(period=7, threshold=0.1)

# Check for monthly pattern (30-day)
.step_select_seasonal(period=30, threshold=0.15)

# Check for yearly pattern (365-day)
.step_select_seasonal(period=365, threshold=0.1)

# More sensitive (lower threshold)
.step_select_seasonal(threshold=0.05)

# More conservative (higher threshold)
.step_select_seasonal(period=12, threshold=0.3)

# Specific columns
.step_select_seasonal(
    period=7,
    threshold=0.1,
    columns=['sales', 'traffic', 'temperature']
)
```

**Use case:** Detect seasonal features, calendar effects, periodic patterns

**Requirements:** Requires scipy package

**Note:** Requires at least 20 observations per feature

**Note:** This is an unsupervised step - no outcome required

---

## Ensemble Selection Steps (NEW - 2026-01)

These advanced selection methods combine multiple feature selection strategies for more robust, consensus-based selection.

### `step_select_monotonic(outcome, threshold=0.5, direction='any', top_n=None, test_significance=True, alpha=0.05, columns=None)`
Select features with monotonic relationship to outcome using Spearman rank correlation.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `threshold` (float): Minimum absolute Spearman correlation (default: 0.5)
- `direction` (str): Direction of correlation - 'any', 'positive', 'negative' (default: 'any')
- `top_n` (int or None): Keep top N features by |correlation| (default: None)
- `test_significance` (bool): Require statistical significance (default: True)
- `alpha` (float): Significance level (default: 0.05)
- `columns` (list, str, or None): Columns to consider (None = all numeric predictors)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Select features with strong monotonic relationship
.step_select_monotonic(
    outcome='target',
    threshold=0.4,
    direction='any'
)

# Only positive correlations
.step_select_monotonic(
    outcome='sales',
    threshold=0.3,
    direction='positive',
    alpha=0.01
)
```

**Use case:** Identify features with clear directional relationships (e.g., "as X increases, Y increases")

---

### `step_select_ensemble(outcome, methods=None, aggregation='voting', min_votes=None, top_n=None, features_per_method=20, random_state=None, columns=None)`
Combine multiple feature selection methods via voting or rank aggregation.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `methods` (list): Selection methods to use (default: ['lasso', 'rf_importance', 'mutual_info'])
  - Available: 'lasso', 'ridge', 'elastic_net', 'rf_importance', 'mutual_info', 'correlation', 'anova', 'variance'
- `aggregation` (str): How to combine results (default: 'voting')
  - 'voting': Select features appearing in ≥ min_votes methods
  - 'rank_sum': Sum ranks across methods, select lowest rank sum
  - 'borda': Borda count aggregation
  - 'intersection': Features selected by ALL methods
  - 'union': Features selected by ANY method
- `min_votes` (int or None): Minimum votes for 'voting' aggregation (default: majority)
- `top_n` (int or None): Final number of features to select
- `features_per_method` (int): Features selected by each method (default: 20)
- `random_state` (int or None): Random seed for reproducibility

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Voting ensemble of 5 methods
.step_select_ensemble(
    outcome='target',
    methods=['lasso', 'rf_importance', 'mutual_info', 'correlation', 'anova'],
    aggregation='voting',
    min_votes=3,  # Appear in at least 3 methods
    features_per_method=15
)

# Rank aggregation (Borda count)
.step_select_ensemble(
    outcome='sales',
    methods=['lasso', 'elastic_net', 'rf_importance'],
    aggregation='borda',
    top_n=10
)
```

**Use case:** More robust selection than any single method, reduces bias from individual methods

---

### `step_select_consensus_boruta(outcome, n_runs=10, consensus_threshold=0.8, max_iter=100, sample_fraction=0.8, n_jobs=1, random_state=None, columns=None)`
Multi-run Boruta with bootstrap aggregation for robust feature selection.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `n_runs` (int): Number of Boruta runs (default: 10)
- `consensus_threshold` (float): Fraction of runs for confirmation (default: 0.8)
- `max_iter` (int): Max iterations per Boruta run (default: 100)
- `sample_fraction` (float): Bootstrap sample size (default: 0.8)
- `n_jobs` (int): Parallel jobs (default: 1, -1 = all cores)
- `random_state` (int or None): Random seed

**Feature Classification:**
- **Confirmed**: Selected in ≥ consensus_threshold of runs
- **Tentative**: Selected in some but < threshold of runs
- **Rejected**: Never selected

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Robust Boruta with 10 runs
.step_select_consensus_boruta(
    outcome='target',
    n_runs=10,
    consensus_threshold=0.8,
    random_state=42
)

# More conservative (12 runs, 90% consensus)
.step_select_consensus_boruta(
    outcome='sales',
    n_runs=12,
    consensus_threshold=0.9,
    n_jobs=-1
)
```

**Use case:** More reliable than single Boruta run, especially for noisy data

---

### `step_select_aggregator(outcome, steps, aggregation='voting', min_votes=None, weights=None, weighted_threshold=0.5, top_n=None)`
Meta-step that aggregates results from multiple prepared selection steps.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `steps` (list): Pre-prepared selection steps to aggregate
- `aggregation` (str): Aggregation strategy (default: 'voting')
  - 'voting': Select features by vote count
  - 'intersection': Features selected by all steps
  - 'union': Features selected by any step
- `min_votes` (int or None): Minimum votes required
- `weights` (list or None): Weights for each step (for weighted voting)
- `weighted_threshold` (float): Threshold for weighted voting (default: 0.5)
- `top_n` (int or None): Final number of features

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Combine heterogeneous selection methods
from py_recipes.steps import (
    StepSelectLasso, StepSelectGranger, StepSelectPCMCI
)

lasso_step = StepSelectLasso(outcome='y', alpha=0.1)
granger_step = StepSelectGranger(outcome='y', max_lag=5)
pcmci_step = StepSelectPCMCI(outcome='y', tau_max=3)

.step_select_aggregator(
    outcome='target',
    steps=[lasso_step, granger_step, pcmci_step],
    aggregation='voting',
    min_votes=2  # Feature selected by at least 2 methods
)
```

**Use case:** Combine different paradigms (statistical, causal, model-based)

---

### `step_select_screening(outcome, screening_method='correlation', screening_top_n=100, refined_method='lasso', refined_top_n=None, n_jobs=1, random_state=None, columns=None)`
Two-stage feature selection: fast screening then refined selection.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `screening_method` (str): Fast screening method (default: 'correlation')
  - Options: 'correlation', 'mutual_info', 'variance', 'anova'
- `screening_top_n` (int): Features to keep after screening (default: 100)
- `refined_method` (str): Refined selection method (default: 'lasso')
  - Options: 'lasso', 'rf_importance', 'boruta', 'rfe'
- `refined_top_n` (int or None): Final features to select
- `n_jobs` (int): Parallel jobs (default: 1)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# High-dimensional data (p >> n)
.step_select_screening(
    outcome='target',
    screening_method='mutual_info',
    screening_top_n=200,  # Reduce from 10,000 to 200
    refined_method='boruta',
    refined_top_n=30
)

# Fast correlation screening + Lasso
.step_select_screening(
    outcome='sales',
    screening_method='correlation',
    screening_top_n=100,
    refined_method='lasso',
    n_jobs=-1
)
```

**Use case:** Efficient selection for very high-dimensional data (genomics, text, images)

---

### `step_select_regime_aware(outcome, n_regimes=2, regime_method='volatility', selection_method='rf_importance', top_n_per_regime=10, aggregate=True, columns=None)`
Regime-switching feature selection for time series with different market states.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `n_regimes` (int): Number of regimes to detect (default: 2)
- `regime_method` (str): Regime detection method (default: 'volatility')
  - 'hmm': Hidden Markov Model
  - 'kmeans': K-means clustering on features
  - 'volatility': Rolling volatility thresholds
  - 'trend': Trend direction (up/down)
- `selection_method` (str): Selection within each regime (default: 'rf_importance')
- `top_n_per_regime` (int): Features per regime (default: 10)
- `aggregate` (bool): Combine regime-specific selections (default: True)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Volatility-based regimes (high/low volatility markets)
.step_select_regime_aware(
    outcome='returns',
    n_regimes=2,
    regime_method='volatility',
    selection_method='rf_importance',
    top_n_per_regime=15
)

# HMM-based regimes
.step_select_regime_aware(
    outcome='price',
    n_regimes=3,  # Bull/bear/sideways
    regime_method='hmm',
    selection_method='lasso'
)
```

**Use case:** Financial time series where different features matter in different market conditions

---

## Causal Discovery Selection Steps (Enhanced - 2026-01)

These steps use causal inference methods to select features that have causal relationships with the outcome.

### `step_select_pcmci(outcome, tau_max=3, pc_alpha=0.05, top_n=10, method='parcorr', algorithm='pcmci', verbosity=0, skip=False, id=None)`
PCMCI causal discovery algorithm for time series feature selection.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `tau_max` (int): Maximum time lag to consider (default: 3)
- `pc_alpha` (float): Significance level for the conditional-independence tests (default: 0.05)
- `top_n` (int): Number of top causal parents to select (default: 10)
- `method` (str): Conditional-independence test: `'parcorr'` (default), `'gpdc'` or `'cmi_knn'`
- `algorithm` (str): `'pcmci'` (default) or `'pcmci+'` (faster on large datasets)
- `verbosity` (int): 0-2 (default: 0)

The earlier `max_lag`, `alpha`, `return_all_significant`, `min_effect_size`, `include_contemporaneous`, `check_stationarity` and `stationarity_alpha` arguments are not on the installed `step_select_pcmci` signature (checked with `inspect.signature`); a call that passes them raises `TypeError`.

**Example:**
```python
import warnings
import numpy as np
import pandas as pd
from py_recipes import recipe

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
n = 200
x1, x2, x3 = (rng.normal(size=n) for _ in range(3))
sales = np.zeros(n)
for i in range(1, n):          # sales depends on its own past and on x1 one step back
    sales[i] = 0.5 * sales[i - 1] + 0.8 * x1[i - 1] + rng.normal(scale=0.5)
data = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "sales": sales})

rec = recipe(data, "sales ~ .").step_select_pcmci(outcome="sales", tau_max=3, pc_alpha=0.05, top_n=2)
print(list(rec.prep(data).bake(data).columns))

# Faster PCMCI+ variant
rec = recipe(data, "sales ~ .").step_select_pcmci(outcome="sales", tau_max=3, algorithm="pcmci+")
print(list(rec.prep(data).bake(data).columns))
```

Output (run in this session with `tigramite` installed):

```text
['x1', 'x2', 'sales']
['x1', 'sales']
```

**Use case:** Discover causal predictors in time series, filter out spurious correlations

**Requirements:** tigramite package

---

### `step_select_granger(outcome, max_lag=5, test='ssr_ftest', alpha=0.05, bidirectional=False, columns=None, skip=False, id=None)`
Granger causality test with optional reverse-direction (feedback) testing.

**Parameters:**
- `outcome` (str): Outcome variable name (**required**)
- `max_lag` (int): Maximum lag to test (default: 5)
- `alpha` (float): Significance level (default: 0.05)
- `bidirectional` (bool): Test reverse causality (Y → X) (default: False)
- `test` (str): `'ssr_ftest'` (default), `'ssr_chi2test'`, `'lrtest'` or `'params_ftest'`

The earlier `require_unidirectional`, `test_instantaneous`, `optimal_lag`, `lag_criterion` and `min_effect_size` arguments are not on the installed signature (checked with `inspect.signature`).

**Causality Types (with bidirectional=True):**
- **Unidirectional**: X → Y (X predicts Y, Y doesn't predict X)
- **Bidirectional**: X ↔ Y (mutual Granger causality)
- **Feedback**: Detected feedback loops

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic Granger test
.step_select_granger(
    outcome='sales',
    max_lag=7,
    alpha=0.05
)

# Bidirectional testing (flag feedback loops)
.step_select_granger(
    outcome='stock_price',
    max_lag=10,
    bidirectional=True
)

# Likelihood-ratio test
.step_select_granger(outcome='demand', max_lag=30, test='lrtest')
```

**Use case:** Identify leading indicators, filter out feedback effects

---

## Genetic Algorithm Selection (Enhanced - 2026-01)

### `step_select_genetic_algorithm(outcome, model, metric='rmse', maximize=False, top_n=None, ...)`
Genetic algorithm-based feature selection with NSGA-II/NSGA-III multi-objective optimization.

**Key Parameters (see full signature in class):**
- `outcome` (str): Outcome variable name (**required**)
- `model` (ModelSpec): Parsnip model for fitness evaluation (**required**)
- `metric` (str or Callable): Optimization metric (default: 'rmse')
- `maximize` (bool): Maximize metric (True for R²) or minimize (False for RMSE)
- `top_n` (int or None): Exact number of features to select (uses contribution-based ranking)

**CV Type (IMPORTANT):**
- `cv_type` (str): Default changed to 'timeseries' to prevent data leakage!
  - 'timeseries': TimeSeriesSplit (default, preserves temporal order)
  - 'blocked': Blocked CV with gap
  - 'kfold': Standard KFold (only for non-time-series data!)

**NSGA-II Multi-Objective Optimization:**
- `use_nsga2` (bool): Enable multi-objective optimization (default: False)
- `nsga2_objectives` (list): Objectives to optimize (default: ['performance', 'sparsity'])
  - 'performance': Model metric
  - 'sparsity': Fewer features is better
  - 'cost': Feature acquisition cost (requires feature_costs)
- `nsga2_selection_method` (str): Solution selection from Pareto front
  - 'knee_point': Best trade-off (default)
  - 'min_features': Sparsest solution
  - 'best_performance': Best model performance
  - 'index': Select by index

**NSGA-III Many-Objective Optimization (NEW):**
- Use `NSGAIII` class for 4+ objectives (better diversity than NSGA-II)
- Das-Dennis reference point method for uniform Pareto front coverage
- Two-layer reference points for 5+ objectives
- See `py_recipes/utils/nsga2.py` for `NSGAIII`, `NSGA3Config`

**Island Model Parallelization (NEW):**
- `IslandGeneticAlgorithm` runs multiple GA populations with migration
- 4 migration topologies: 'ring', 'star', 'random', 'fully_connected'
- Parallel execution via `n_jobs` parameter
- See `py_recipes/utils/genetic_algorithm.py` for `IslandGeneticAlgorithm`, `IslandConfig`

**Feature Screening Pre-filter (NEW):**
- `FeatureScreener` reduces search space before GA (10-100× speedup for large datasets)
- Methods: variance, correlation, mutual_information, f_statistic, combined
- See `py_recipes/utils/model_fitness.py` for `FeatureScreener`, `screen_features_for_ga`

**Multi-fidelity CV Evaluation (NEW):**
- `MultiFidelityEvaluator` uses progressive CV folds (2-5× speedup)
- Adaptive thresholds reject poor solutions early
- See `py_recipes/utils/model_fitness.py` for `MultiFidelityEvaluator`, `create_multi_fidelity_fitness`

**Ensemble Mode:**
- `n_ensemble` (int): Number of GA runs with different seeds (default: 1)
- `ensemble_strategy` (str): How to combine results (default: 'voting')
- `ensemble_threshold` (float): Voting threshold (default: 0.5)

**Example - Basic Usage:**
```python title="Illustrative: syntax. invalid syntax"
from py_parsnip import linear_reg

# Basic GA feature selection
.step_select_genetic_algorithm(
    outcome='target',
    model=linear_reg(),
    metric='rmse',
    top_n=10,
    generations=50,
    population_size=30
)
```

**Example - NSGA-II Multi-Objective:**
```python title="Illustrative: syntax. invalid syntax"
from py_parsnip import rand_forest

# Trade off performance vs sparsity
.step_select_genetic_algorithm(
    outcome='target',
    model=rand_forest(),
    use_nsga2=True,
    nsga2_objectives=['performance', 'sparsity'],
    nsga2_selection_method='knee_point',
    population_size=50,  # Must be even for NSGA-II
    generations=100
)

# Include feature costs
.step_select_genetic_algorithm(
    outcome='price',
    model=linear_reg(),
    use_nsga2=True,
    nsga2_objectives=['performance', 'sparsity', 'cost'],
    feature_costs={'expensive_feature': 10.0, 'cheap_feature': 1.0},
    nsga2_selection_method='knee_point'
)
```

**Example - Ensemble Mode:**
```python title="Illustrative: syntax. invalid syntax"
# Run 5 GAs with different seeds
.step_select_genetic_algorithm(
    outcome='target',
    model=linear_reg(),
    n_ensemble=5,
    ensemble_strategy='voting',
    ensemble_threshold=0.6,  # Feature must appear in 60% of runs
    random_state=42
)
```

**Use case:** Optimize feature selection for model performance, handle non-linear interactions, multi-objective trade-offs

---

## Adaptive Transformations

#### `step_splitwise(outcome, transformation_mode="univariate", min_support=0.1, min_improvement=3.0, criterion="AIC", exclude_vars=None, columns=None)`
Adaptive dummy encoding using data-driven threshold detection via shallow decision trees.

**Parameters:**
- `outcome` (str): Outcome variable name (**required** for supervised transformation)
- `transformation_mode` (str): "univariate" (each predictor independent) or "iterative" (not yet implemented)
- `min_support` (float): Minimum fraction in each dummy group (default: 0.1, range: 0-0.5)
- `min_improvement` (float): Minimum AIC/BIC improvement for dummy over linear (default: 3.0)
- `criterion` (str): Model selection criterion - "AIC" or "BIC" (default: "AIC")
- `exclude_vars` (list or None): Variables forced to stay linear (no transformation)
- `columns` (selector or None): Columns to consider (None = all numeric except outcome)

**Decision Process:**
For each numeric predictor, SplitWise automatically decides:
- **Linear**: Keep predictor unchanged (if relationship is linear)
- **Single-split dummy**: Create binary `x >= threshold` (if threshold effect detected)
- **Double-split dummy**: Create binary `lower < x < upper` (if U-shaped pattern detected)

Decision based on AIC/BIC comparison using shallow decision trees (max_depth=2).

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic usage - automatic transformation
.step_splitwise(outcome="target", min_improvement=2.0)

# Conservative (fewer transformations)
.step_splitwise(
    outcome="sales",
    min_improvement=5.0,  # Higher threshold
    criterion="BIC"        # More conservative than AIC
)

# Keep specific variables linear
.step_splitwise(
    outcome="price",
    exclude_vars=["year", "month"],  # Domain knowledge: time is linear
    min_improvement=2.0
)

# More balanced splits required
.step_splitwise(
    outcome="revenue",
    min_support=0.15,      # At least 15% in each group
    min_improvement=2.0
)

# Inspect transformation decisions after prep
rec_prepped = recipe().step_splitwise(outcome="y").prep(train_data)
splitwise_step = rec_prepped.prepared_steps[0]
decisions = splitwise_step.get_decisions()

for var, info in decisions.items():
    print(f"{var}: {info['decision']}")  # "linear", "single_split", or "double_split"
```

**Column Naming:**
Transformed columns use sanitized names (formulaic-compatible):
- `x_ge_0p5234` - Single split: x >= 0.5234
- `x_ge_m1p2345` - Single split: x >= -1.2345
- `x_between_m0p5_1p2` - Double split: -0.5 < x < 1.2

**Naming convention:** `-` → `m` (minus), `.` → `p` (point)

**Use cases:**
- Non-linear relationships in predictors
- Interpretable threshold effects (e.g., "sales increase when temp > 20°C")
- Data-driven transformation decisions
- Alternative to manual dummy encoding or splines

**Advantages:**
- Automatic threshold detection via trees
- AIC/BIC model selection prevents overfitting
- Interpretable binary splits
- Support constraint ensures balanced groups
- Works with any downstream model

**Comparison with alternatives:**
- vs. **Manual dummies**: Data-driven threshold selection, not arbitrary
- vs. **Splines**: More interpretable thresholds, fewer parameters
- vs. **Polynomials**: Clearer interpretation, robust to outliers

**Reference:** Kurbucz et al. (2025). SplitWise Regression: Stepwise Modeling with Adaptive Dummy Encoding. arXiv:2505.15423

**Note:** This is a supervised step - requires outcome during prep()

---

#### `step_safe(surrogate_model, outcome, penalty=3.0, pelt_model='l2', no_changepoint_strategy='median', keep_original_cols=False, top_n=None, grid_resolution=1000)` ⚠️ DEPRECATED

**⚠️ DEPRECATION WARNING:**
`step_safe()` is **deprecated** and now uses `step_safe_v2()` internally. The parameters `pelt_model` and `no_changepoint_strategy` are **ignored**. For new projects, use `step_safe_v2()` directly for more control and the latest features including interaction terms. See `step_safe_v2()` section below for details.

Surrogate Assisted Feature Extraction (SAFE) for interpretable models using complex surrogate models.

**Parameters:**
- `surrogate_model` (**required**): Pre-fitted surrogate model (must have `predict()` or `predict_proba()`) - **Note:** `step_safe_v2()` accepts unfitted models
- `outcome` (str): Outcome variable name (**required** for supervised transformation)
- `penalty` (float): Changepoint penalty - higher = fewer changepoints (default: 3.0 → internally mapped to 10.0 for StepSafeV2)
- `pelt_model` (str): **IGNORED** - No longer used in V2 implementation (default: "l2")
- `no_changepoint_strategy` (str): **IGNORED** - No longer used in V2 implementation (default: "median")
- `keep_original_cols` (bool): Keep original columns alongside SAFE features (default: False)
- `top_n` (int or None): Select only top N most important features (default: None = all)
- `grid_resolution` (int): Number of points for PDP grid (default: 1000 → internally mapped to 100 for StepSafeV2)

**Algorithm:**
SAFE uses a complex surrogate model to guide feature transformation for simple interpretable models:

**For Numeric Variables:**
1. Create 1000-point grid from min to max
2. Compute partial dependence plot (PDP) using surrogate model
3. Apply Pelt algorithm for changepoint detection
4. Create intervals based on changepoints: `[-Inf, cp1)`, `[cp1, cp2)`, ..., `[cpN, Inf)`
5. One-hot encode intervals with p-1 scheme

**For Categorical Variables:**
1. Compute PDP for each category level
2. Apply hierarchical clustering (Ward linkage) on PDP values
3. Use KneeLocator for optimal cluster count
4. Merge similar categories based on model response

**Example:**
```python title="Illustrative: syntax. invalid syntax"
from sklearn.ensemble import GradientBoostingRegressor

# Fit surrogate model (REQUIRED before step_safe)
surrogate = GradientBoostingRegressor(n_estimators=100, max_depth=3)
surrogate.fit(train_data.drop('target', axis=1), train_data['target'])

# Basic usage
.step_safe(
    surrogate_model=surrogate,
    outcome='target',
    penalty=3.0
)

# Conservative (fewer features)
.step_safe(
    surrogate_model=surrogate,
    outcome='sales',
    penalty=10.0,                    # Higher penalty = fewer changepoints
    no_changepoint_strategy='drop'   # Remove features with no changepoints
)

# Feature selection (top N)
.step_safe(
    surrogate_model=surrogate,
    outcome='revenue',
    penalty=2.0,                     # More features initially
    top_n=10                         # Select top 10 by importance
)

# Keep original features
.step_safe(
    surrogate_model=surrogate,
    outcome='target',
    keep_original_cols=True          # Keep x1, x2, x3 alongside SAFE features
)

# Inspect transformations after prep
rec_prepped = recipe().step_safe(
    surrogate_model=surrogate,
    outcome='y'
).prep(train_data)

safe_step = rec_prepped.prepared_steps[0]

# Get transformation details
transformations = safe_step.get_transformations()
for var, info in transformations.items():
    print(f"{var}: {info['type']}")
    if info['type'] == 'numeric':
        print(f"  Changepoints: {info['changepoints']}")
    else:
        print(f"  Merged levels: {info['merged_levels']}")

# Get feature importances
importances = safe_step.get_feature_importances()
print(importances.head())
```

**Column Naming:**
Transformed columns use formulaic-compatible sanitized names:
- `x1_0p50_to_1p23` - Numeric interval: 0.50 ≤ x1 < 1.23
- `x2_m1p50_to_0p00` - Negative interval: -1.50 ≤ x2 < 0.00
- `x3_2p34_to_Inf` - Last interval: x3 ≥ 2.34
- `category_A_B` - Categorical: merged levels A and B

**Naming convention:** `-` → `m` (minus), `.` → `p` (point), `_to_` separates intervals

**Use cases:**
- Transfer knowledge from complex model to simple model
- Create interpretable features from black-box model responses
- Data-driven threshold detection without domain knowledge
- Extract useful patterns from overfit complex models
- Alternative to manual feature engineering

**Advantages:**
- Leverages any sklearn-compatible surrogate model
- Automatic threshold detection via changepoint analysis
- Handles both numeric and categorical variables
- Feature importance and top-N selection
- Interpretable interval/category transformations
- Works with any downstream model

**Comparison with alternatives:**
- vs. **step_splitwise()**: SAFE uses surrogate model responses (more general), SplitWise uses outcome directly (more direct)
- vs. **Manual engineering**: Data-driven transformation, no domain knowledge required
- vs. **Splines/Polynomials**: More interpretable intervals, fewer parameters
- vs. **Tree models**: Extracts knowledge to simple model, maintains interpretability

**When to use SAFE:**
- ✅ Want to transfer knowledge from complex model to simple model
- ✅ Need interpretable features from black-box model
- ✅ Have no domain knowledge for manual engineering
- ✅ Want data-driven threshold detection
- ✅ Complex model overfits but captures useful patterns

**When NOT to use SAFE:**
- ❌ Surrogate model is not fitted properly
- ❌ Very small datasets (< 50 observations)
- ❌ Simple linear relationships (no complex patterns to extract)
- ❌ Computational cost is prohibitive (large datasets)

**Performance considerations:**
- Speed: O(p × n × grid_resolution) for p variables, n observations
- 300 obs × 3 vars × 1000 grid: ~2-3 seconds
- Reduce `grid_resolution` for faster computation
- Use `top_n` to limit output features

**Dependencies:**
Requires: `ruptures`, `kneed`, `scipy`
```bash
pip install ruptures kneed
```

**Reference:** SAFE Library - https://github.com/ModelOriented/SAFE

**Note:** This is a supervised step - requires outcome during prep() and pre-fitted surrogate model

**Migration to step_safe_v2():**
For new projects, use `step_safe_v2()` which offers:
- Unfitted models (fitted automatically during prep)
- Interaction features via `output_mode` parameter
- Better threshold control via `max_thresholds` parameter
- Improved feature importance calculation
- LightGBM-compatible feature names

See `step_safe_v2()` section below for complete documentation.

---

#### `step_safe_v2(surrogate_model, outcome, penalty=10.0, top_n=None, max_thresholds=5, keep_original_cols=True, grid_resolution=100, feature_type='both', output_mode='dummies', importance_method='lasso', columns=None)`
Surrogate Assisted Feature Extraction (SAFE) V2 - Enhanced version with automatic model fitting and interaction features.

**Key Improvements over step_safe():**
- ✅ Accepts **UNFITTED** models (fitted automatically during prep)
- ✅ Creates **interaction features** via `output_mode` parameter
- ✅ Better threshold control via `max_thresholds` parameter
- ✅ **Flexible importance methods** aligned with linear modeling (Lasso, Ridge, Permutation, Hybrid)
- ✅ Feature names sanitized for compatibility

**Parameters:**
- `surrogate_model` (**required**): **UNFITTED** sklearn-compatible model (will be fitted during prep using recipe data)
- `outcome` (str): Outcome variable name (**required** for supervised transformation)
- `penalty` (float): Changepoint penalty - higher = fewer changepoints (default: 10.0, range: 0.1-50.0)
- `top_n` (int or None): Select only top N most important features (default: None = all)
- `max_thresholds` (int): Maximum thresholds per variable to prevent feature explosion (default: 5, range: 1-20)
- `keep_original_cols` (bool): Keep original columns alongside SAFE features (default: True)
- `grid_resolution` (int): Number of points for PDP grid (default: 100, range: 50-1000)
- `feature_type` (str): Which variable types to process - "numeric", "categorical", or "both" (default: "both")
- `output_mode` (str): What features to create - "dummies", "interactions", or "both" (default: "dummies")
  - `"dummies"`: Binary threshold indicators only (e.g., `x1_gt_0p5`)
  - `"interactions"`: Dummy × original value interactions only (e.g., `x1_gt_0p5_x_x1`)
  - `"both"`: Both dummies AND interactions (double the features)
- `importance_method` (str): Method for calculating feature importance - "lasso", "ridge", "permutation", or "hybrid" (default: "lasso")
  - `"lasso"`: Lasso regression coefficients (best for linear models, fast)
  - `"ridge"`: Ridge regression coefficients (more stable, keeps all features)
  - `"permutation"`: Permutation importance (most reliable, slower)
  - `"hybrid"`: Average of Lasso + Mutual Information (robust combination)
- `columns` (None, str, list, or callable): Columns to transform (default: None = all predictors)

**Algorithm:**
StepSafeV2 uses ruptures-based changepoint detection (instead of PELT) and fits the surrogate model automatically:

**For Numeric Variables:**
1. Create grid_resolution-point grid from min to max
2. Compute partial dependence plot (PDP) using surrogate model
3. Apply ruptures changepoint detection with penalty parameter
4. Limit to max_thresholds changepoints
5. Create features based on `output_mode`:
   - **dummies**: Binary indicators `x1_gt_0p5 = (x1 > 0.5)`
   - **interactions**: Multiplicative features `x1_gt_0p5_x_x1 = (x1 > 0.5) * x1`
   - **both**: Both dummy and interaction features

**For Categorical Variables:**
1. Compute PDP for each category level
2. Apply hierarchical clustering (Ward linkage) on PDP values
3. Use KneeLocator for optimal cluster count
4. Merge similar categories based on model response
5. Create features based on `output_mode`:
   - **dummies**: Binary indicators `cat1_A = (cat1 == 'A')`
   - **interactions**: Multiplicative features `cat1_A_x_cat1 = (cat1 == 'A') * label_encode(cat1)`
   - **both**: Both dummy and interaction features

**Example - Basic Usage (Dummies Only):**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from sklearn.ensemble import GradientBoostingRegressor
from py_recipes import recipe

# NEW APPROACH: Pass UNFITTED model (fitted during prep)
surrogate = GradientBoostingRegressor(n_estimators=100, max_depth=3)  # UNFITTED

# Basic usage - creates dummy variables only
rec = (
    recipe()
    .step_safe_v2(
        surrogate_model=surrogate,  # UNFITTED - fitted during prep()
        outcome='target',
        penalty=10.0,
        max_thresholds=5
    )
)

rec_prepped = rec.prep(train_data)
transformed = rec_prepped.bake(train_data)

# Result: Binary threshold features like x1_gt_0p5, x2_gt_1p2, etc.
```

**Example - Interaction Features:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Create interaction features (dummy × original value)
rec_interactions = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=100),  # UNFITTED
        outcome='sales',
        penalty=10.0,
        max_thresholds=3,
        output_mode='interactions'  # Only create interactions, no dummies
    )
)

rec_prepped = rec_interactions.prep(train_data)
transformed = rec_prepped.bake(train_data)

# Result: Interaction features like x1_gt_0p5_x_x1, x2_gt_1p2_x_x2, etc.
# These capture non-linear effects: high values of x1 above threshold
```

**Example - Both Dummies AND Interactions:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Create both dummy variables and interaction features
rec_both = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=100),  # UNFITTED
        outcome='revenue',
        penalty=10.0,
        max_thresholds=3,
        feature_type='both',      # Process numeric AND categorical
        output_mode='both'         # Create dummies AND interactions
    )
)

rec_prepped = rec_both.prep(train_data)
transformed = rec_prepped.bake(train_data)

# Result: DOUBLE the features
# - Dummies: x1_gt_0p5, x2_gt_1p2, cat1_A, ...
# - Interactions: x1_gt_0p5_x_x1, x2_gt_1p2_x_x2, cat1_A_x_cat1, ...
```

**Example - Feature Selection with top_n:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Conservative feature extraction with selection
rec_conservative = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=100),
        outcome='target',
        penalty=15.0,              # Higher penalty = fewer thresholds per variable
        max_thresholds=3,          # Max 3 thresholds per variable
        top_n=10,                  # Select top 10 most important features
        output_mode='both'         # Create both dummies and interactions
    )
)

# Result: At most 10 features total (ranked by importance)
```

**Example - Process Only Numeric Variables:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Only transform numeric variables, leave categorical unchanged
rec_numeric = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=50),
        outcome='price',
        feature_type='numeric',    # Only process numeric columns
        output_mode='interactions', # Create interaction features
        max_thresholds=4
    )
)
```

**Example - Inspecting Transformations:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# After prepping, inspect transformation details
rec_prepped = recipe().step_safe_v2(
    surrogate_model=GradientBoostingRegressor(n_estimators=100),
    outcome='y',
    output_mode='both'
).prep(train_data)

safe_step = rec_prepped.prepared_steps[0]

# Get transformation details
transformations = safe_step.get_transformations()
for var, info in transformations.items():
    print(f"\n{var} ({info['type']}):")
    if info['type'] == 'numeric':
        print(f"  Thresholds: {info['thresholds']}")
        print(f"  Features created: {info['new_names']}")
    else:
        print(f"  Original levels: {info['original_levels']}")
        print(f"  Merged levels: {info['merged_levels']}")

# Get feature importances (calculated on TRANSFORMED features)
importances = safe_step.get_feature_importances()
print("\nTop 10 Most Important Features:")
print(importances.head(10))
```

**Example - Using Different Importance Methods:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Lasso (default): Best for features intended for linear models
rec_lasso = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=100),
        outcome='sales',
        output_mode='interactions',
        importance_method='lasso',  # Fast, good for linear models
        top_n=10
    )
)

# Ridge: More stable, less likely to zero out features
rec_ridge = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=100),
        outcome='sales',
        output_mode='both',
        importance_method='ridge',  # Stable, conservative
        top_n=15
    )
)

# Permutation: Most reliable measure of predictive value (slower)
rec_perm = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=100),
        outcome='revenue',
        output_mode='interactions',
        importance_method='permutation',  # Most accurate, slower
        top_n=10
    )
)

# Hybrid: Combines Lasso + Mutual Information for robustness
rec_hybrid = (
    recipe()
    .step_safe_v2(
        surrogate_model=GradientBoostingRegressor(n_estimators=100),
        outcome='price',
        output_mode='both',
        importance_method='hybrid',  # Robust combination
        top_n=20
    )
)
```

**Importance Method Comparison:**

| Method | Speed | Best For | Interaction-Friendly |
|--------|-------|----------|---------------------|
| `lasso` (default) | Fast | Linear models, sparse selection | ✅ Yes |
| `ridge` | Fast | Stable estimates, keeps all features | ✅ Yes |
| `permutation` | Slow | Most accurate importance | ✅✅ Very Yes |
| `hybrid` | Medium | Robust across different patterns | ✅✅ Very Yes |

**When to use each method:**

**Use `importance_method='lasso'` when:**
- Creating features for linear/logistic regression
- Want sparse feature selection (some features zeroed out)
- Speed is important
- Interaction features are valuable (default choice)

**Use `importance_method='ridge'` when:**
- Want more stable importance estimates
- Prefer conservative feature selection
- Don't want features completely excluded
- Dealing with correlated features

**Use `importance_method='permutation'` when:**
- Need the most reliable importance measure
- Have time for slower computation (~5-10x slower)
- Working on critical models where accuracy matters most
- Want model-agnostic importance that works with any downstream model

**Use `importance_method='hybrid'` when:**
- Want robustness across different data patterns
- Need to capture both linear (Lasso) and non-linear (MI) relationships
- Working with complex interactions
- Want a balance between speed and accuracy

**Understanding Interaction Features:**

Interaction features capture **non-linear threshold effects**:

```python title="Illustrative: syntax. invalid character '→' (U+2192)"
# Example with numeric variable x1 with threshold at 0.5:

# Dummy feature (binary indicator):
x1_gt_0p5 = 1 if x1 > 0.5 else 0

# Interaction feature (captures magnitude above threshold):
x1_gt_0p5_x_x1 = x1_gt_0p5 * x1

# Interpretation:
# - When x1 ≤ 0.5: interaction = 0 (no effect)
# - When x1 > 0.5: interaction = x1 (proportional to value)
# - Captures: "the effect of x1 WHEN it's above 0.5"

# Example values:
x1 = 0.3  → dummy = 0, interaction = 0.0   (below threshold)
x1 = 0.6  → dummy = 1, interaction = 0.6   (above, moderate value)
x1 = 2.5  → dummy = 1, interaction = 2.5   (above, high value)
```

For categorical variables:
```python title="Illustrative: NameError. NameError: name 'cat1' is not defined"
# Example with categorical variable cat1 = ['A', 'B', 'C']:

# Dummy feature:
cat1_A = 1 if cat1 == 'A' else 0

# Interaction feature (with label encoding):
cat1_A_x_cat1 = cat1_A * label_encode(cat1)

# Where label_encode maps: A→0, B→1, C→2

# Interpretation:
# - When cat1 = 'A': interaction = 1 * 0 = 0
# - When cat1 = 'B': interaction = 0 * 1 = 0  (not A)
# - When cat1 = 'C': interaction = 0 * 2 = 0  (not A)
# - Captures: "the categorical encoding WHEN category is A"
```

**Column Naming:**
Transformed columns use sanitized names for LightGBM compatibility:
- `x1_gt_0p50` - Numeric threshold: x1 > 0.50
- `x1_gt_0p50_x_x1` - Interaction: (x1 > 0.50) × x1
- `x2_gt_m1p50` - Negative threshold: x2 > -1.50
- `category_A_B` - Categorical: merged levels A and B
- `category_A_B_x_category` - Categorical interaction

**Naming convention:**
- `_gt_` = "greater than" (threshold operator)
- `m` prefix = minus (negative values)
- `p` = decimal point
- `_x_` = interaction multiplication operator

**Use Cases:**
- Transfer knowledge from complex model to simple model
- Create interpretable features from black-box model responses
- Capture non-linear threshold effects via interactions
- Data-driven threshold detection without domain knowledge
- Extract useful patterns from overfit complex models

**Advantages:**
- Automatic model fitting during prep (no manual preprocessing)
- Flexible feature output (dummies, interactions, or both)
- Threshold limiting prevents feature explosion
- Multiple importance methods aligned with linear modeling (Lasso, Ridge, Permutation, Hybrid)
- Feature importance calculated on transformed features (more accurate)
- Sanitized feature names for broad compatibility
- Works with any sklearn-compatible surrogate model

**Comparison - feature_type vs output_mode:**

| Parameter | Controls | Values | Purpose |
|-----------|----------|--------|---------|
| `feature_type` | **Input** variable types | "numeric", "categorical", "both" | Which columns to transform |
| `output_mode` | **Output** feature types | "dummies", "interactions", "both" | What features to create |

**Example combinations:**
```python title="Illustrative: syntax. invalid character '→' (U+2192)"
# Process numeric only, create dummies
feature_type='numeric', output_mode='dummies'
→ Binary indicators for numeric thresholds

# Process categorical only, create interactions
feature_type='categorical', output_mode='interactions'
→ Category × encoded value interactions

# Process both, create both
feature_type='both', output_mode='both'
→ Maximum feature engineering (dummies + interactions for all types)
```

**When to use different output_mode values:**

**Use `output_mode='dummies'` when:**
- ✅ Need simple binary threshold indicators
- ✅ Want interpretable yes/no features
- ✅ Linear model as downstream (e.g., logistic regression)
- ✅ Minimizing feature count is important

**Use `output_mode='interactions'` when:**
- ✅ Capturing magnitude above/below threshold matters
- ✅ Non-linear relationships are important
- ✅ Tree-based downstream model (handles interactions well)
- ✅ Want to capture "how much" not just "yes/no"

**Use `output_mode='both'` when:**
- ✅ Maximum feature engineering desired
- ✅ Feature selection applied downstream (e.g., Lasso)
- ✅ Trying to extract all possible patterns
- ✅ Computational cost is acceptable (doubles features)

**Comparison with alternatives:**
- vs. **step_safe()**: V2 accepts unfitted models, creates interactions, flexible importance methods
- vs. **step_splitwise()**: SAFE uses surrogate model (more general), SplitWise uses outcome (more direct)
- vs. **Manual engineering**: Data-driven, no domain knowledge required
- vs. **Splines/Polynomials**: More interpretable thresholds, clearer feature names

**Why Linear-Based Importance Methods?**

StepSafeV2 uses Lasso/Ridge/Permutation instead of tree-based importance (like LightGBM) because:

1. **Philosophical alignment**: SAFE features are designed for **interpretable linear models**, so importance should be calculated in that context
2. **Interaction features**: Tree models already capture interactions internally through splits, so they don't value explicit interaction terms highly
3. **Downstream model match**: If you're creating features for a linear model, importance should reflect value in a linear context
4. **Better selection**: Linear methods appropriately rank interaction features when they're valuable for linear modeling

Example: An interaction feature `x1_gt_0p5_x_x1` might have low importance in a tree model (which can find the same pattern through splits) but high importance in a linear model (which needs the interaction explicitly created).

**Performance considerations:**
- **Changepoint detection**: O(p × n × grid_resolution) for p variables, n observations
- **Importance calculation** varies by method:
  - `lasso` / `ridge`: Fast (~0.3-0.5 seconds for 150 samples)
  - `permutation`: Slower (~2 seconds for 150 samples, 10 repeats)
  - `hybrid`: Medium (~1 second for 150 samples)
- 300 obs × 3 vars × 100 grid: ~1-2 seconds baseline + importance time
- Reduce `grid_resolution` for faster computation (default: 100)
- Use `max_thresholds` to limit features per variable (default: 5)
- Use `top_n` to limit total output features
- `output_mode='both'` doubles computation time and feature count
- For large datasets (1000+ samples), use `lasso` or `ridge` for speed

**Dependencies:**
Requires: `ruptures`, `kneed`, `scipy`, `sklearn`
```bash
pip install ruptures kneed scikit-learn
```

**Reference:** SAFE Library - https://github.com/ModelOriented/SAFE

**Note:** This is a supervised step - requires outcome during prep(). The surrogate model should be UNFITTED and will be fitted automatically during prep() using the recipe's training data.

---

#### `step_eix(tree_model, outcome, option='both', top_n=None, min_gain=0.0, create_interactions=True, keep_original_cols=False)`
EIX (Explain Interactions in XGBoost/LightGBM) for tree-based interaction detection and feature selection.

**Parameters:**
- `tree_model` (**required**): Pre-fitted XGBoost or LightGBM model
- `outcome` (str): Outcome variable name (**required** for data validation)
- `option` (str): What to extract - "variables", "interactions", or "both" (default: "both")
- `top_n` (int or None): Select top N most important features/interactions (default: None = all)
- `min_gain` (float): Minimum sumGain threshold for keeping features (default: 0.0)
- `create_interactions` (bool): Whether to create interaction features (parent × child) (default: True)
- `keep_original_cols` (bool): Keep original columns alongside EIX features (default: False)

**Algorithm:**
EIX analyzes tree structure from XGBoost/LightGBM models to identify important variable interactions:

**For Variable Importance:**
1. Extract all non-leaf nodes from tree structure
2. Aggregate gain by feature across all trees
3. Calculate sumGain, frequency, and meanGain for each variable
4. Select top variables by importance

**For Interaction Detection:**
1. Analyze parent-child relationships in tree nodes
2. Identify strong interactions: child gain > parent gain AND different variables
3. Aggregate interaction importance across all trees
4. Calculate sumGain and frequency for each parent:child pair
5. Create interaction features: parent × child (multiplicative)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
from xgboost import XGBRegressor

# Fit tree model (REQUIRED before step_eix)
tree_model = XGBRegressor(n_estimators=100, max_depth=3)
tree_model.fit(train_data.drop('target', axis=1), train_data['target'])

# Basic usage - find and create top interactions
.step_eix(
    tree_model=tree_model,
    outcome='target',
    option='interactions',
    top_n=10
)

# Conservative - only strong interactions
.step_eix(
    tree_model=tree_model,
    outcome='sales',
    option='interactions',
    min_gain=0.1,
    top_n=5
)

# Select important variables only (no interactions)
.step_eix(
    tree_model=tree_model,
    outcome='revenue',
    option='variables',
    top_n=15,
    create_interactions=False
)

# Both variables and interactions
.step_eix(
    tree_model=tree_model,
    outcome='target',
    option='both',
    top_n=20,
    min_gain=0.05
)

# Inspect importance after prep
prepped = recipe().step_eix(
    tree_model=tree_model,
    outcome='y'
).prep(train_data)

eix_step = prepped.prepared_steps[0]

# Get importance table
importance = eix_step.get_importance()
print(importance.head())

# Get interactions to be created
interactions = eix_step.get_interactions()
for inter in interactions:
    print(f"{inter['parent']} × {inter['child']} → {inter['name']}")
```

**Column Naming:**
- Variables: Original column names
- Interactions: `parent_x_child` format (e.g., `temperature_x_humidity`)

**Use cases:**
- Feature selection based on tree model analysis
- Identifying important variable interactions from tree structure
- Creating interaction features for linear models
- Transfer knowledge from tree models to simpler models
- Understanding which variable pairs are most informative

**Advantages:**
- Leverages existing tree model (XGBoost, LightGBM)
- Direct tree structure analysis (no PDP computation required)
- Identifies meaningful interactions with high gain
- Automatic interaction feature creation
- Works with any downstream model

**Comparison with alternatives:**
- vs. **step_interact()**: EIX uses tree model gain (data-driven), step_interact() creates all pairwise interactions (exhaustive)
- vs. **step_safe()**: EIX uses tree structure directly, SAFE uses partial dependence plots (PDP)
- vs. **step_poly()**: EIX creates multiplicative interactions, step_poly() creates polynomial features
- vs. **step_splitwise()**: EIX focuses on interactions, SplitWise focuses on thresholds

**When to use EIX:**
- ✅ Have a well-performing tree model (XGBoost/LightGBM)
- ✅ Want to identify important interactions from tree structure
- ✅ Need interaction features for linear/simple models
- ✅ Want data-driven feature selection
- ✅ Tree model performs better than simple model

**When NOT to use EIX:**
- ❌ Don't have a fitted tree model
- ❌ Tree model doesn't capture interactions well
- ❌ Very simple relationships (no interactions)
- ❌ Tree model overfits severely

**Performance considerations:**
- Speed: Fast - just analyzes existing tree structure (no retraining)
- Depends on tree size: O(n_trees × avg_depth)
- 100 trees × depth 3: ~0.1-0.2 seconds
- Creating interaction features: O(n_observations)

**Dependencies:**
Requires: xgboost or lightgbm
```bash
pip install xgboost lightgbm
```

**Reference:** EIX Library - https://github.com/ModelOriented/EIX

**Note:** This is a supervised step - requires outcome during prep() and pre-fitted tree model

---

## Data Quality Filters

#### `step_zv(columns=None)`
Remove zero variance (constant) columns.

**Parameters:**
- `columns` (list, str, or None): Columns to check (None = all numeric)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove all constant columns
.step_zv()

# Check specific columns
.step_zv(["x1", "x2", "x3"])
```

**Use case:** Always run early in recipe

---

#### `step_nzv(columns=None, freq_cut=19.0, unique_cut=10.0)`
Remove near-zero variance columns.

**Parameters:**
- `columns` (list, str, or None): Columns to check (None = all numeric)
- `freq_cut` (float): Frequency ratio threshold (default: 19.0 = 95/5 ratio)
- `unique_cut` (float): Unique value percentage threshold (default: 10%)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Default thresholds
.step_nzv()

# More aggressive (catches more near-constant columns)
.step_nzv(freq_cut=10.0, unique_cut=5.0)

# More conservative
.step_nzv(freq_cut=50.0, unique_cut=20.0)
```

**Use case:** Remove nearly constant features that add little information

---

#### `step_lincomb(columns=None, threshold=1e-5)`
Remove linear combinations (redundant features).

**Parameters:**
- `columns` (list, str, or None): Columns to check (None = all numeric)
- `threshold` (float): Tolerance for linear dependency (default: 1e-5)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove linearly dependent features
.step_lincomb()

# More strict tolerance
.step_lincomb(threshold=1e-8)

# Specific columns
.step_lincomb(all_numeric_predictors())
```

**Use case:** Detect features that are exact linear combinations of others

---

#### `step_filter_missing(columns=None, threshold=0.5)`
Remove columns with high missing value proportion.

**Parameters:**
- `columns` (list, str, or None): Columns to check (None = all columns)
- `threshold` (float): Maximum proportion of missing values (default: 0.5)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove columns with >50% missing
.step_filter_missing()

# More aggressive (remove >30% missing)
.step_filter_missing(threshold=0.3)

# Check specific columns
.step_filter_missing(all_numeric_predictors(), threshold=0.4)
```

**Use case:** Run before imputation to remove unsalvageable columns

---

## Dimensionality Reduction

#### `step_ica(columns=None, num_comp=None, algorithm="parallel", max_iter=200)`
Independent Component Analysis.

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `num_comp` (int or None): Number of components
- `algorithm` (str): "parallel" or "deflation"
- `max_iter` (int): Maximum iterations (default: 200)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic ICA
.step_ica(all_numeric_predictors(), num_comp=5)

# Deflation algorithm
.step_ica(all_numeric_predictors(),
    num_comp=10,
    algorithm="deflation")
```

**Use case:** Blind source separation, non-Gaussian signals

---

#### `step_kpca(columns=None, num_comp=None, kernel="rbf", gamma=None)`
Kernel PCA for non-linear dimensionality reduction.

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `num_comp` (int or None): Number of components
- `kernel` (str): "linear", "poly", "rbf", "sigmoid"
- `gamma` (float or None): Kernel coefficient (None = auto)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# RBF kernel
.step_kpca(all_numeric_predictors(), num_comp=5, kernel="rbf")

# Polynomial kernel
.step_kpca(all_numeric_predictors(),
    num_comp=3,
    kernel="poly")

# Custom gamma
.step_kpca(all_numeric_predictors(),
    num_comp=5,
    kernel="rbf",
    gamma=0.1)
```

**Use case:** Non-linear relationships, manifold learning

---

#### `step_pls(columns=None, outcome=None, num_comp=None)`
Partial Least Squares (supervised dimensionality reduction).

**Parameters:**
- `columns` (list, str, or None): Predictor columns (None = all numeric except outcome)
- `outcome` (str or None): Outcome column name (required)
- `num_comp` (int or None): Number of components

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Basic PLS
.step_pls(all_numeric_predictors(), outcome="target", num_comp=5)

# Specific predictors
.step_pls(["x1", "x2", "x3", "x4"], outcome="y", num_comp=2)
```

**Use case:** High-dimensional regression, maximizes covariance with outcome

---

#### `step_sir(outcome, columns=None, n_directions=2, n_slices=10, standardize=True, prefix='SIR', drop_original=True)`
Sliced Inverse Regression (SIR) for supervised dimension reduction.

Projects predictors onto a low-dimensional central subspace that retains all information relevant to predicting the outcome. Unlike PCA, this uses the outcome to guide the projection, preserving predictive variation that PCA might discard (Li, 1991).

**Parameters:**
- `outcome` (str): Name of the outcome variable (required — supervised step)
- `columns` (list of str or selector, optional): Columns to project — defaults to all numeric predictors except outcome
- `n_directions` (int): Number of central subspace directions to retain (default: 2)
- `n_slices` (int): Number of slices for inverse regression estimation — more slices = finer approximation but requires more data (default: 10)
- `standardize` (bool): Whether to standardize predictors before computing directions (default: True)
- `prefix` (str): Prefix for output column names — e.g., `SIR_1`, `SIR_2` (default: `'SIR'`)
- `drop_original` (bool): Whether to drop original predictor columns (default: True)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# 2 SIR directions (default)
.step_sir(outcome='y', n_directions=2)

# More directions for complex response surface
.step_sir(outcome='sales', n_directions=5, n_slices=15)

# Keep original columns alongside SIR directions
.step_sir(outcome='y', n_directions=3, drop_original=False)
```

**Creates:** Columns `SIR_1`, `SIR_2`, ..., `SIR_{n_directions}`.

**Use case:** High-dimensional predictors where some dimensions are irrelevant to the outcome. Better than PCA when you want outcome-informed dimension reduction. Requires continuous outcome variable.

---

#### `step_scaled_pca(outcome, columns=None, n_components=2, scale_method='ols', skip=False, id=None)`
Scaled PCA — supervised dimension reduction via predictive scaling.

Before computing PCA, each predictor is rescaled by its regression coefficient from a simple regression on the outcome. This gives higher weight to predictors with stronger linear relationships to the target (Bair et al., 2006).

**Parameters:**
- `outcome` (str): Name of the outcome variable (required — supervised step)
- `columns` (list of str or selector, optional): Columns to transform — defaults to all numeric predictors except outcome
- `n_components` (int): Number of principal components to retain (default: 2)
- `scale_method` (str): How to compute scaling weights: `'ols'` (OLS regression slope, default), `'ridge'` (Ridge regression, alpha=1.0), `'correlation'` (Pearson), `'abs_correlation'` (absolute Pearson)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Supervised PCA with OLS weighting
.step_scaled_pca(outcome='y', n_components=5)

# Ridge-weighted PCA (more stable with collinear predictors)
.step_scaled_pca(outcome='sales', scale_method='ridge', n_components=3)

# Correlation-weighted PCA
.step_scaled_pca(outcome='revenue', scale_method='abs_correlation', n_components=10)
```

**Creates:** Columns `SPCA_1`, `SPCA_2`, ..., `SPCA_{n_components}`.

**Use case:** Improvement over unsupervised PCA when you want components that explain both predictor variance AND target variance. Useful for high-dimensional regression problems.

---

#### `step_fpca(columns=None, n_components=2, smooth=False, n_basis=10, skip=False, id=None)`
Functional PCA for windowed/panel time series features.

Treats a set of ordered columns (e.g., lag_1 through lag_24) as a single functional observation and extracts principal component scores that capture dominant patterns across the window.

**Parameters:**
- `columns` (list of str): Ordered columns representing the functional observation (e.g., `['lag_1', 'lag_2', ..., 'lag_24']`). **Order matters!**
- `n_components` (int): Number of functional principal components to retain (default: 2)
- `smooth` (bool): Whether to apply B-spline smoothing before FPCA (default: False)
- `n_basis` (int): Number of B-spline basis functions for smoothing (default: 10; only used when `smooth=True`)

The window columns are replaced by the `FPCA_<k>` score columns (verified by running the step on a 5-column frame: output columns `y, FPCA_1, FPCA_2, FPCA_3`).

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# 3 functional PCs from 24-hour lag window
.step_fpca(
    columns=[f"lag_{i}" for i in range(1, 25)],
    n_components=3,
    smooth=True
)
# Creates: FPCA_1, FPCA_2, FPCA_3

# More components without smoothing
.step_fpca(
    columns=["hour_0", "hour_1", ..., "hour_47"],
    n_components=5,
    smooth=False
)
```

**Creates:** Columns `FPCA_1`, `FPCA_2`, ..., `FPCA_{n_components}`.

**Use case:** Reduce dimensionality of lagged feature sets (e.g., from `step_lag`) while preserving temporal structure. Especially useful for electricity load, IoT sensor data, or any application with many lag features.

---

## Advanced Feature Selection

#### `step_vip(outcome, threshold=1.0, num_comp=2)`
Variable Importance in Projection via PLS.

**Parameters:**
- `outcome` (str): Outcome column name (required)
- `threshold` (float): VIP threshold (default: 1.0)
- `num_comp` (int): Number of PLS components (default: 2)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep features with VIP > 1.0
.step_vip(outcome="target", threshold=1.0, num_comp=5)

# More selective
.step_vip(outcome="sales", threshold=1.5, num_comp=3)
```

**Use case:** PLS-based feature importance

---

#### `step_boruta(outcome, max_iter=100, random_state=None, perc=100, alpha=0.05)`
Boruta all-relevant feature selection.

**Parameters:**
- `outcome` (str): Outcome column name (required)
- `max_iter` (int): Maximum iterations (default: 100)
- `random_state` (int or None): Random seed
- `perc` (int): Percentile for shadow importance (default: 100)
- `alpha` (float): P-value threshold (default: 0.05)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Default Boruta
.step_boruta(outcome="target", max_iter=100, random_state=42)

# More iterations for stability
.step_boruta(outcome="target", max_iter=200, alpha=0.01)
```

**Use case:** Find all relevant features, not just best subset

---

#### `step_rfe(outcome, n_features=None, step=1, estimator=None)`
Recursive Feature Elimination.

**Parameters:**
- `outcome` (str): Outcome column name (required)
- `n_features` (int or None): Number of features to select (None = select half)
- `step` (int): Features to remove per iteration (default: 1)
- `estimator` (object or None): Sklearn estimator (None = auto-select)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Select 10 features
.step_rfe(outcome="target", n_features=10)

# Remove 2 features per iteration
.step_rfe(outcome="target", n_features=15, step=2)

# Custom estimator
from sklearn.ensemble import RandomForestRegressor
.step_rfe(outcome="target",
    n_features=20,
    estimator=RandomForestRegressor(n_estimators=100))
```

**Use case:** Backward selection with model-based importance

---

#### `step_mrmr(outcome, columns=None, n_features=10, relevance_method='f_regression', redundancy_method='correlation', scheme='MID')`
Minimum Redundancy Maximum Relevance (MRMR) feature selection.

Selects features that maximize relevance to the target while minimizing redundancy (inter-feature correlation). Jointly optimizes what `step_filter_mutual_info` (relevance only) and `step_corr` (redundancy only) do separately.

**Parameters:**
- `outcome` (str): Name of the outcome variable (required — supervised step)
- `columns` (list of str or selector, optional): Candidate columns — defaults to all numeric predictors
- `n_features` (int or float): Number of features to select. If float in (0, 1), interpreted as fraction (default: 10)
- `relevance_method` (str): Method for feature-target relevance: `'f_regression'` (F-statistic, default), `'mutual_info'` (mutual information), `'correlation'` (absolute Pearson)
- `redundancy_method` (str): Method for feature-feature redundancy: `'correlation'` (absolute Pearson, default), `'mutual_info'`
- `scheme` (str): MRMR scoring scheme: `'MID'` (relevance − redundancy, default), `'MIQ'` (relevance ÷ redundancy)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Select top 10 MRMR features
.step_mrmr(outcome='target', n_features=10)

# Use mutual information for both relevance and redundancy
.step_mrmr(
    outcome='sales',
    n_features=15,
    relevance_method='mutual_info',
    redundancy_method='mutual_info'
)

# Select 30% of features using MIQ scheme
.step_mrmr(outcome='y', n_features=0.3, scheme='MIQ')
```

**Use case:** Better feature subsets than relevance-only or redundancy-only filtering. Particularly valuable when predictors are correlated and you want a compact, informative set.

---

#### `step_dt_pred_features(outcome, columns=None, variables_per_tree='all', max_depth=3, min_samples_leaf=20, task='regression', n_trees=1, random_state=None, drop_original=False)`
Generate new features from decision tree predictions on feature combinations.

Fits shallow decision trees on groups of input variables against the outcome, then uses the tree's predictions as new features. Captures nonlinear interactions without explicit specification.

**Parameters:**
- `outcome` (str): Name of the outcome variable (required — supervised step)
- `columns` (list of str or selector, optional): Columns to use as inputs — defaults to all numeric predictors
- `variables_per_tree` (int or `'all'`): Number of variables per tree. `'all'` uses all columns in one tree; int creates one tree per sliding window of that size (default: `'all'`)
- `max_depth` (int): Maximum depth of the decision trees (default: 3)
- `min_samples_leaf` (int): Minimum samples in each leaf (default: 20)
- `task` (str): `'regression'` (DecisionTreeRegressor, default) or `'classification'` (DecisionTreeClassifier)
- `n_trees` (int): Number of trees. If > 1, each tree uses a different random subset of features (default: 1)
- `random_state` (int or None): Random state for reproducibility
- `drop_original` (bool): Whether to drop original columns (default: False)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Single tree using all predictors
.step_dt_pred_features(outcome='y', max_depth=3)

# Multiple shallow trees for interaction discovery
.step_dt_pred_features(
    outcome='sales',
    n_trees=5,
    variables_per_tree=3,
    random_state=42
)

# Pairs of features
.step_dt_pred_features(outcome='y', variables_per_tree=2, max_depth=2)
```

**Creates:** New columns `dt_pred_1`, `dt_pred_2`, ..., `dt_pred_N` (one per tree).

**Use case:** Automatic interaction discovery for linear models — the tree captures non-linear interactions and the resulting predictions become a composite feature.

---

## Basis Functions

#### `step_bs(column, degree=3, df=None, knots=None)`
B-spline basis functions.

**Parameters:**
- `column` (str): Column to create splines for
- `degree` (int): Spline degree (default: 3 for cubic)
- `df` (int or None): Degrees of freedom (number of basis functions)
- `knots` (int or None): Number of internal knots (alternative to df)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Cubic B-splines with 5 df
.step_bs("age", degree=3, df=5)

# Quadratic splines with 3 knots
.step_bs("temperature", degree=2, knots=3)
```

**Use case:** Non-linear relationships, smooth curves

---

#### `step_ns(column, df=None, knots=None)`
Natural spline basis functions (linear beyond boundaries).

**Parameters:**
- `column` (str): Column to create splines for
- `df` (int or None): Degrees of freedom
- `knots` (int or None): Number of internal knots (alternative to df)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Natural splines with 4 df
.step_ns("x", df=4)

# Natural splines with 2 knots
.step_ns("time", knots=2)
```

**Use case:** Better extrapolation behavior than B-splines

---

#### `step_poly(columns, degree=2, include_interactions=False, inplace=True)`
Polynomial features.

**Parameters:**
- `columns` (list, str, or callable): Column selector (supports selectors)
- `degree` (int): Maximum polynomial degree (default: 2)
- `include_interactions` (bool): Include cross terms (default: False)
- `inplace` (bool): Replace original columns or keep them (default: True)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Quadratic features (x, x^2)
.step_poly(["x1", "x2"], degree=2, include_interactions=False)

# Quadratic with interactions (x, x^2, x*y, y, y^2)
.step_poly(["x", "y"], degree=2, include_interactions=True)

# Selector support
.step_poly(all_numeric_predictors(), degree=3)

# Keep original columns
.step_poly(["feature"], degree=2, inplace=False)
```

**Note:** Automatically replaces spaces with underscores in feature names

---

#### `step_harmonic(column, frequency=1, period=1.0)`
Harmonic (Fourier) basis functions.

**Parameters:**
- `column` (str): Column to create harmonics for
- `frequency` (int): Number of harmonics/cycles (default: 1)
- `period` (float): Period of seasonality (default: 1.0)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Single harmonic
.step_harmonic("time", frequency=1, period=12)

# Multiple harmonics
.step_harmonic("day_of_year", frequency=3, period=365)
```

**Use case:** Periodic patterns, seasonality

---

## Discretization

#### `step_discretize(columns=None, num_breaks=4, method="quantile", labels=None)`
Discretize numeric columns into bins.

**Parameters:**
- `columns` (list, str, or None): Columns to discretize (None = all numeric)
- `num_breaks` (int): Number of bins (default: 4)
- `method` (str): "quantile" (equal-frequency) or "width" (equal-width)
- `labels` (list or None): Custom bin labels (None = auto-generate)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Quartiles
.step_discretize(["age", "income"], num_breaks=4, method="quantile")

# Equal-width bins
.step_discretize(["price"], num_breaks=5, method="width")

# Custom labels
.step_discretize(["score"],
    num_breaks=3,
    labels=["low", "medium", "high"])
```

**Note:** Automatically excludes datetime columns

---

#### `step_cut(columns, breaks, labels=None, include_lowest=True)`
Cut at specified thresholds.

**Parameters:**
- `columns` (list): Columns to cut
- `breaks` (dict): Column → list of breakpoints
- `labels` (dict or None): Column → list of labels
- `include_lowest` (bool): Include lowest value in first bin (default: True)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Custom breakpoints
.step_cut(
    columns=["age"],
    breaks={"age": [0, 18, 35, 50, 65, 100]},
    labels={"age": ["child", "young_adult", "adult", "middle_age", "senior"]}
)

# Multiple columns
.step_cut(
    columns=["temperature", "humidity"],
    breaks={
        "temperature": [0, 10, 20, 30],
        "humidity": [0, 30, 60, 100]
    }
)
```

---

#### `step_percentile(columns=None, num_breaks=100, as_integer=True)`
Convert to percentile ranks.

**Parameters:**
- `columns` (list, str, or None): Columns to transform (None = all numeric)
- `num_breaks` (int): Number of percentile bins (default: 100 for 0-100 scale)
- `as_integer` (bool): Return integer percentiles (default: True)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Convert to 0-100 percentiles
.step_percentile(["score", "rating"])

# Deciles (0-10 scale)
.step_percentile(["value"], num_breaks=10)

# Float percentiles
.step_percentile(["metric"], as_integer=False)
```

**Use case:** Normalize skewed distributions while preserving ranks

---

#### `step_optimal_bin(outcome, columns=None, max_n_bins=5, min_bin_size=0.05, monotonic_trend=None, strategy='cart', output_type='bin_index')`
Supervised optimal binning with monotonicity constraints.

Finds mathematically optimal bin boundaries that maximize the predictive relationship between each numeric predictor and the outcome.

**Parameters:**
- `outcome` (str): Name of the outcome variable (required — supervised step)
- `columns` (list of str or selector, optional): Numeric columns to bin — defaults to all numeric predictors except outcome
- `max_n_bins` (int): Maximum number of bins per variable (default: 5)
- `min_bin_size` (float): Minimum fraction of observations per bin, 0–1 (default: 0.05)
- `monotonic_trend` (str or None): Monotonicity constraint — `'ascending'`, `'descending'`, `'auto'` (detect via Spearman), `'auto_heuristic'`, `'peak'`, `'valley'`, or `None` (no constraint) (default: None)
- `strategy` (str): Binning algorithm — `'cart'` (decision tree, default), `'quantile'` (equal frequency), `'uniform'` (equal width), `'mdlp'` (minimum description length)
- `output_type` (str): Output encoding — `'bin_index'` (integer 0..K-1, default), `'woe'` (weight of evidence), `'bin_mean'` (mean target per bin), `'boundaries'` (one-hot per bin)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Auto-monotone CART binning (recommended for linear models)
.step_optimal_bin(outcome='default', monotonic_trend='auto')

# Max 4 bins with ascending constraint
.step_optimal_bin(outcome='revenue', max_n_bins=4, monotonic_trend='ascending')

# WoE encoding for logistic regression
.step_optimal_bin(outcome='churn', output_type='woe')
```

**Use case:** Supervised discretization for credit scoring, risk models, or any domain requiring monotone relationship constraints. CART strategy finds the statistically optimal split points.

---

## Interactions & Ratios

#### `step_interact(interactions, separator="_x_")`
Create multiplicative interaction features.

**Parameters:**
- `interactions`: Can be:
  - List of column pairs: `[("x1", "x2"), ("x1", "x3")]`
  - List of columns: `["x1", "x2", "x3"]` (all pairwise)
  - Selector function: `all_numeric_predictors()` (all pairwise)
- `separator` (str): Separator for interaction names (default: "_x_")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Specific interactions
.step_interact([("temperature", "humidity"), ("price", "quantity")])

# All pairwise interactions from list
.step_interact(["x1", "x2", "x3"])  # Creates x1_x_x2, x1_x_x3, x2_x_x3

# All numeric predictor interactions
.step_interact(all_numeric_predictors())

# Custom separator
.step_interact([("a", "b")], separator="*")  # Creates a*b
```

**Creates:** New columns with multiplicative interactions

---

#### `step_ratio(ratios, offset=1e-10, separator="_per_")`
Create ratio features.

**Parameters:**
- `ratios` (list): List of (numerator, denominator) column pairs
- `offset` (float): Added to denominator to avoid division by zero (default: 1e-10)
- `separator` (str): Separator for ratio names (default: "_per_")

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Single ratio
.step_ratio([("revenue", "cost")])  # Creates revenue_per_cost

# Multiple ratios
.step_ratio([
    ("sales", "inventory"),
    ("profit", "revenue"),
    ("clicks", "impressions")
])

# Custom separator and offset
.step_ratio([("numerator", "denominator")],
    offset=0.001,
    separator="_div_")
```

**Use case:** Financial ratios, rates, efficiency metrics

---

#### `step_math_features(columns, functions, drop_original=False, prefix=None, missing_values='ignore')`
Cross-column mathematical aggregation features.

Computes row-wise aggregations across groups of numeric columns, creating summary statistics as new features.

**Parameters:**
- `columns` (list of str or selector): Columns to aggregate across
- `functions` (list of str or callable): Aggregation functions: `'sum'`, `'mean'`, `'prod'`, `'min'`, `'max'`, `'std'`, `'median'`, `'range'`. Also supports custom callables taking a 2D array and returning a 1D array.
- `drop_original` (bool): Whether to drop original columns after creating aggregated features (default: False)
- `prefix` (str or None): Prefix for new column names. If given, names are `{prefix}_{func}`; otherwise `{col1}_{col2}_..._{func}` (default: None)
- `missing_values` (str): NaN handling — `'ignore'` (nanmean etc., default), `'raise'`, `'propagate'`

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Row-wise mean and max across price columns
.step_math_features(
    columns=["price_jan", "price_feb", "price_mar"],
    functions=["mean", "max", "range"],
    prefix="price"
)
# Creates: price_mean, price_max, price_range

# Sum of all numeric predictors
.step_math_features(
    columns=all_numeric_predictors(),
    functions=["sum"]
)
```

**Use case:** Summarize groups of related columns (e.g., price across months, sensor readings across channels) without manual feature engineering.

---

#### `step_relative_features(columns, reference, functions, drop_original=False, fill_value=None)`
Create ratio and difference features relative to a reference column.

Computes ratio, difference, or percentage change of selected columns relative to a single reference column.

**Parameters:**
- `columns` (list of str or selector): Columns to transform
- `reference` (str): Reference column name
- `functions` (list of str): Operations to apply — `'ratio'` (col/ref), `'difference'` (col - ref), `'pct_diff'` ((col - ref)/ref)
- `drop_original` (bool): Whether to drop original columns (default: False)
- `fill_value` (float or None): Value when reference is zero (for ratio/pct_diff) — defaults to NaN

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Price relative to baseline
.step_relative_features(
    columns=["price_a", "price_b", "price_c"],
    reference="price_baseline",
    functions=["ratio", "difference"]
)
# Creates: price_a_ratio, price_a_difference, price_b_ratio, etc.

# Percentage change vs prior period
.step_relative_features(
    columns=["revenue", "cost"],
    reference="prior_period",
    functions=["pct_diff"]
)
```

**Use case:** Market relative performance, seasonally adjusted comparisons, cross-product price benchmarking.

---

## Row Operations

> **Row filtering, sampling and sorting are not recipe steps.** The library has no row-filter, row-slice, row-sample, sort or shuffle step. Do those in pandas before the recipe (`df.query(...)`, `df.sort_values("date")`, `df.sample(frac=0.8, random_state=1)`), and use the steps below inside it. Chapter 181 (Row Operations) covers the real row-level steps: `step_naomit`, `step_outlier`, `step_hampel`, `step_winsorizer`, `step_outlier_trimmer` and `step_clean_anomalies`.

#### `step_mutate(transformations)`
Create or modify columns using custom functions.

**Parameters:**
- `transformations` (dict): Column names → transformation functions

**Example:**
```python title="Illustrative: syntax. invalid syntax"
import numpy as np

# Create new columns
.step_mutate({
    "log_value": lambda df: np.log(df["value"] + 1),
    "total": lambda df: df["quantity"] * df["price"],
    "is_weekend": lambda df: df["date"].dt.dayofweek >= 5
})

# Modify existing columns
.step_mutate({
    "age": lambda df: df["age"].clip(0, 100)
})
```

**Note:** Functions receive full DataFrame and return Series

---

#### `step_rm(columns)`
Remove columns from dataset.

**Parameters:**
- `columns` (str, list, or callable): Columns to remove

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove specific columns
.step_rm(["temp_col", "unused"])

# Remove with selector
.step_rm(starts_with("temp_"))

# Single column
.step_rm("id")
```

---

#### `step_select(columns)`
Keep only specified columns (inverse of step_rm).

**Parameters:**
- `columns` (str, list, or callable): Columns to keep

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Keep specific columns
.step_select(["x1", "x2", "target"])

# Keep with selector
.step_select(all_numeric())

# Keep single column
.step_select("important_feature")
```

---

#### `step_naomit(columns=None)`
Remove rows with missing values.

**Parameters:**
- `columns` (list, str, or None): Columns to check for NAs (None = all columns)

**Example:**
```python title="Illustrative: syntax. invalid syntax"
# Remove rows with any NA
.step_naomit()

# Remove rows with NA in specific columns
.step_naomit(["target", "key_feature"])

# Common pattern after lag features
.step_lag(["sales"], lags=[1, 2, 3])
.step_naomit()  # Remove rows with NA from lagging
```

---

## Recent Additions (2026-10)

#### `step_degree_days(temperature_column='temperature', kind='hdd', base=None, base_grid=None, outcome=None, alpha=0.05, suffix=None)`
Adds a heating (`kind='hdd'`) or cooling (`'cdd'`) degree-day column from a temperature column. When `base` is `None` the base temperature is chosen by fit over `base_grid`. Supervised: it needs the outcome. The prepared step exposes `diagnostics`, including a kink test (does a hinge in temperature beat a straight line?). Because the base is searched, the kink p-value is optimistic.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_degree_days(temperature_column="temperature", kind="hdd", outcome="gas_demand")
```

#### `step_ragged_edge(date_column=None, rule='M', as_of=None, agg='mean', columns=None, group_by=None)`
Aggregates to `rule` periods (default monthly) using only observations dated on or before `as_of`, so a mixed-frequency or late-arriving series is built the way it would have looked at that date. `date_col=` and `time_column=` are accepted aliases for `date_column=`.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_ragged_edge(date_column="date", rule="M", as_of="2024-01-01")
```

#### `step_inverse_log(columns=None, smearing=1.0, residual_column=None, offset=0.0, suffix='_orig', inplace=False)`
Back-transforms log-scale columns as `exp(x) * smearing - offset`, writing `<col>_orig` unless `inplace=True`. `smearing` is a number or `'duan'`; with `'duan'`, `residual_column` must name a column of log-scale residuals present in the training data, and the step multiplies by Duan's smearing factor so the result estimates the conditional mean rather than the median. The factor is also available directly as `py_recipes.smearing_factor(residuals)`.

```python title="Illustrative: NameError. NameError: name 'residuals' is not defined"
from py_recipes import smearing_factor
factor = smearing_factor(residuals)          # mean(exp(residuals))
rec = recipe().step_inverse_log(["pred"], smearing="duan", residual_column="resid")
```

---

## Column Selectors

**Available Selectors:**

```python title="Illustrative: NameError. NameError: name 'all_predictors' is not defined"
# Role-based selectors
all_predictors()           # All features except outcome
all_outcomes()             # Outcome column(s)
all_numeric_predictors()   # Numeric predictors (excludes outcome, datetime)
all_nominal_predictors()   # Categorical predictors

# Type-based selectors
all_numeric()              # All numeric columns
all_nominal()              # All categorical columns
all_datetime()             # All datetime columns

# Role selector. The public name is has_role_selector; type selection is all_numeric().
has_role_selector("predictor")

# Pattern-based selectors
starts_with("prefix_")     # Columns starting with prefix
ends_with("_suffix")       # Columns ending with suffix
contains("substring")      # Columns containing substring
matches("regex_pattern")   # Columns matching regex

# Combining selectors
from py_recipes.selectors import union, intersection

union(all_numeric(), starts_with("x_"))      # Numeric OR starts with "x_"
intersection(all_predictors(), all_numeric())  # Numeric AND predictor
```

### Context-Aware Selectors

**Important:** Selectors like `all_numeric_predictors()` are context-aware and automatically exclude the outcome column when used within a recipe. The outcome is extracted from the formula and propagated via a DataFrame attribute.

**Example:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_recipes import recipe, all_numeric_predictors

# Outcome 'y' is automatically excluded from selector results
rec = (
    recipe()
    .step_normalize(all_numeric_predictors())  # Normalizes all numeric except 'y'
    .step_pca(all_numeric_predictors(), num_comp=5)  # PCA on predictors only
)

# During prep the outcome is taken from the recipe formula (or the `outcome=` argument) and excluded
prepped = rec.prep(train_data, outcome="y")
```

**How it works:**
1. When a recipe is prepped with a formula, the outcome column(s) are identified
2. This information is attached to the DataFrame as an attribute
3. `all_numeric_predictors()` and similar selectors check for this attribute
4. The outcome column is automatically excluded from the selection results

This prevents accidentally including the target variable in feature transformations, which would cause data leakage.

---

## Chaining Supervised Steps

### Overview

Supervised steps can be **chained together** to create powerful feature engineering pipelines. This is especially effective with **per-group preprocessing** where each group gets independent transformations.

### Common Patterns

#### Pattern 1: Feature Creation → Feature Selection

Create features with one step, then select the most important with another:

```python title="Illustrative: syntax. unexpected indent"
from sklearn.ensemble import RandomForestRegressor
recipe()
    .step_normalize()  # Normalize features first
    .step_safe_v2(     # Create SAFE threshold features
        surrogate_model=GradientBoostingRegressor(n_estimators=50),
        outcome='target',
        penalty=5.0,
        max_thresholds=3,
        keep_original_cols=True,
        feature_type='numeric',
        output_mode='both'
    )
    .step_select_permutation(  # Select most important features
        outcome='target',
        model=RandomForestRegressor(n_estimators=50),
        top_n=10,
        n_repeats=10
    )
```

**What happens**:
1. Normalize standardizes all numeric features
2. SAFE creates new threshold features (e.g., `price_gt_50`)
3. Permutation selection evaluates ALL features (original + SAFE-created)
4. Top 10 most important features are kept

#### Pattern 2: Progressive Filtering

Chain multiple filters to progressively narrow down features:

```python title="Illustrative: syntax. unexpected indent"
recipe()
    .step_normalize()
    .step_filter_anova(outcome='y', top_n=20)        # ANOVA: Keep top 20
    .step_filter_rf_importance(outcome='y', top_n=10) # RF: Narrow to top 10
    .step_select_permutation(outcome='y', top_n=5)    # Permutation: Final top 5
```

**What happens**:
- Stage 1: ANOVA filters 50 features → 20 features
- Stage 2: RF importance filters 20 → 10 features
- Stage 3: Permutation selection filters 10 → 5 features

#### Pattern 3: Lag Creation → Selection

Create lag features, then let selection find the most predictive lags:

```python title="Illustrative: syntax. unexpected indent"
from sklearn.ensemble import RandomForestRegressor
recipe()
    .step_lag(['sales', 'price', 'inventory'], lags=[1, 2, 3, 7, 14, 30])
    .step_naomit()  # Remove NAs from lags
    .step_normalize()
    .step_select_permutation(
        outcome='sales',
        model=RandomForestRegressor(n_estimators=50),
        top_n=10
    )
```

**What happens**:
1. Creates 18 lag features (3 variables × 6 lags)
2. Removes rows with NAs from lags
3. Normalizes all features
4. Selects top 10 most predictive features (mix of original and lags)

### Per-Group Chaining

When using `per_group_prep=True`, **each group gets independent feature engineering**:

```python title="Illustrative: syntax. positional argument follows keyword argument"
rec = (
    recipe()
    .step_normalize()
    .step_safe_v2(outcome='target', ...)
    .step_select_permutation(outcome='target', top_n=5)
)

wf = workflow().add_recipe(rec).add_model(linear_reg())

# Each country gets its own recipe pipeline
fit = wf.fit_nested(train, group_col='country', per_group_prep=True)
```

**Per-Group Behavior**:
- **USA**: May select features [x1, x2, x1_gt_100, x3, x5]
- **UK**: May select features [x2, x3, x4, x2_gt_50, x7]
- **Canada**: May select features [x1, x3, x5, x6, x8]

Each country gets:
- Its own normalization parameters (mean/std)
- Its own SAFE threshold features
- Its own feature selection

**View feature differences**:
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
comparison = fit.get_feature_comparison()
# DataFrame showing which features each group uses
```

### Step Order Considerations

#### ✅ Recommended Order

```python title="Illustrative: syntax. unexpected indent"
# GOOD: Normalize → Create Features → Select Features
recipe()
    .step_normalize()         # Normalize first
    .step_safe_v2(...)         # Create features
    .step_select_permutation() # Select features
```

**Why**:
- Normalization sees all original features
- Feature creation works on normalized data
- Selection evaluates both original and created features

#### ✅ Alternative Order (Also Works)

```python title="Illustrative: syntax. unexpected indent"
# ALSO GOOD: Select → Normalize
recipe()
    .step_select_permutation() # Select features first
    .step_normalize()          # Normalize only selected features
```

**Why**:
- After fix to `step_normalize()`, both orders work
- Normalization gracefully handles missing columns

### Technical Details

#### How Chaining Works

During **prep() phase** (training):
1. Each step sees data as it flows through previous steps
2. Supervised steps can see and use the outcome column
3. Each step returns a **new prepared instance** (immutable pattern)
4. With `per_group_prep=True`, each group gets independent step instances

During **bake() phase** (prediction):
1. Data flows through prepared steps in order
2. Each step transforms data based on its training-time state
3. Feature selection steps remove columns
4. Normalization only transforms columns that still exist

#### Immutability Pattern

All supervised steps use `dataclasses.replace()` to ensure per-group independence:

```python
def prep(self, data, training=True):
    # Compute in local variables
    scores = self._compute_scores(X, y)
    selected = self._select_features(scores)

    # Create new instance (immutable)
    prepared = replace(self)
    prepared._scores = scores
    prepared._selected_features = selected
    prepared._is_prepared = True
    return prepared
```

This ensures Group A's feature selection doesn't overwrite Group B's.

### Common Patterns by Use Case

#### Time Series Forecasting
```python title="Illustrative: syntax. unexpected indent"
recipe()
    .step_lag(['value'], lags=[1, 2, 3, 7, 30])     # Create lag features
    .step_rolling(['value'], window=7, stats=['mean', 'std'])  # Rolling stats
    .step_date('date', features=['month', 'day_of_week'])      # Date features
    .step_naomit()                                   # Remove NAs
    .step_normalize()                                # Normalize
    .step_select_permutation(outcome='value', top_n=10)  # Select top 10
```

#### High-Dimensional Data
```python title="Illustrative: syntax. unexpected indent"
recipe()
    .step_normalize()                                # Normalize
    .step_filter_roc_auc(outcome='y', top_p=0.3)     # Keep top 30%
    .step_pca(num_comp=20)                       # PCA to 20 components
    .step_select_permutation(outcome='y', top_n=10)  # Final selection
```

#### Interpretable Feature Engineering
```python title="Illustrative: syntax. unexpected indent"
recipe()
    .step_normalize()                                # Normalize
    .step_safe_v2(outcome='y', max_thresholds=2)     # SAFE thresholds
    .step_poly(['x1', 'x2'], degree=2)               # Polynomial features
    .step_select_shap(outcome='y', top_n=15)         # SHAP-based selection
```

### Troubleshooting

#### Issue: "Feature names should match those that were passed during fit"

**Cause**: Using an old version without the `step_normalize()` fix

**Solution**: Update to latest version (2025-11-10+) where `step_normalize()` handles missing columns gracefully

#### Issue: Different groups select very different features

**Diagnosis**: Working as intended! Per-group preprocessing adapts to each group's patterns

**Verify**:
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
comparison = fit.get_feature_comparison()
print(comparison)  # See which features each group uses
```

#### Issue: Feature selection step sees wrong columns

**Cause**: Step order - selection happens before feature creation

**Solution**: Ensure feature creation steps come BEFORE selection steps

---

## Recipe Lifecycle

### Overview

Recipes follow a two-phase lifecycle:
1. **Specification**: Define steps (lazy evaluation)
2. **Preparation**: Fit on training data
3. **Application**: Transform new data

### Phase 1: Specification

Define recipe steps **without executing them**:

```python
from py_recipes import recipe

# Create recipe specification
rec = (
    recipe()
    .step_normalize(['x1', 'x2'])
    .step_impute_median(['x1'])
    .step_dummy(['category'])
)

# At this point, NO transformations have been applied
# Recipe just stores the sequence of operations
```

### Phase 2: Preparation (prep)

Fit recipe on training data:

```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
# Prepare recipe (fit transformations)
prepped = rec.prep(train_data)

# Now recipe has learned:
# - Mean/std for normalization (from train_data)
# - Median for imputation (from train_data)
# - Category levels for dummy encoding (from train_data)
```

**What `prep()` does:**
- Computes statistics from training data (means, stds, medians, levels, etc.)
- Stores these in the prepared recipe
- Returns new PreparedRecipe object (immutable)

### Phase 3: Application (bake)

Transform new data using learned transformations:

```python title="Illustrative: NameError. NameError: name 'prepped' is not defined"
# Transform training data
train_transformed = prepped.bake(train_data)

# Transform test data (uses same stats from training)
test_transformed = prepped.bake(test_data)

# Transform future data
future_transformed = prepped.bake(future_data)
```

**What `bake()` does:**
- Applies transformations using stored statistics
- Does NOT recompute statistics (uses training-time values)
- Handles missing levels gracefully (adds zero columns for unseen categories)

### Complete Example

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_recipes import recipe
from py_workflows import workflow
from py_parsnip import linear_reg

# 1. Specification
rec = (
    recipe()
    .step_impute_median(['x1', 'x2'])
    .step_normalize(['x1', 'x2'])
    .step_dummy(['category'])
)

# 2. Integration with Workflow
wf = workflow().add_recipe(rec).add_model(linear_reg())

# 3. Fit (internally calls prep() then model fit)
fit = wf.fit(train_data)

# 4. Predict (internally calls bake() then model predict)
predictions = fit.predict(test_data)
```

### Key Principles

**1. Lazy Evaluation:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# These don't execute:
rec = recipe().step_normalize()  # Just recorded
rec = rec.step_impute_median()   # Just recorded

# This executes:
prepped = rec.prep(data)  # Computes stats
```

**2. Immutability:**
```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
# prep() returns NEW object
prepped = rec.prep(train)

# Original recipe unchanged
rec  # Still unprepared

# Can prepare multiple times with different data
prepped_a = rec.prep(data_a)
prepped_b = rec.prep(data_b)
```

**3. Training vs Test Consistency:**
```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
# CORRECT: Use same prepped recipe
prepped = rec.prep(train)
train_transformed = prepped.bake(train)  # Uses train stats
test_transformed = prepped.bake(test)    # Uses SAME train stats

# WRONG: Prep on test data
prepped_test = rec.prep(test)  # ✗ Data leakage!
```

---

## Per-Group Recipe Preparation

**Feature (2025-11-10):** Workflows support per-group recipe preparation for panel/grouped data.

### Overview

When `per_group_prep=True`, each group gets its own independently prepared recipe:
- Different means/stds for normalization
- Different medians for imputation
- Different PCA components
- Different feature selection

### Basic Usage

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg

# Create recipe
rec = (
    recipe()
    .step_normalize(['x1', 'x2'])
    .step_pca(num_comp=3)
)

# Create workflow
wf = workflow().add_recipe(rec).add_model(linear_reg())

# Fit with per-group preprocessing
nested_fit = wf.fit_nested(
    data,
    group_col='store_id',
    per_group_prep=True,     # Each store gets own recipe
    min_group_size=50        # Stores < 50 use global recipe
)
```

### How It Works

```python title="Illustrative: syntax. unterminated string literal (detected at line 5)"
# Pseudocode for per_group_prep=True

1. Fit global recipe on ALL data (fallback)
2. For each group:
   a. Extract group's data
   b. Check if len(group_data) >= min_group_size
   c. If yes:
      - prep(group_data)  # Group-specific recipe
      - bake(group_data)
   d. If no:
      - Use global recipe (warning issued)
      - bake(group_data)
3. Fit model on preprocessed group data
```

### When to Use

**✅ Use per_group_prep=True when:**
- Groups have different data distributions
- Feature scales vary dramatically across groups
- Need group-specific PCA components
- Feature importance differs by group
- Sufficient data per group (50+ observations)

**❌ Don't use when:**
- Groups have similar distributions
- Small groups (< 30-50 observations)
- Need consistent feature space across groups
- Interpretability is critical

### Examples

**Example 1: Different Normalization Per Group**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Arctic plant: temperature mean=-10°C, std=15°C
# Tropical plant: temperature mean=30°C, std=10°C

rec = recipe().step_normalize(['temperature', 'pressure'])
wf = workflow().add_recipe(rec).add_model(linear_reg())

nested_fit = wf.fit_nested(
    data,
    group_col='plant_id',
    per_group_prep=True
)

# Each plant normalized by its own operating range
```

**Example 2: Different PCA Components**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# USA facility: Complex patterns → 5 components
# Small EU facility: Simple patterns → 3 components

rec = recipe().step_pca(num_comp=5)
wf = workflow().add_recipe(rec).add_model(linear_reg())

nested_fit = wf.fit_nested(
    data,
    group_col='facility_id',
    per_group_prep=True,
    min_group_size=50
)
```

**Example 3: Different Feature Selection**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from sklearn.ensemble import RandomForestRegressor
# Urban regions: select population density, public transit
# Rural regions: select road network, vehicle ownership

rec = (
    recipe()
    .step_normalize()
    .step_select_permutation(outcome='sales', top_n=10, model=RandomForestRegressor(n_estimators=10, random_state=0))
)

wf = workflow().add_recipe(rec).add_model(linear_reg())

nested_fit = wf.fit_nested(
    data,
    group_col='region',
    per_group_prep=True
)
```

### Feature Comparison

See which features each group uses:

```python title="Illustrative: NameError. NameError: name 'nested_fit' is not defined"
# Get feature comparison
feature_comparison = nested_fit.get_feature_comparison()
print(feature_comparison)

#          feature  USA  Germany  Japan  UK
# 0         PC1     1       1      1     1
# 1         PC2     1       1      1     1
# 2         PC3     1       1      1     1
# 3         PC4     1       1      1     0
# 4         PC5     1       0      1     0

# 1 = feature used, 0 = feature not used
```

### Small Group Handling

Groups below `min_group_size` automatically use global recipe:

```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
nested_fit = wf.fit_nested(
    data,
    group_col='store_id',
    per_group_prep=True,
    min_group_size=50
)

# Group A (100 obs): Gets own recipe ✓
# Group B (75 obs): Gets own recipe ✓
# Group C (30 obs): Uses global recipe ⚠ (warning issued)
# Group D (500 obs): Gets own recipe ✓
```

**Warning Message:**
```
Warning: Group 'C' has only 30 observations (< 50 required).
Using global recipe for this group to prevent overfitting.
```

### Code References

- Per-group prep logic: `py_workflows/workflow.py:255-311`
- Outcome preservation: `py_workflows/workflow.py:121-179`
- Feature comparison: `py_workflows/workflow.py:1023-1113`
- Tests: `tests/test_workflows/test_per_group_prep.py` (5 tests, all passing)
- Documentation: `.claude_debugging/PER_GROUP_PREPROCESSING_IMPLEMENTATION.md`

---

## Common Recipe Patterns

### Pattern 1: Time Series Preprocessing

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Complete time series preprocessing
rec = (
    recipe()
    # Create lag features
    .step_lag(['value'], lags=[1, 2, 3, 7, 30])
    # Rolling statistics
    .step_rolling(['value'], window=7, stats=['mean', 'std'])
    # Date features
    .step_date('date', features=['month', 'day_of_week', 'quarter'])
    # Handle missing from lags
    .step_naomit()
    # Normalize
    .step_normalize()
)
```

### Pattern 2: High-Dimensional Data

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Progressive dimensionality reduction
rec = (
    recipe()
    # Normalize first
    .step_normalize()
    # Remove low-variance features
    .step_zv()
    .step_select_variance_threshold(threshold=0.01)
    # Remove correlated features
    .step_select_corr(method='multicollinearity', threshold=0.9, outcome='y')
    # PCA for remaining features
    .step_pca(num_comp=20)
)
```

### Pattern 3: Mixed Data Types

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Handle numeric and categorical
rec = (
    recipe()
    # Impute missing values
    .step_impute_median(all_numeric())
    .step_impute_mode(all_nominal())
    # Encode categorical
    .step_dummy(all_nominal())
    # Normalize numeric
    .step_normalize(all_numeric())
)
```

### Pattern 4: Feature Engineering for Trees

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Tree models don't need normalization
rec = (
    recipe()
    # Create polynomial features
    .step_poly(['x1', 'x2'], degree=2)
    # Create interactions
    .step_interact(['x1', 'x2'])
    # Create bins (trees can split on these)
    .step_discretize(['continuous_var'], num_breaks=5)
    # Impute missing (trees need this)
    .step_impute_median()
)
```

### Pattern 5: Feature Engineering for Linear Models

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Linear models benefit from normalization and regularization
rec = (
    recipe()
    # Normalize first (important for regularization)
    .step_normalize()
    # Create polynomial features
    .step_poly(['x1', 'x2'], degree=2)
    # Create interactions
    .step_interact(['x1', 'x2'])
    # Remove near-zero variance features
    .step_select_variance_threshold(threshold=0.01)
    # Remove highly correlated features
    .step_select_corr(method='multicollinearity', threshold=0.9, outcome='y')
)
```

### Pattern 6: Robust Preprocessing

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Handle outliers and missing data robustly
rec = (
    recipe()
    # Remove infinite values
    .step_naomit()  # Removes NaN and ±Inf
    # Robust imputation (median not affected by outliers)
    .step_impute_median()
    # Robust scaling (IQR-based)
    .step_range()  # Or step_robust() if available
    # Cap outliers (IQR fences)
    .step_outlier_trimmer(capping_method='iqr', fold=1.5)
)
```

### Pattern 7: Classification Preprocessing

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Preprocessing for classification models
rec = (
    recipe()
    # Class imbalance: the library has no resampling step (no SMOTE).
    # Rebalance the training frame outside the recipe before prep.
    # Normalize features
    .step_normalize()
    # Feature selection for classification
    .step_filter_roc_auc(outcome='class', top_p=0.5)
    # Encode outcome
    .step_dummy(all_nominal())
)
```

---

## Recipe Combination Generator

The `generate_recipe_combinations()` function creates all combinations of recipes from grouped step options, enabling systematic comparison of preprocessing strategies with WorkflowSet.

### Import

```python
from py_workflowsets import (
    generate_recipe_combinations,
    generate_recipe_grid,
    count_recipe_combinations,
)
```

### Basic Usage

```python title="Illustrative: NameError. NameError: name 'generate_recipe_combinations' is not defined"
from py_recipes.steps import StepNormalize, StepRange, StepVif, StepPCA

# Define step groups: each group is a preprocessing stage
step_groups = [
    [StepNormalize()],              # Stage 1: Always normalize
    [StepVif(), StepPCA(num_comp=3)],  # Stage 2: VIF OR PCA
]

# Generate all combinations (cross-product)
recipes = generate_recipe_combinations(
    formula="y ~ .",
    step_groups=step_groups
)
# Returns 2 recipes: normalize→vif, normalize→pca
```

### Step Group Syntax

| Syntax | Meaning | Example |
|--------|---------|---------|
| `[StepA()]` | Single required step | `[StepNormalize()]` |
| `[StepA(), StepB()]` | Two alternatives (A OR B) | `[StepVif(), StepPCA()]` |
| `[[StepA(), StepB()]]` | Combo: both A and B applied together | `[[StepCenter(), StepScale()]]` |
| `[StepA(), None]` | Optional step (A or skip) | `[StepPCA(), None]` |

### Step Combos (Multiple Steps Together)

Use nested lists to apply multiple steps together as one option:

```python title="Illustrative: NameError. NameError: name 'StepDummy' is not defined"
step_groups = [
    [StepDummy(columns=['category'])],
    [
        [StepCenter(), StepScale()],  # COMBO: Center then Scale
        StepNormalize(),               # OR: Just normalize
        StepRange()                    # OR: Just range scale
    ]
]

recipes = generate_recipe_combinations("y ~ .", step_groups)
# Returns 3 recipes with different scaling approaches
```

### Optional Steps with None

Include `None` to make a preprocessing stage optional:

```python title="Illustrative: NameError. NameError: name 'StepDummy' is not defined"
step_groups = [
    [StepDummy(columns=['category'])],
    [StepNormalize(), None],  # Normalize OR skip
    [StepPCA(num_comp=5), None]  # PCA OR skip
]

recipes = generate_recipe_combinations("y ~ .", step_groups)
# Returns 4 recipes (2 × 2 combinations)
```

### Named Groups for Readable Recipe Names

```python title="Illustrative: NameError. NameError: name 'generate_recipe_combinations' is not defined"
recipes = generate_recipe_combinations(
    formula="y ~ .",
    step_groups=[
        [StepNormalize()],
        [StepVif(), StepPCA()]
    ],
    group_names=["scale", "reduce"]  # Adds to recipe names
)
# Recipe names: recipe_scale_normalize_reduce_vif, recipe_scale_normalize_reduce_pca
```

### Dictionary Interface: generate_recipe_grid()

Alternative syntax using named dictionary:

```python title="Illustrative: NameError. NameError: name 'StepDummy' is not defined"
step_options = {
    "encoding": [StepDummy(columns=['cat'])],
    "scaling": [StepNormalize(), StepRange(), None],
    "reduction": [StepPCA(), StepVif(), None]
}

recipes = generate_recipe_grid("y ~ .", step_options)
# Returns 9 recipes (1 × 3 × 3)
```

### Count Combinations Before Generating

```python title="Illustrative: NameError. NameError: name 'StepA' is not defined"
step_groups = [
    [StepA(), StepB()],  # 2 options
    [StepC(), StepD(), StepE()],  # 3 options
    [StepF()]  # 1 option
]

count = count_recipe_combinations(step_groups)
# Returns 6 (2 × 3 × 1)
```

### Integration with WorkflowSet

```python title="Illustrative: NameError. NameError: name 'StepDummy' is not defined"
from py_workflowsets import generate_recipe_combinations, WorkflowSet
from py_rsample import vfold_cv
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest

# Generate recipes
step_groups = [
    [StepDummy(columns=['category'])],
    [StepNormalize(), StepRange()],
    [StepVif(), StepPCA(), None]
]

recipes = generate_recipe_combinations("y ~ .", step_groups)

# Create WorkflowSet for comprehensive comparison
wf_set = WorkflowSet.from_cross(
    recipes=recipes,
    models=[linear_reg(), rand_forest()]
)
# Creates 12 workflows (6 recipes × 2 models)

# Evaluate all workflows — first argument is a resamples object
# (use time_series_cv(data, date_column=...) for time series data)
folds = vfold_cv(data, v=5)
results = wf_set.fit_resamples(folds)

# rank_results requires a metric (no default)
ranked = results.rank_results(metric="rmse")
```

### Complete Example: Feature Selection Comparison

```python
import pandas as pd
import numpy as np
from py_workflowsets import generate_recipe_combinations, WorkflowSet
from py_recipes.steps import (
    StepDummy, StepNormalize, StepVif, StepPCA,
    StepNzv, StepSelectCorr
)
from py_parsnip.models.linear_reg import linear_reg

# Sample data
data = pd.DataFrame({
    'y': np.random.randn(200),
    'x1': np.random.randn(200),
    'x2': np.random.randn(200),
    'x3': np.random.randn(200),
    'category': np.random.choice(['A', 'B', 'C'], 200)
})

# Define preprocessing grid
step_groups = [
    # Stage 1: Encoding (required)
    [StepDummy(columns=['category'])],

    # Stage 2: Scaling (required)
    [StepNormalize()],

    # Stage 3: Feature selection (compare methods)
    [
        StepVif(),                    # Remove multicollinear
        StepPCA(num_comp=3),          # Dimensionality reduction
        StepNzv(),                    # Remove near-zero variance
        [StepNzv(), StepVif()],       # COMBO: NZV then VIF
        None                          # No selection (baseline)
    ]
]

# Generate and compare
recipes = generate_recipe_combinations(
    "y ~ .",
    step_groups,
    group_names=["encode", "scale", "select"]
)

wf_set = WorkflowSet.from_cross(recipes=recipes, models=[linear_reg()])
print(f"Comparing {len(wf_set.workflows)} preprocessing strategies")
```

### Function Signatures

```python title="Illustrative: NameError. NameError: name 'List' is not defined. Did you mean: 'list'?"
def generate_recipe_combinations(
    formula: str,
    step_groups: List[List[StepOption]],
    group_names: Optional[List[str]] = None,
    recipe_prefix: str = "recipe",
    include_none_options: bool = False,
    template_data: Optional[pd.DataFrame] = None,
    validate: bool = True,
) -> Dict[str, Recipe]:
    """
    Generate all recipe combinations from grouped step options.

    Args:
        formula: Recipe formula (e.g., "y ~ .")
        step_groups: List of step option groups
        group_names: Optional names for each group
        recipe_prefix: Prefix for recipe names (default: "recipe")
        include_none_options: Add None to all groups automatically
        template_data: Optional template DataFrame
        validate: Validate step_groups structure

    Returns:
        Dict mapping recipe names to Recipe objects
    """

def generate_recipe_grid(
    formula: str,
    step_options: Dict[str, List[StepOption]],
    recipe_prefix: str = "recipe",
) -> Dict[str, Recipe]:
    """Dictionary-based alternative to generate_recipe_combinations."""

def count_recipe_combinations(step_groups: List[List[Any]]) -> int:
    """Count combinations without generating recipes."""
```

### Best Practices

1. **Check grid size first**: Use `count_recipe_combinations()` before generating large grids
2. **Use group_names**: Makes recipe names more interpretable
3. **Include baseline**: Add `None` to feature selection groups for comparison
4. **Step combos for related operations**: Use `[[StepA(), StepB()]]` when steps should always go together
5. **Start small**: Begin with 2-3 options per group, expand after initial results

---

## Performance Optimization

### Tip 1: Use Selectors Over Explicit Lists

**Slower:**
```python title="Illustrative: syntax. invalid syntax"
# Hard-coded column lists
.step_normalize(['x1', 'x2', 'x3', 'x4', 'x5'])
```

**Faster:**
```python title="Illustrative: syntax. invalid syntax"
# Automatic column selection
.step_normalize(all_numeric_predictors())
```

**Why:** Selectors are evaluated once at prep time, not repeatedly.

### Tip 2: Filter Early in Pipeline

**Slower:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Filter after expensive operations
rec = (
    recipe()
    .step_normalize()
    .step_pca(num_comp=20)
    .step_select_variance_threshold(threshold=0.01)  # Too late
)
```

**Faster:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Filter before expensive operations
rec = (
    recipe()
    .step_select_variance_threshold(threshold=0.01)  # Early filtering
    .step_normalize()
    .step_pca(num_comp=20)  # Fewer columns
)
```

**Why:** Fewer columns = faster PCA and normalization.

### Tip 3: Avoid Redundant Steps

**Slower:**
```python title="Illustrative: syntax. invalid syntax"
# Normalize twice
.step_normalize(all_numeric())
.step_pca(num_comp=5)
.step_normalize()  # Redundant! PCA output already centered
```

**Faster:**
```python title="Illustrative: syntax. invalid syntax"
# Normalize once
.step_normalize(all_numeric())
.step_pca(num_comp=5)
```

### Tip 4: Use Efficient Imputation

**Slower:**
```python title="Illustrative: syntax. invalid syntax"
# KNN imputation (expensive)
.step_impute_knn(neighbors=5)
```

**Faster:**
```python title="Illustrative: syntax. invalid syntax"
# Median imputation (fast)
.step_impute_median()
```

**When to use expensive imputation:**
- Small datasets (< 10,000 rows)
- Few missing values (< 5%)
- High accuracy requirements

### Tip 5: Limit PCA Components

**Slower:**
```python title="Illustrative: syntax. invalid syntax"
# Too many components
.step_pca(num_comp=50)  # On 100-feature dataset
```

**Faster:**
```python title="Illustrative: syntax. invalid syntax"
# Reasonable number of components
.step_pca(num_comp=10)  # Usually sufficient
```

**Rule of thumb:** Start with `num_comp=min(10, n_features // 10)`.

### Tip 6: Profile Your Recipe

```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
import time

# Time recipe preparation
start = time.time()
prepped = rec.prep(train_data)
prep_time = time.time() - start
print(f"prep() took: {prep_time:.2f} seconds")

# Time recipe application
start = time.time()
result = prepped.bake(test_data)
bake_time = time.time() - start
print(f"bake() took: {bake_time:.2f} seconds")

# Identify bottlenecks
# If prep_time is high: Simplify expensive steps (KNN, PCA with many components)
# If bake_time is high: Reduce number of steps
```

### Tip 7: Cache Prepared Recipes

```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
import pickle

# Prepare once
prepped = rec.prep(train_data)

# Save to disk
with open('prepped_recipe.pkl', 'wb') as f:
    pickle.dump(prepped, f)

# Load and reuse
with open('prepped_recipe.pkl', 'rb') as f:
    prepped = pickle.load(f)

# Apply to new data (no re-preparation needed)
result = prepped.bake(new_data)
```

---

## Related Guides

**Core References:**
- [COMPLETE_MODEL_REFERENCE.md](./COMPLETE_MODEL_REFERENCE.md) - 78 model spec files with 99 engines
- [COMPLETE_WORKFLOW_REFERENCE.md](./COMPLETE_WORKFLOW_REFERENCE.md) - Workflow composition with recipes
- [COMPLETE_PANEL_GROUPED_GUIDE.md](./COMPLETE_PANEL_GROUPED_GUIDE.md) - Per-group preprocessing

**Getting Started:**
- [REFERENCE_DOCUMENTATION_SUMMARY.md](./REFERENCE_DOCUMENTATION_SUMMARY.md) - Documentation index

**Example Notebooks:**
- `examples/05_recipes_comprehensive_demo.ipynb` - All 184 recipe step methods demonstration
- `examples/08_workflows_demo.ipynb` - Recipe integration with workflows

---

## Summary Statistics

**Library Coverage:**
- ✅ 1028 test files under `tests/` (203 of them under `tests/test_recipes/`)
- ✅ 184 recipe step methods
- ✅ 8 selector functions for flexible column selection
- ✅ Per-group recipe preparation support
- ✅ Integration with workflows and panel modeling

**Recent Enhancements (2026-05-14):**
- `step_pvalue`: `fdr_method='by'` (Benjamini-Yekutieli) is now the default; `fdr_method=None` disables FDR; `'bh'` deprecated
- `step_select_lofo`: new `embargo` (fold-boundary gap rows) and `feature_groups` (joint cluster LOFO) parameters
- `step_select_block_permutation`: new `fdr_method`/`alpha` (BY-FDR on permutation p-values), `feature_groups='auto'` (Spearman auto-clustering), `cv_splitter` (stability index); `outcome` is now a required explicit parameter; `prep()` follows standard `(data, training=True)` convention
- `step_select_purged_background_shap`: new `use_partition_explainer` flag for Owen values via `shap.PartitionExplainer`; `feature_perturbation='auto'` is now explicitly forbidden
- **New step**: `step_select_sage` — SAGE (Shapley Additive Global importancE) selection via marginal imputer; handles correlated features correctly. Requires `pip install sage-importance`.

**Recent Enhancements (v0.9.3, 2026-03-09):**
- 12 new step files: step_sir, step_scaled_pca, step_fpca, step_quantile_encode, step_optimal_bin, step_mrmr, step_vmd, step_best_normalize, step_breakpoint_dummies, step_math_features, step_relative_features, step_dt_pred_features

**Previous Enhancements (2025-11-09 to 2025-11-15):**
- Datetime exclusion in step_dummy(), step_discretize(), step_cut()
- Infinity handling in step_naomit() (NaN and ±Inf)
- Selector support in step_ica(), step_kpca(), step_pls()
- step_poly() column name fix (^2 → _pow_2)
- `step_corr()` is the unsupervised filter; `step_select_corr()` is the supervised filter
- Per-group recipe preparation (2025-11-10)

**Code References:**
- Recipe class: `py_recipes/recipe.py`
- All 184 step methods: `py_recipes/steps/` directory
- Selectors: `py_recipes/selectors.py`
- Per-group prep: `py_workflows/workflow.py:255-311`
- Tests: `tests/test_recipes/` (203 test files)

---

**End of Guide** | *Complete Recipe Steps Reference* | py-tidymodels v2025.11

**Teaching walkthroughs:** textbook Chapter 31 + `_md/46-panel-guards-and-interval-metrics.ipynb` cover `step_hampel`, `step_cumcount_sign`, and `step_impute_locf`. Chapter 181 is the in-depth catalog.
