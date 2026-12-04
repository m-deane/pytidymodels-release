# Appendix: Debugging py-tidymodels

This appendix covers the 14 most common errors you will encounter when working with py-tidymodels. For each, we show the error message, explain the cause, and provide the fix with working code. Keep this as a reference --- most debugging sessions end at one of these entries.

## 1. Recipe Bake Failures: Step Operates on a Removed Column

![Recipe step ordering: feature creation steps run first, then transformations, then filtering/selection steps last to avoid referencing removed columns](../assets/images/concepts/appendix-recipe-step-ordering.png)

**Error message:**

```
KeyError: "['temperature'] not found in axis"
```

or

```
ValueError: Column 'temperature' not found in DataFrame during bake()
```

**Cause:** A recipe step references a column that was removed or renamed by an earlier step. This happens most often when a filtering step like `step_select_corr()` or `step_nzv()` removes a column that a later step explicitly names.

**Fix:** Reorder your steps so that column-creating steps run before column-consuming steps, and filtering steps run last. Alternatively, use selectors instead of explicit column names so that the step operates on whatever columns remain.

```python
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

# WRONG: step_select_corr might remove 'temperature', then step_normalize fails
rec_bad = (
    recipe(train, "sales ~ temperature + humidity + wind_speed")
    .step_select_corr("sales", threshold=0.9)
    .step_normalize(["temperature"])  # May not exist after step_select_corr
)

# CORRECT: use selectors so step_normalize operates on surviving columns
rec_good = (
    recipe(train, "sales ~ temperature + humidity + wind_speed")
    .step_select_corr("sales", threshold=0.9)
    .step_normalize(all_numeric_predictors())  # Adapts to remaining columns
)
```

**Rule of thumb:** Place feature creation steps first, then transformations, then filtering/selection steps last.

## 2. NaN Predictions from Missing step_naomit()

![NaN handling flow: lag and rolling steps introduce NaN rows, step_naomit removes them, and NaN-aware splitting handles missing target values](../assets/images/concepts/appendix-nan-handling-flow.png)

**Error message:**

No explicit error --- instead, your predictions DataFrame contains `NaN` values, or your metrics return `NaN`.

**Cause:** Lag and rolling window steps create `NaN` values in the first rows of the dataset (because there is no data before the series starts). If you do not remove these rows before fitting, the model trains on `NaN` features and either produces `NaN` predictions or fits a degraded model.

**Fix:** Add `step_naomit()` after any step that introduces `NaN` values.

```python
from py_recipes.recipe import recipe
from py_recipes.selectors import all_predictors

# WRONG: lag creates NaN in first 14 rows; model trains on NaN features
rec_bad = (
    recipe(train, "sales ~ .")
    .step_lag(["sales"], lags=[1, 7, 14])
    .step_rolling(["sales"], window=7, stats=["mean"])
)

# CORRECT: step_naomit removes rows where any predictor is NaN
rec_good = (
    recipe(train, "sales ~ .")
    .step_lag(["sales"], lags=[1, 7, 14])
    .step_rolling(["sales"], window=7, stats=["mean"])
    .step_naomit(all_predictors())
)
```

**Diagnostic check:** After baking, inspect the first few rows:

```python
prepped = rec_good.prep(train)
baked = prepped.bake(train)
print(baked.head(20))       # Verify no NaN values remain
print(baked.isna().sum())   # Should be 0 for all columns
```

## 3. KeyError in extract_outputs(): Column Name Mismatch

**Error message:**

```
KeyError: 'prediction'
```

or

```
KeyError: '.estimate'
```

**Cause:** You are using the wrong column name to access predictions or metrics. py-tidymodels uses specific column naming conventions that differ from scikit-learn and R's tidymodels.

**Fix:** Use the correct py-tidymodels column names:

| What you want | Correct column name | Common mistakes |
|--------------|-------------------|----------------|
| Predictions | `.pred` | `prediction`, `predicted`, `y_pred` |
| Metric name | `metric` | `.metric`, `name` |
| Metric value | `value` | `.estimate`, `estimate`, `score` |
| Predicted class | `.pred_class` | `prediction`, `class` |
| Predicted probability | `.pred_<classname>` | `probability`, `prob` |

```python
# WRONG
predictions = fit.predict(test)
rmse_val = rmse(test["sale_price"], predictions["prediction"])

# CORRECT
predictions = fit.predict(test)
rmse_val = rmse(test["sale_price"], predictions[".pred"])

# Metric results use "metric" and "value" columns
results = metrics(test["sale_price"], predictions[".pred"])
print(results["metric"])  # Not ".metric"
print(results["value"])   # Not ".estimate"
```

## 4. Infinitely Wide Conformal Prediction Intervals

**Error message:**

No error --- but `.pred_lower` is extremely negative and `.pred_upper` is extremely positive, making the intervals useless.

**Cause:** This typically happens for one of three reasons:

1. **Insufficient calibration data:** The conformal method needs enough residuals to compute quantiles. With fewer than 20-30 calibration points, the intervals become unreliable.
2. **Extreme outliers in calibration residuals:** A few very large residuals inflate the conformity scores.
3. **Model severely underfits:** If residuals are huge, the intervals will be wide.

**Fix:**

```python
# Check 1: Ensure enough calibration data
print(f"Test set size: {len(test)}")  # Should be at least 30

# Check 2: Inspect residuals for outliers
outputs, _, _ = fit.extract_outputs()
residuals = outputs["residuals"].dropna()
print(f"Residual std: {residuals.std():.2f}")
print(f"Residual max: {residuals.abs().max():.2f}")

# Check 3: Use the split method (fastest, least data-hungry)
preds = fit.conformal_predict(test, alpha=0.05, method="split")

# If intervals are still wide, try cv+ for better data efficiency
preds = fit.conformal_predict(test, alpha=0.05, method="cv+")

# Consider whether alpha=0.05 (95% CI) is too ambitious;
# try alpha=0.10 (90% CI) for tighter intervals
preds = fit.conformal_predict(test, alpha=0.10, method="auto")
```

## 5. MappingProxyType isinstance Failures

**Error message:**

```
TypeError: isinstance() arg 2 must be a type or tuple of types
```

or unexpected behavior where `isinstance(spec.some_dict, dict)` returns `False`.

**Cause:** py-tidymodels enforces immutability by wrapping dictionaries in `MappingProxyType`. After freezing, `isinstance(x, dict)` returns `False` because `MappingProxyType` is not a subclass of `dict`.

**Fix:** Use `collections.abc.Mapping` instead of `dict` for type checks:

```python
from collections.abc import Mapping

spec = linear_reg()

# WRONG: MappingProxyType is not a dict subclass
if isinstance(spec.some_attribute, dict):
    print("It's a dict")  # Never prints

# CORRECT: MappingProxyType IS a Mapping
if isinstance(spec.some_attribute, Mapping):
    print("It's a mapping")  # Works correctly

# If you need a real dict (e.g., for JSON serialization), convert explicitly
real_dict = dict(spec.some_attribute)
```

This issue also arises when pickling or serializing model specifications. The `__getstate__` and `__setstate__` methods handle conversion automatically during serialization, but if you are doing manual introspection, always use `Mapping`.

## 6. Tuple Column Indexing in pandas

**Error message:**

```
KeyError: ('col1', 'col2', 'col3')
```

**Cause:** When you select columns from a DataFrame using a tuple, pandas interprets it as a multi-level index key rather than a list of column names. This commonly occurs when iterating over recipe step configurations that return tuples of column names.

**Fix:** Convert tuples to lists before using them as DataFrame column selectors:

```python
import pandas as pd

columns = ("temperature", "humidity", "wind_speed")  # A tuple

# WRONG: pandas treats the tuple as a multi-level index key
# df[columns]  # Raises KeyError

# CORRECT: convert to list
df[list(columns)]

# Or use explicit list syntax from the start
columns = ["temperature", "humidity", "wind_speed"]
df[columns]
```

## 7. Formula I() Edge Cases

**Error message:**

```
FormulaError: unexpected token '*'
```

or incorrect model matrix columns.

**Cause:** Python's arithmetic operators (`*`, `**`, `+`) have special meaning in formulas. Without `I()`, they are interpreted as formula operators (interaction, nesting, term addition) rather than arithmetic.

**Fix:** Wrap all arithmetic operations in `I()`:

```python
# WRONG: * means interaction in formula syntax, not multiplication
"price ~ area * bedrooms"
# This creates: area + bedrooms + area:bedrooms (interaction)

# CORRECT: I() forces arithmetic interpretation
"price ~ I(area * bedrooms)"
# This creates one column: area multiplied by bedrooms

# Polynomial terms
"price ~ area + I(area**2)"                  # Quadratic
"price ~ area + I(area**2) + I(area**3)"     # Cubic

# Sum of columns
"price ~ I(basement_sf + ground_sf)"         # Total square footage

# Combining with regular terms
"price ~ bedrooms + I(area * bedrooms) + I(area**2)"
```

The `I()` wrapper tells the formula parser to evaluate the expression as Python code and use the result as a single predictor column.

## 8. show_best() Returning the Worst Results

**Error message:**

No error --- but the top results from `show_best()` have the highest RMSE (worst) instead of the lowest (best).

**Cause:** `show_best()` and `select_best()` default to `maximize=True`, which is correct for metrics like R-squared and accuracy (where higher is better). For error metrics like RMSE, MAE, and MAPE, higher is worse.

**Fix:** Always pass `maximize=False` for error metrics:

```python
from py_tune.tune import fit_resamples
from py_yardstick.metrics import rmse, mae, r_squared, metric_set

results = fit_resamples(wf, resamples=folds, metrics=metric_set(rmse, mae, r_squared))

# WRONG: returns configurations with HIGHEST RMSE
results.show_best("rmse")

# CORRECT: returns configurations with LOWEST RMSE
results.show_best("rmse", maximize=False)
results.select_best("rmse", maximize=False)

# For R-squared, maximize=True IS correct (higher is better)
results.show_best("r_squared", maximize=True)  # or just results.show_best("r_squared")

# Quick reference:
# maximize=False: rmse, mae, mape, smape, mase, rse (lower is better)
# maximize=True:  r_squared, r2_trad, adj_r2, mda, accuracy, f_meas, roc_auc (higher is better)
```

## 9. Supervised Recipe Steps Failing

**Error message:**

```
ValueError: Not enough samples for feature selection. Need at least 10, got 5.
```

or

```
RuntimeError: Boruta requires at least 2*n_features samples for reliable selection
```

**Cause:** Supervised feature selection steps like `step_boruta()`, `step_rfe()`, and `step_vip()` fit an internal model during `prep()`. If the training data (or a CV fold) is too small relative to the number of features, these internal models cannot fit reliably.

**Fix:** Ensure sufficient training data, reduce the number of features entering the selection step, or adjust step parameters for smaller datasets:

```python
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

# WRONG: Boruta with default settings may fail on small datasets
rec_bad = (
    recipe(small_train, "y ~ .")
    .step_boruta(all_numeric_predictors())
)

# CORRECT: Reduce internal model complexity for small data
rec_good = (
    recipe(small_train, "y ~ .")
    .step_boruta(
        all_numeric_predictors(),
        n_estimators=10,       # Fewer trees in the internal random forest
        max_iter=50,           # Fewer Boruta iterations
    )
)

# Alternative: use simpler selection methods for small data
rec_simple = (
    recipe(small_train, "y ~ .")
    .step_select_corr("y", threshold=0.9)  # No internal model needed
    .step_nzv(all_numeric_predictors())                  # No internal model needed
)
```

**General guidelines:**

- Supervised selection steps need at least 30-50 rows of training data
- In cross-validation, each fold's training set must be large enough
- For very small datasets, prefer unsupervised filtering (`step_select_corr`, `step_nzv`) over supervised selection
- Use short names: `step_vif`, `step_boruta`, `step_rfe`, `step_pvalue`, `step_vip` (not `step_select_vif`, etc.)

## 10. Datetime Auto-Exclusion Surprises

**Error message:**

No error --- but datetime features you expected in the model are missing, or performance is worse than expected because temporal information was dropped.

**Cause:** When you use dot notation in a formula (`"y ~ ."`), datetime columns are automatically excluded from the model matrix. This prevents the formula parser from attempting to encode a datetime as a numeric or categorical variable (which would fail or produce meaningless results). However, it also means temporal information is silently dropped if you do not explicitly extract it.

**Fix:** Use recipe steps to extract features from datetime columns before the model sees the data:

```python
from py_recipes.recipe import recipe

# WRONG: "y ~ ." silently excludes the 'date' column
# The model gets no temporal information
wf = workflow().add_formula("sales ~ .").add_model(linear_reg())

# CORRECT: extract temporal features with recipe steps
rec = (
    recipe(train, "sales ~ .")
    .step_date(["date"])                         # Extracts month, day_of_week, etc.
    .step_fourier(["date"], period=365.25, K=3)  # Sine/cosine seasonality
    .step_holiday(["date"])                       # Holiday indicators
)

wf = workflow().add_recipe(rec).add_model(linear_reg())
```

**Why this design?** Raw datetime values cannot be used directly as model features. Encoding `2024-03-15` as the number 1710460800 (Unix timestamp) would give the model a single, extremely large number that dwarfs other features and captures no seasonal structure. The auto-exclusion forces you to deliberately choose which temporal features to extract --- month, day of week, Fourier components, holidays --- rather than accidentally including a useless raw timestamp.

If you are using a time series model like `arima_reg()` or `prophet_reg()`, the raw path handles datetime columns internally, so auto-exclusion does not apply. The datetime column is passed directly to the engine, which uses it for temporal indexing.

## 11. Time Series CV Splits Have Zero Rows

**Error message:**

```
ValueError: Training set has 0 rows after splitting
```

or cross-validation produces no usable folds.

**Cause:** The `time_series_cv()` parameters request more data than exists. For example, requesting `initial="2 years"` of training data when the dataset only spans 18 months, or requesting `assess="6 months"` when there is not enough data after the training window.

**Fix:** Ensure the `initial` + `assess` + `skip` parameters fit within the date range of your data. Inspect the resulting folds before fitting:

```python
from py_rsample.time_series_cv import time_series_cv

cv = time_series_cv(
    data,
    date_column="date",
    initial="1 year",     # Reduce if data is short
    assess="3 months",
    skip="1 month",
)

# Inspect fold sizes before fitting
for i, (train_idx, test_idx) in enumerate(cv.splits):
    print(f"Fold {i+1}: train={len(train_idx)}, test={len(test_idx)}")
```

## 12. Exponential Smoothing with `trend="none"`

`exp_smoothing(trend="none")` is valid. The string `"none"` (any case) is stored as Python `None` before it reaches statsmodels. `"additive"` and `"multiplicative"` are unchanged.

```python
from py_parsnip.models.exp_smoothing import exp_smoothing

spec = exp_smoothing(trend="none", season="none")
assert spec.args["trend"] is None

# Mixed: additive trend, no seasonality
spec = exp_smoothing(trend="additive", season="none", seasonal_period=12)
```

## 13. Forecast Produces Wrong Number of Steps

**Error message:**

No explicit error, but `forecast()` returns fewer rows than expected, or the dates do not match the expected frequency.

**Cause:** The `forecast()` method infers the date frequency from the training data. If the training data has irregular spacing (e.g., missing days, business-day-only data), the inferred frequency may not match your expectation. Additionally, for models with exogenous regressors, the `new_data` must have exactly `horizon` rows of future predictor values.

**Fix:** Verify the inferred frequency and provide explicit future data when needed:

```python
# Check the inferred frequency
import pandas as pd

dates = pd.to_datetime(train["date"])
inferred_freq = pd.infer_freq(dates)
print(f"Inferred frequency: {inferred_freq}")  # e.g., 'MS' (month start), 'D' (daily)

# For models with exogenous regressors, provide future predictor values
future_data = pd.DataFrame({
    "date": pd.date_range(start=train["date"].max(), periods=12, freq="MS")[1:],
    "temperature": [predicted_temps],  # Must match horizon length
})
fcast = fit.forecast(horizon=12, new_data=future_data)
```

## 14. ImportError: Optional Dependency Not Installed

**Error message:**

```
ImportError: No module named 'econml'
```

**Cause:** Some py-tidymodels features require optional packages that are not installed by default. Common optional dependencies include:

| Package | Required For | Chapter |
|---------|-------------|---------|
| `econml` | `causal_forest()` | Ch 26 |
| `pymc`, `arviz` | Bayesian modeling | Ch 22 |
| `shap` | `explain()` in py_interpret | Ch 18 |
| `mlflow` | Experiment tracking | Ch 29 |
| `ruptures` | `step_detect_regime()` | Ch 31 |
| `statsforecast` | `tbats_reg`, `theta_reg`, `croston_reg` | Ch 21 |

**Fix:**

```python
# Install the missing package
pip install econml  # or pymc arviz shap mlflow ruptures statsforecast
```

After installing, restart your Python session or Jupyter kernel for the import to take effect.

**Diagnostic check:**

```python
# Test which optional dependencies are available
for pkg in ["econml", "pymc", "arviz", "shap", "mlflow", "ruptures", "statsforecast"]:
    try:
        __import__(pkg)
        print(f"  {pkg} installed")
    except ImportError:
        print(f"  {pkg} not installed")
```

## Quick Reference: Common Column Names

![Column name reference: predictions use .pred, metrics use metric/value, outputs use actuals/fitted/forecast/residuals/split](../assets/images/concepts/appendix-column-name-reference.png)

| Context | Column | Type |
|---------|--------|------|
| Predictions | `.pred` | Numeric regression predictions |
| Predictions | `.pred_class` | Classification class labels |
| Predictions | `.pred_<classname>` | Classification probabilities per class |
| Conformal | `.pred_lower`, `.pred_upper` | Prediction interval bounds |
| Outputs | `actuals`, `fitted`, `forecast`, `residuals`, `split` | extract_outputs() first DataFrame |
| Coefficients | `variable`, `coefficient`, `std_error`, `p_value` | extract_outputs() second DataFrame |
| Stats | `metric`, `value` | extract_outputs() third DataFrame |
| CV results | `.config`, `fold`, `metric`, `value` | collect_metrics() DataFrame |

## Quick Reference: Parameter Conventions

| What you write | Not this | Notes |
|---------------|---------|-------|
| `trees=500` | `n_estimators=500` | py-tidymodels uses its own parameter names |
| `tree_depth=6` | `max_depth=6` | Translated to engine-native names automatically |
| `learn_rate=0.1` | `learning_rate=0.1` | |
| `lags=[1, 7, 14]` | `lag=1` | step_lag takes a list, not a single int |
| `stats=["mean", "std"]` | `statistic="mean"` | step_rolling uses `stats`; step_ewm/step_expanding use `statistics` |
| `trend=None` | `trend="none"` | both are accepted; `"none"` is stored as `None` |
| `step_vif()` | `step_select_vif()` | Feature selection steps use short names |
