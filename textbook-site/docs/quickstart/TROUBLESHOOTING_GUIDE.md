# Troubleshooting Guide: Common Issues and Solutions

**Last Updated:** 2026-09-16
**Version:** py-tidymodels v1.1.0
**Status:** Production Ready (1028 test files under `tests/`, 78 model specs, 99 engines)
**Audience:** All users debugging issues
**Estimated Reading Time:** 40 minutes

---

## Table of Contents

1. [Quick Diagnostics](#quick-diagnostics)
2. [Installation and Setup Issues](#installation-and-setup-issues)
3. [Model Fitting Errors](#model-fitting-errors)
4. [Prediction Errors](#prediction-errors)
5. [Recipe and Preprocessing Issues](#recipe-and-preprocessing-issues)
6. [Formula Parsing Errors](#formula-parsing-errors)
7. [Time Series Specific Issues](#time-series-specific-issues)
8. [Cross-Validation Errors](#cross-validation-errors)
9. [Workflow Errors](#workflow-errors)
10. [WorkflowSet Issues](#workflowset-issues)
11. [Grouped Modeling Issues](#grouped-modeling-issues)
12. [Performance and Memory Issues](#performance-and-memory-issues)
13. [Common Error Messages](#common-error-messages)
14. [Getting More Help](#getting-more-help)
15. [Formulaic Migration Issues (v0.7.0+)](#formulaic-migration-issues-v070)

---

## Quick Diagnostics

![Four smoke checks first: Python 3.9+, imports, a three-row linear_reg fit, then dtypes / missingness. If the smoke fit works, look at formula, recipe leakage, or date columns next.](../images/quickstart/qs_diag_flow.png)

### First Steps When Something Goes Wrong

**1. Check Python and package versions:**
```bash title="Check Python 3.9+ and core pins"
python --version  # Should be 3.9+
pip list | grep -E "(pandas|numpy|sklearn|statsmodels|prophet)"
```

**2. Verify installation:**
```python title="Smoke-import the three packages you need first"
from py_parsnip import linear_reg
from py_workflows import workflow
from py_recipes import recipe

print("✓ py-tidymodels imports successfully")
```

**3. Run a simple test:**
```python title="Three-row linear_reg smoke fit"
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({'x': [1, 2, 3], 'y': [2, 4, 6]})
spec = linear_reg()
fit = spec.fit(data, 'y ~ x')
print("✓ Basic model fitting works")
```

**4. Check data types:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
print(data.dtypes)
print(data.head())
print(f"Shape: {data.shape}")
print(f"Missing: {data.isna().sum()}")
```

**5. Enable detailed error messages:**
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

---

## Installation and Setup Issues

### Issue 1: "ModuleNotFoundError: No module named 'py_parsnip'"

**Symptom:**
```python
from py_parsnip import linear_reg
# ModuleNotFoundError: No module named 'py_parsnip'
```

**Cause:** Package not installed or wrong Python environment.

**Solution:**
```bash title="Editable install after activating the venv"
# Activate virtual environment
source py-tidymodels-env/bin/activate  # Linux/Mac
# OR
py-tidymodels-env\Scripts\activate  # Windows

# Install package
pip install -e .

# Verify
python -c "from py_parsnip import linear_reg; print('✓ Installed')"
```

### Issue 2: "ImportError: cannot import name 'X' from 'py_parsnip'"

**Symptom:**
```python title="Illustrative: ImportError. ImportError: cannot import name 'new_model' from 'py_parsnip' (/agent/repos/py-tidymodels2/py_parsnip/__ini..."
from py_parsnip import new_model
# ImportError: cannot import name 'new_model'
```

**Cause:** Feature not available or wrong version.

**Solution:**
```python
# Check available models
from py_parsnip import *
import py_parsnip
print(dir(py_parsnip))

# Verify model exists
from py_parsnip import linear_reg  # This works
```

### Issue 3: "numpy.dtype size changed, may indicate binary incompatibility"

**Symptom:**
```python
from pmdarima import auto_arima
# ValueError: numpy.dtype size changed
```

**Cause:** pmdarima compiled against numpy 1.x, but numpy 2.x installed.

**Solution:**
```bash
# Option 1: Use statsmodels ARIMA instead
# (in Python)
spec = arima_reg().set_engine('statsmodels')

# Option 2: Downgrade numpy (if auto_arima essential)
pip install 'numpy<2.0'
```

### Issue 4: Jupyter Not Finding Package After Install

**Symptom:**
```python
# Installed package but Jupyter still can't find it
```

**Cause:** Jupyter using wrong kernel.

**Solution:**
```bash
# Install kernel for virtual environment
python -m ipykernel install --user --name=py-tidymodels-env

# In Jupyter: Kernel → Change Kernel → py-tidymodels-env
```

### Issue 5: Changes to Source Code Not Reflected

**Symptom:**
```python
# Edited source code but notebook still uses old version
```

**Cause:** Jupyter caches imported modules.

**Solution:**
```python
# In Jupyter: Kernel → Restart Kernel
# Then re-run all cells from beginning
```

### Issue 5b: "ImportError: cannot import name 'MapieRegressor'" (mapie 1.2 API change)

**Symptom:**
```python title="Illustrative: ImportError. ImportError: cannot import name 'MapieRegressor' from 'mapie.regression' (/tmp/qs-venv/lib/python3.12/site-..."
from mapie.regression import MapieRegressor
# ImportError: cannot import name 'MapieRegressor'
```

**Cause:** mapie updated to 1.2 which replaced `MapieRegressor` with specialized classes.

**Solution:**
```python title="mapie 1.2 class names"
# Old (mapie < 1.2):
from mapie.regression import MapieRegressor

# New (mapie >= 1.2):
from mapie.regression import SplitConformalRegressor      # for split method
from mapie.regression import CrossConformalRegressor      # for cv+ / jackknife+
from mapie.time_series import TimeSeriesRegressor         # for enbpi (time series)
```

**Note:** py-tidymodels conformal prediction internals have been updated for mapie 1.2. If you use conformal prediction via `conformal_predict()` or `extract_outputs(conformal_alpha=...)`, ensure you have `mapie>=1.2` installed.

---

## Model Fitting Errors

### Issue 6: "TypeError: decision_tree() got an unexpected keyword argument 'mode'"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'decision_tree' is not defined"
spec = decision_tree(mode='regression')
# TypeError
```

**Cause:** the constructors take no `mode` argument (`decision_tree().mode` is already `'regression'`, checked in this session); set it with `.set_mode()`.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'decision_tree' is not defined"
# Wrong
spec = decision_tree(mode='regression')

# Correct
spec = decision_tree().set_mode('regression')
```

**Affected models:** decision_tree, nearest_neighbor, svm_rbf, svm_linear, mlp

### Issue 7: "ValueError: mode='unknown' not compatible"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'rand_forest' is not defined"
spec = rand_forest()
fit = spec.fit(data, 'y ~ x')
# ValueError: mode='unknown' not compatible
```

**Cause:** Model mode not set.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'rand_forest' is not defined"
spec = rand_forest().set_mode('regression')
# rand_forest(mode='regression') raises TypeError: the constructor takes no mode argument
```

### Issue 8: "FormulaError: model is missing required formula"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(data, 'y')
# FormulaError: model is missing required formula
```

**Cause:** Missing tilde (~) in formula.

**Note:** As of v0.7.0, py-tidymodels uses `formulaic` instead of `patsy` for formula parsing. Error messages may refer to either library depending on version.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# Wrong
fit = spec.fit(data, 'y')

# Correct
fit = spec.fit(data, 'y ~ x1 + x2')
# OR
fit = spec.fit(data, 'y ~ .')  # All predictors
```

### Issue 9: "KeyError: 'column_name'"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(data, 'sales ~ price')
# KeyError: 'price'
```

**Cause:** Column doesn't exist in data.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check column names
print(data.columns.tolist())

# Fix typo or use correct name
fit = spec.fit(data, 'sales ~ Price')  # Case-sensitive!
```

### Issue 10: "ValueError: outcome variable has zero variance"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
data = pd.DataFrame({'x': [1, 2, 3], 'y': [5, 5, 5]})  # All y=5
fit = spec.fit(data, 'y ~ x')
# ValueError: outcome variable has zero variance
```

**Cause:** Outcome variable is constant.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check outcome
print(data['y'].nunique())  # Should be > 1

# Fix data or use different outcome
data['y'] = [5, 6, 7]  # Add variance
```

### Issue 11: "LinAlgError: Singular matrix"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
spec = linear_reg()
fit = spec.fit(data, 'y ~ x1 + x2')
# LinAlgError: Singular matrix
```

**Cause:** Perfect multicollinearity (duplicate columns or linear combinations).

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check for duplicates
print(data[['x1', 'x2']].corr())

# Option 1: Remove duplicate columns
data = data.drop('x2', axis=1)

# Option 2: Use regularization
from py_parsnip import linear_reg
spec = linear_reg(penalty=0.01, mixture=1.0)  # Lasso
```

### Issue 12: "ValueError: requires at least 2 outcome variables"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'varmax_reg' is not defined"
spec = varmax_reg()
fit = spec.fit(data, 'y ~ date')
# ValueError: VARMAX requires at least 2 outcome variables
```

**Cause:** VARMAX needs multiple outcomes.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# Use multivariate formula
fit = spec.fit(data, 'y1 + y2 ~ date')

# Or use ARIMA for single outcome
from py_parsnip import arima_reg
spec = arima_reg()
fit = spec.fit(data, 'y ~ date')
```

### Issue 12b: "DeprecationWarning: sarimax_reg is deprecated"

**Symptom:**
```python
from py_parsnip import sarimax_reg
# FutureWarning: sarimax_reg() is deprecated ... Use arima_reg() instead
```

**Cause:** `sarimax_reg` was deprecated in v0.8.0 in favor of `arima_reg` with seasonal parameters.

**Solution:**
```python
# Old:
from py_parsnip import sarimax_reg
model = sarimax_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                    seasonal_ar=1, seasonal_differences=1, seasonal_ma=1, seasonal_period=12)

# New:
from py_parsnip import arima_reg
model = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                  seasonal_ar=1, seasonal_differences=1, seasonal_ma=1, seasonal_period=12)
```

---

### Issue 12c: "ImportError: pygam is required for lm_gam / gen_additive_mod / gam_boost"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import lm_gam
spec = lm_gam()
fit = spec.fit(data, 'y ~ x1 + x2')
# ImportError: pygam is required for lm_gam. Install with: pip install pygam
```

Also occurs with `gen_additive_mod` and `gam_boost`.

**Cause:** The `hybrid_lm_gam`, `pygam`, and `gam_boost` engines depend on the `pygam` library, which is an optional dependency not installed by default.

**Solution:**
```bash
pip install pygam
```

**Verification:**
```python title="Illustrative: ModuleNotFoundError. ModuleNotFoundError: No module named 'pygam'"
import pygam
print(pygam.__version__)  # Should print version number

from py_parsnip import lm_gam
spec = lm_gam(n_splines=10)
```

**Note:** `pygam` is also required for `gen_additive_mod` (GAM model) and `gam_boost` (GAM + XGBoost hybrid).

---

### Issue 12d: "TypeError: rule_fit raises error on tree_generator parameter"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'rule_fit' is not defined"
from sklearn.ensemble import GradientBoostingRegressor
spec = rule_fit(tree_generator=GradientBoostingRegressor())
# TypeError: tree_generator must be a string...
```

**Cause:** As of v0.9.9, `tree_generator` accepts strings rather than estimator objects directly.

**Solution:**
```python
from py_parsnip import rule_fit

# Use string identifier instead of an estimator object
spec = rule_fit(tree_generator="gradient_boosting")   # default
spec = rule_fit(tree_generator="random_forest")        # alternative
```

**Valid values for `tree_generator`:**
- `"gradient_boosting"` (default) — uses GradientBoostingRegressor/Classifier internally
- `"random_forest"` — uses RandomForestRegressor/Classifier internally

`rule_fit()` ships with `mode="unknown"`. Call `.set_mode("regression")` (or `"classification"`) before `fit()`. See textbook Chapter 43 and `_md/47-special-ts-and-sparse-models.ipynb`.

### Issue 12e: "`forecast` is missing on ModelFit"

**Symptom:** `fit.forecast(horizon=12)` raises `AttributeError` after `spec.fit(...)`.

**Cause:** `forecast(horizon=)` lives on `WorkflowFit` / `NestedWorkflowFit`, not on a raw `ModelFit`.

**Solution:** compose a workflow (`add_formula` / `add_recipe` + `add_model`), `fit()`, then call `forecast()`.

### Issue 12f: "`dynamic_reg.update()` / sklearn `linear_reg.update()` raise NotImplementedError"

**Cause:** Sequential/online `update()` is implemented only by the four PyMC engines (`linear_reg(engine="pymc")`, `pymc_hierarchical`, `poisson_bayes`, `logistic_bayes`). Raw-path `dynamic_reg` and sklearn `linear_reg` do not implement it.

**Solution:** use a PyMC engine for `update()`, or refit. See textbook Chapter 50 and `_md/48-dynamic-reg-and-online-bayes.ipynb`.


---

## Prediction Errors

### Issue 13: "KeyError: Required columns missing"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
predictions = fit.predict(test_data)
# KeyError: Required columns missing
```

**Cause:** Test data missing columns from training formula.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
# Check what's needed
print("Formula:", fit.formula)  # If available

# Ensure test has all predictor columns
train_cols = set(train.columns)
test_cols = set(test.columns)
missing = train_cols - test_cols
print(f"Missing in test: {missing}")

# Add missing columns or fix data
```

### Issue 14: "Index mismatch when comparing predictions"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'np' is not defined"
rmse = np.mean((test['y'] - predictions['.pred'])**2)
# ValueError: index mismatch
```

**Cause:** Test data has different index than predictions (RangeIndex).

**Solution:**
```python title="Illustrative: NameError. NameError: name 'np' is not defined"
# Use .values to compare underlying arrays
rmse = np.sqrt(np.mean((test['y'].values - predictions['.pred'].values)**2))
```

### Issue 15: "AttributeError: 'ModelFit' object has no attribute 'predict'"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
predictions = fit.predict(test)
# AttributeError
```

**Cause:** `fit` is not a ModelFit object (maybe unfitted spec).

**Solution:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Ensure you fit first
spec = linear_reg()
fit = spec.fit(train, 'y ~ x')  # Returns ModelFit
predictions = fit.predict(test)  # Now works
```

### Issue 16: "TypeError: predict() missing required argument 'type'"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
predictions = fit.predict(test, type='conf_int')
# Returns .pred column only, not intervals
```

**Cause:** Model doesn't support prediction intervals.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'prophet_reg' is not defined"
# Only time series models support intervals
# Prophet, ARIMA, ETS, etc.
prophet_fit = prophet_reg().fit(train, 'y ~ date')
forecast = prophet_fit.predict(test, type='conf_int')
# Returns .pred, .pred_lower, .pred_upper

# sklearn models only return .pred
sklearn_fit = rand_forest().set_mode('regression').fit(train, 'y ~ x')
preds = sklearn_fit.predict(test)  # No type argument needed
# Returns .pred only
```

---

## Recipe and Preprocessing Issues

### Issue 17: "KeyError: column not found in step_normalize()"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_normalize(['x1', 'x2'])
prepped = rec.prep(train)
# KeyError: 'x2'
```

**Cause:** Column doesn't exist in data.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
# Check columns
print(train.columns.tolist())

# Use selectors instead
from py_recipes import all_numeric_predictors
rec = recipe().step_normalize(all_numeric_predictors())
```

### Issue 18: "Cannot perform 'xor' with dtype [float64]"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_poly(['price'], degree=2)
# FormulaError: Cannot perform 'xor'
```

**Cause:** Old version before 2025-11-09 fix (column names had `^`).

**Solution:**
```python
# Update to latest version (automatic fix)
# OR use I() in formula:
'sales ~ price + I(price**2)'
```

### Issue 19: "step_pca() doesn't accept selector functions"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_pca(all_numeric_predictors(), num_comp=5)
# TypeError
```

**Cause:** Old version before 2025-11-09 enhancement.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Update to latest version (automatic support)
# OR list columns explicitly:
rec = recipe().step_pca(['x1', 'x2', 'x3'], num_comp=2)
```

### Issue 20: "step_naomit() doesn't remove Inf values"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_naomit()
result = prepped.bake(data)
# Still has ±Inf
```

**Cause:** Old version before 2025-11-09 enhancement.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Update to latest version (automatically removes Inf)
# OR manually (first run `df = df.replace([np.inf, -np.inf], np.nan)`):
rec = (recipe()
    .step_naomit())
```

### Issue 21: "MemoryError during step_pca()"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_pca(num_comp=100)
# MemoryError
```

**Cause:** Too many components or large dataset.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Reduce components
rec = recipe().step_pca(num_comp=10)

# Or use variance threshold
rec = recipe().step_pca(threshold=0.95)  # Keep 95% variance

# Or filter first
rec = (recipe()
    .step_select_corr(threshold=0.9, outcome='y')
    .step_pca(num_comp=10))
```

### Issue 22: "ValueError: could not convert string to float"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_normalize()
# ValueError: could not convert string to float: 'category_value'
```

**Cause:** Trying to normalize non-numeric columns.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Only normalize numeric columns
from py_recipes import all_numeric_predictors

rec = recipe().step_normalize(all_numeric_predictors())
```

### Issue 22b: Context-aware selectors including outcome unexpectedly

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_normalize(all_numeric_predictors())
# Outcome column appears in normalized columns
```

**Note:** `all_numeric_predictors()`, `all_predictors()`, and similar selectors automatically exclude the outcome column when used in a recipe. You do NOT need to manually exclude it. If you see the outcome included in preprocessing steps, verify the formula is set correctly before the selector is called. The outcome is extracted from the formula and propagated via a DataFrame attribute.

### Issue 22c: Data leakage in rolling/expanding features

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_rolling(['x1'], window=7)
# Model performance suspiciously good on validation set
```

**Cause:** Using default parameters for `step_rolling`/`step_expanding` before version 0.7 could cause data leakage by including the current observation in the window.

**Current defaults (safe):**
- `step_rolling`: `closed='left'` -- excludes current observation from rolling window
- `step_expanding`: `exclude_current=True` -- excludes current observation

These defaults prevent look-ahead bias. Explicitly pass `closed='right'` or `exclude_current=False` only if you intentionally want to include the current observation (e.g., for non-predictive summary statistics).

---

## Formula Parsing Errors

### Issue 23: "FormulaError: observation does not match any expected levels"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(train, 'y ~ category')
predictions = fit.predict(test)
# FormulaError: observation with value 'NewCategory' does not match expected levels
```

**Cause:** Test data has categorical level not in training.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'test' is not defined"
# This is handled automatically! Missing levels get zero columns.
# If error persists, check categorical encoding:

# Option 1: Ensure test categories exist in train
test = test[test['category'].isin(train['category'])]

# Option 2: Use recipe with dummy encoding
rec = recipe().step_dummy(columns=['category'])
wf = workflow().add_recipe(rec).add_model(spec)
```

### Issue 24: "FormulaError: no numeric columns found"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(data, 'y ~ .')
# FormulaError: no numeric columns found
```

**Cause:** All columns are non-numeric or only outcome exists.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check data types
print(data.dtypes)

# Convert to numeric if needed
data['x1'] = pd.to_numeric(data['x1'], errors='coerce')

# Or specify columns explicitly
fit = spec.fit(data, 'y ~ x1 + x2')
```

### Issue 25: "FormulaError: I() function error"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(data, 'y ~ I(x1*x2)')
# FormulaError
```

**Cause:** Syntax error in I() function.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# Ensure proper syntax
fit = spec.fit(data, 'y ~ I(x1 * x2)')  # Spaces OK

# Supported I() patterns:
# I(x1*x2) - interaction
# I(x1**2) - polynomial
# I(x1 + x2) - addition
# I(x1 / x2) - division
```

### Issue 26: "Date column causing categorical error"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(train, 'y ~ date + x1')
predictions = fit.predict(test)
# FormulaError: observation Timestamp('2024-01-01') does not match levels
```

**Cause:** The formula parser treats datetime as categorical.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
# Option 1: Use time series models (bypass formula parsing)
from py_parsnip import prophet_reg
spec = prophet_reg()
fit = spec.fit(train, 'y ~ date + x1')  # Uses fit_raw()

# Option 2: Remove date from formula
fit = spec.fit(train, 'y ~ x1')

# Option 3: Extract date features
from py_recipes import recipe
rec = (recipe()
    .step_date(['date'], features=['month', 'dow', 'year'])
    .step_rm(['date']))
wf = workflow().add_recipe(rec).add_model(spec)
```

---

## Time Series Specific Issues

### Issue 27: "DatetimeIndex has no frequency"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recursive_reg' is not defined"
spec = recursive_reg()
fit = spec.fit(data, 'y ~ lag_1')
# ValueError: DatetimeIndex must have a frequency
```

**Cause:** Index frequency not inferred.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
# Set frequency explicitly
data.index = pd.DatetimeIndex(data.index, freq='D')  # Daily

# Or let recursive engine infer (automatic in latest version)
```

### Issue 28: "ARIMA requires at least 2 observations"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'arima_reg' is not defined"
spec = arima_reg()
fit = spec.fit(data, 'y ~ date')
# ValueError: requires at least 2 observations
```

**Cause:** Dataset too small.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check data size
print(len(data))  # Should be >= 10 for ARIMA

# Use more data or simpler model
```

### Issue 29: "Prophet model failed to fit"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'prophet_reg' is not defined"
spec = prophet_reg()
fit = spec.fit(data, 'y ~ date')
# RuntimeError: Optimization terminated abnormally
```

**Cause:** Data issues (missing values, outliers, insufficient data).

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check for issues
print(data.isna().sum())
print(data['y'].describe())

# Clean data
data = data.dropna()
data = data[data['y'] > 0]  # Prophet requires positive values for multiplicative seasonality

# Or use additive seasonality
spec = prophet_reg(seasonality_mode='additive')
```

### Issue 30: "Forecast dates must be after training dates"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
predictions = fit.predict(test)
# ValueError: forecast dates must be after training dates
```

**Cause:** Test dates overlap with or precede training dates.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'train' is not defined"
# Check date ranges
print(f"Train: {train['date'].min()} to {train['date'].max()}")
print(f"Test: {test['date'].min()} to {test['date'].max()}")

# Ensure test > train
test = test[test['date'] > train['date'].max()]
```

### Issue 31: "Recursive model: No lags created"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recursive_reg' is not defined"
spec = recursive_reg(lags=7)
fit = spec.fit(data, 'y ~ date')
# Warning: No lags created
```

**Cause:** Formula doesn't include lag features.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# Recursive creates lags automatically from formula
# Just use outcome:
fit = spec.fit(data.set_index('date'), 'y')  # No predictors needed

# Or with exogenous:
fit = spec.fit(data.set_index('date'), 'y ~ temperature')
```

---

## Cross-Validation Errors

### Issue 32: "Not enough data for time_series_cv()"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, date_column='date', initial='5 years', assess='1 year')
# Error: Not enough data
```

**Cause:** Dataset smaller than initial + assess.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check data size
print(f"Date range: {data['date'].min()} to {data['date'].max()}")

# Reduce periods
folds = time_series_cv(data, date_column='date', initial='1 year', assess='3 months')
```

### Issue 33: "vfold_cv() creates unbalanced folds"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=10)
# Some folds have all Class A, others all Class B
```

**Cause:** Not using stratification.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
folds = vfold_cv(data, v=10, strata='outcome')
```

### Issue 34: "time_series_cv() creates no folds"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
folds = time_series_cv(data, date_column='date', initial='2 years', assess='1 year', skip='10 years')
# Returns empty or very few folds
```

**Cause:** Skip period too large.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'time_series_cv' is not defined"
# Reduce skip
folds = time_series_cv(data, date_column='date', initial='2 years', assess='1 year', skip='1 month')
```

### Issue 35: "CV taking too long"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid=grid, metrics=metrics)
# Takes hours...
```

**Cause:** Too many folds × hyperparameter configs.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Reduce folds
folds = vfold_cv(data, v=5)  # Instead of v=10

# Or reduce grid
grid = grid_regular(params, levels=3)  # Instead of levels=5

# Or use random search
from py_tune import grid_random
grid = grid_random(params, size=20)
```

### Issue 35b: CV metrics misaligned for lag-based recipes

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'fit_resamples' is not defined"
# After using step_lag + step_naomit in a recipe:
results = fit_resamples(wf, folds, metrics=metrics)
# ValueError: shapes do not align
# OR metrics are clearly wrong values
```

**Cause:** `step_naomit()` removes rows (e.g., NaN rows created by `step_lag()`), causing an index mismatch between truth and predictions during CV metric calculation.

**Solution:** This is handled automatically in py_tune >= 0.7. The fix uses `iloc[-len(predictions):]` alignment to ensure truth and predictions match after row removal. If you see this with an older version, update to the latest.

---

## Workflow Errors

### Issue 36: "Workflow missing model"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
wf = workflow().add_recipe(rec)
fit = wf.fit(data)
# ValueError: workflow missing model
```

**Cause:** No model added to workflow.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
wf = workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(data)
```

### Issue 37: "Workflow missing preprocessor"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
wf = workflow().add_model(linear_reg())
fit = wf.fit(data)
# ValueError: workflow missing preprocessor or formula
```

**Cause:** No recipe or formula added.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
# Option 1: Add formula
wf = workflow().add_formula('y ~ x1 + x2').add_model(linear_reg())

# Option 2: Add recipe
wf = workflow().add_recipe(recipe()).add_model(linear_reg())
```

### Issue 38: "Cannot add both recipe and formula"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
wf = workflow().add_recipe(rec).add_formula('y ~ x')
# Warning or error
```

**Cause:** Redundant preprocessors.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
# Choose one:
# Option 1: Recipe only (if complex preprocessing)
wf = workflow().add_recipe(rec).add_model(spec)

# Option 2: Formula only (if simple)
wf = workflow().add_formula('y ~ x').add_model(spec)

# Option 3: Recipe then formula (recipe runs first)
rec = recipe().step_normalize()
wf = workflow().add_recipe(rec).add_formula('y ~ x').add_model(spec)
```

### Issue 39: "extract_preprocessed_data() returns unexpected columns"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
preprocessed = fit.extract_preprocessed_data(data)
print(preprocessed.columns)
# Columns don't match expectations
```

**Cause:** Recipe transformations changed column names/count.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
# This is expected behavior! Recipes transform data.
# Examples:
# - step_pca() reduces columns to n_components
# - step_dummy() creates multiple columns per categorical
# - step_poly() adds polynomial terms

# To debug, check recipe steps:
rec = fit.extract_preprocessor()
print(rec.steps)
```

### Issue 39b: New supervised recipe step not working in workflow

**Symptom:**
```python
from py_recipes import recipe

try:
    recipe().step_select_my_custom(n_features=10)
except AttributeError as exc:
    print(type(exc).__name__)
# A name that is not a Recipe method raises AttributeError.
# Supervised steps that do exist must be listed in
# py_workflows.supervised_steps._SUPERVISED_STEP_TYPE_NAMES.
```

**Cause:** Custom supervised recipe steps must be registered in
`_SUPERVISED_STEP_TYPE_NAMES` in `py_workflows/supervised_steps.py`
(re-exported from `workflow.py`). Without registration — and without an
`is_supervised` class attribute on the step — the workflow does not know
that the step requires the outcome variable during prep.

**Solution:** Add the step class name to `_SUPERVISED_STEP_TYPE_NAMES` in
`py_workflows/supervised_steps.py` (preferred: also set `is_supervised = True`
on the step class):
```python
# In py_workflows/supervised_steps.py:
_SUPERVISED_STEP_TYPE_NAMES = frozenset(
    {
        "StepSelectPermutation",
        "StepSelectShap",
        # ... existing entries ...
        "StepSelectMyCustom",  # Add your new step here
    }
)
```

---

## WorkflowSet Issues

### Issue 40: "WorkflowSet.from_cross() requires lists"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'WorkflowSet' is not defined"
wf_set = WorkflowSet.from_cross(preproc='y ~ x', models=linear_reg())
# TypeError
```

**Cause:** Arguments must be lists.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'WorkflowSet' is not defined"
# Use lists
wf_set = WorkflowSet.from_cross(
    preproc=['y ~ x', 'y ~ x1 + x2'],
    models=[linear_reg(), rand_forest().set_mode('regression')]
)
```

### Issue 41: "fit_resamples() failing on some workflows"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
results = wf_set.fit_resamples(folds, metrics=metrics)
# Some workflows error, others succeed
```

**Cause:** Model configuration issues.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Check which workflows failed
# Errors are captured but workflow continues

# Identify failed workflows:
metrics = results.collect_metrics()
print(metrics)  # Failed workflows may be missing

# Fix individual workflows and re-create set
```

### Issue 42: "autoplot() showing unexpected results"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
results.autoplot('rmse')
# Plot looks wrong or empty
```

**Cause:** Metric name incorrect or no results.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Check available metrics
metrics = results.collect_metrics()
print(metrics['metric'].unique())

# Use correct metric name (case-sensitive)
results.autoplot('rmse')  # Not 'RMSE' or 'Rmse'
```

### Issue 42b: WorkflowSet CV failing with small fold sizes

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
results = wf_set.fit_nested_resamples(data, group_col='group', resamples=cv)
# Recipe prep errors or poor performance on small CV folds
```

**Cause:** When CV folds are small, prepping recipes on each fold can fail due to insufficient data for some preprocessing steps (e.g., PCA, normalization statistics).

**Solution:** Use `pre_prep_recipes=False` when CV folds are small:
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
results = wf_set.fit_nested_resamples(data, group_col='group',
                                       resamples=cv, pre_prep_recipes=False)
```

**Note:** `WorkflowSet.fit_nested_resamples()` and `fit_global_resamples()` accept `pre_prep_recipes` to control whether recipes are prepped once on the full data or per fold. Setting to `False` uses the full training set for recipe prep, which is safer for small folds.

---

## Grouped Modeling Issues

### Issue 43: "fit_nested() missing group column in predictions"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
nested_fit = wf.fit_nested(data, group_col='store_id')
predictions = nested_fit.predict(test)
# predictions missing 'store_id' column
```

**Cause:** Bug in older version.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'predictions' is not defined"
# Update to latest version (automatic fix)
# Group column should be in predictions

# Verify:
print(predictions.columns)  # Should include 'store_id'
```

### Issue 44: "Per-group preprocessing failing"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
nested_fit = wf.fit_nested(data, group_col='store_id', per_group_prep=True)
# Error during fit
```

**Cause:** Small group size or outcome column handling.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
# Increase min_group_size
nested_fit = wf.fit_nested(
    data,
    group_col='store_id',
    per_group_prep=True,
    min_group_size=100,  # Groups < 100 are skipped (not pooled)
)

# Restore the leaky pooled-recipe fallback only if you accept other groups' rows
# nested_fit = wf.fit_nested(..., allow_pooled_fallback=True)

# Or disable per-group prep
nested_fit = wf.fit_nested(data, group_col='store_id', per_group_prep=False)
```

### Issue 45: "time_series_nested_cv() with supervised selection steps"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from sklearn.ensemble import RandomForestRegressor
rec = recipe().step_select_permutation(top_n=10, outcome='y', model=RandomForestRegressor(n_estimators=10, random_state=0))
wf = workflow().add_recipe(rec).add_model(spec)

cv_results = wf_set.fit_nested_resamples(cv_folds, group_col='store_id', metrics=metrics)
# ValueError: could not convert string to float: 'Store_A'
```

**Cause:** Supervised selection steps receive group column.

**Solution:**
```python
# This is fixed in latest version (2025-11-12)!
# Group column automatically excluded during CV

# If error persists, update to latest version
```

### Issue 46: "Global model not using group as feature"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
global_fit = wf.fit_global(data, group_col='store_id')
# Model doesn't seem to use store_id
```

**Cause:** Expected behavior - group added automatically.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'global_fit' is not defined"
# Group column IS added to formula automatically
# Verify by checking coefficients:
_, coeffs, _ = global_fit.extract_outputs()
print(coeffs['variable'])  # Should include store_id levels
```

---

## Performance and Memory Issues

### Issue 47: "Model fitting very slow"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
fit = spec.fit(large_data, 'y ~ .')
# Takes minutes/hours
```

**Cause:** Large dataset or complex model.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'large_data' is not defined"
# Option 1: Sample data
sampled = large_data.sample(frac=0.1)  # Use 10%
fit = spec.fit(sampled, 'y ~ .')

# Option 2: Use faster model
from py_parsnip import linear_reg
spec = linear_reg()  # Faster than random forest

# Option 3: Reduce features
rec = recipe().step_select_corr(threshold=0.9, outcome='y')

# Option 4: Reduce tree model complexity
spec = rand_forest(trees=50, min_n=20).set_mode('regression')
# Instead of trees=500, min_n=2
```

### Issue 48: "Out of memory during PCA"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe().step_pca(num_comp=100)
# MemoryError
```

**Cause:** Too many components or too much data.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Reduce components
rec = recipe().step_pca(num_comp=10)

# Or use variance threshold
rec = recipe().step_pca(threshold=0.95)

# Or filter columns first
rec = (recipe()
    .step_select_corr(threshold=0.9, outcome='y')
    .step_pca(num_comp=10))
```

### Issue 49: "Notebook kernel dying during training"

**Symptom:**
```
Kernel died, restarting...
```

**Cause:** Out of memory.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Reduce data size
data = data.sample(frac=0.5)

# Reduce model complexity
spec = rand_forest(trees=50).set_mode('regression')  # Fewer trees

# Clear variables
del large_variable
import gc
gc.collect()
```

### Issue 50: "Slow predictions on test data"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
predictions = fit.predict(large_test)
# Takes very long
```

**Cause:** Large test set or complex preprocessing.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'large_test' is not defined"
# Batch predictions
batch_size = 1000
all_preds = []

for i in range(0, len(large_test), batch_size):
    batch = large_test.iloc[i:i+batch_size]
    preds = fit.predict(batch)
    all_preds.append(preds)

predictions = pd.concat(all_preds)
```

---

## Common Error Messages

![Five error neighborhoods: install, formula, recipe leakage, time-series args, and grouped skip / pooled-fallback leaks.](../images/quickstart/qs_error_map.png)

### Error: "ValueError: Input contains NaN"

**Cause:** Missing values in data.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Option 1: Remove rows
data = data.dropna()

# Option 2: Impute
from py_recipes import recipe
rec = recipe().step_impute_median()

# Option 3: Check specific columns
print(data.isna().sum())
```

### Error: "ValueError: Input contains Inf"

**Cause:** Infinite values in data.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Option 1: Remove rows
data = data.replace([np.inf, -np.inf], np.nan).dropna()

# Option 2: Use recipe (latest version)
rec = recipe().step_naomit()  # Removes NaN and Inf

# Option 3: Cap values
data = data.clip(lower=-1e10, upper=1e10)
```

### Error: "ValueError: Sample size too small"

**Cause:** Not enough data for operation.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check data size
print(len(data))

# Need more data or simpler model
# Minimum recommended: 30+ observations
```

### Error: "TypeError: unsupported operand type(s)"

**Cause:** Wrong data type (e.g., string in numeric operation).

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check data types
print(data.dtypes)

# Convert to numeric
data['x'] = pd.to_numeric(data['x'], errors='coerce')
```

### Error: "AttributeError: 'DataFrame' object has no attribute 'X'"

**Cause:** Accessing non-existent attribute/method.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Check DataFrame methods
print(dir(data))

# Use correct syntax
# data.X → data['X'] for columns
```

### Error: "TypeError" when checking frozen model params with isinstance

**Cause:** Blueprint and ModelSpec use `MappingProxyType` for immutability. `isinstance(x, dict)` returns `False` for `MappingProxyType` objects even though they behave like dictionaries.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'params' is not defined"
import collections.abc

# Wrong - fails for MappingProxyType:
if isinstance(params, dict):
    ...

# Correct - works for both dict and MappingProxyType:
if isinstance(params, collections.abc.Mapping):
    ...
```

### Error: "KeyError" when using tuple as DataFrame column selector

**Cause:** `df[tuple]` is treated as a multi-level index key by pandas, not as a column selector.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'df' is not defined"
cols = ('x1', 'x2', 'x3')

# Wrong - pandas interprets as multi-level index:
subset = df[cols]

# Correct - convert to list first:
subset = df[list(cols)]
```

### Error: "is not np.nan" always evaluates True

**Cause:** Python's `is` operator checks identity, not value equality. Since `np.nan` creates a new object each time, `x is not np.nan` is always `True`, even when `x` is `nan`.

**Solution:**
```python
import numpy as np
import pandas as pd

x = np.nan

# Wrong - always True:
if x is not np.nan:
    print("This always runs!")

# Correct options:
if not np.isnan(x):
    print("Value is not NaN")

if not pd.isna(x):
    print("Value is not NaN (pandas-aware)")
```

### Error: "TypeError: 'float' object is not callable" with durbin_watson

**Cause:** In statsmodels, `durbin_watson` is a **property** (not a method), so calling it with `()` raises a TypeError.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Wrong - durbin_watson is a property, not a method:
dw = results.durbin_watson()

# Correct - access as property (no parentheses):
dw = results.durbin_watson
```

### Note: Datetime columns auto-excluded from formulas

Datetime columns are automatically excluded when using `"y ~ ."` formulas. This prevents the formula parser from treating timestamps as categorical variables. If you need date-derived features, use recipe steps:

```python title="Illustrative: NameError. NameError: name 'spec' is not defined. Did you mean: 'super'?"
# "y ~ ." automatically excludes datetime columns
fit = spec.fit(data, 'y ~ .')  # date columns are silently dropped

# To use date features, extract them via recipe steps:
rec = (recipe()
    .step_date(['date'], features=['month', 'dow', 'year'])
    .step_rm(['date']))

# Or use I() for formula-level transformations:
# I(x1*x2) for interactions, I(x1**2) for polynomials
```

### Note: n_jobs=-1 can cause OOM with large group counts

**Cause:** Using `n_jobs=-1` (all CPU cores) with 120+ groups in nested/grouped workflows can exhaust system memory, causing OS-level OOM kills.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
# Wrong - can OOM with many groups:
nested_fit = wf.fit_nested(data, group_col='store_id', n_jobs=-1)

# Correct - use sequential for large group counts:
nested_fit = wf.fit_nested(data, group_col='store_id', n_jobs=1)

# Or leave one core free:
nested_fit = wf.fit_nested(data, group_col='store_id', n_jobs=-2)
```

### Note: PyMC vs sklearn coefficient column names

**Cause:** PyMC engines and sklearn engines use different column names in the coefficients DataFrame returned by `extract_outputs()`.

**Reference:**

| Engine | Term column | Value column | Error column | CI columns |
|--------|-------------|--------------|--------------|------------|
| PyMC   | term        | estimate     | std_error    | lower_ci, upper_ci |
| sklearn| variable    | coefficient  | std_error    | conf_low, conf_high |

**Solution:**
```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
_, coeffs, _ = fit.extract_outputs()

# Check which columns exist:
print(coeffs.columns.tolist())

# Use the appropriate column name based on engine:
if 'term' in coeffs.columns:
    # PyMC engine
    print(coeffs[['term', 'estimate', 'std_error']])
else:
    # sklearn engine
    print(coeffs[['variable', 'coefficient', 'std_error']])
```

---

## Getting More Help

### Documentation

**Comprehensive Guides:**
- GETTING_STARTED_GUIDE.md - Beginner basics
- DATA_PREPROCESSING_GUIDE.md - Recipe deep dive
- RESAMPLING_GUIDE.md - Cross-validation strategies
- COMPLETE_MODEL_REFERENCE.md - 78 model spec files
- COMPLETE_WORKFLOW_REFERENCE.md - Workflows in detail
- COMPLETE_PANEL_GROUPED_GUIDE.md - Grouped modeling
- COMPLETE_TUNING_REFERENCE.md - Hyperparameter tuning

**Quick References:**
- REFERENCE_DOCUMENTATION_SUMMARY.md - Index of all guides
- CLAUDE.md - Architecture and implementation notes

### Example Notebooks

Located in `examples/` directory:
- 01_hardhat_demo.ipynb - Data preprocessing
- 02_parsnip_demo.ipynb - Basic models
- 05_recipes_comprehensive_demo.ipynb - All 184 recipe step methods
- 10_tune_demo.ipynb - Hyperparameter tuning
- 11_workflowsets_demo.ipynb - Multi-model comparison
- 13_panel_models_demo.ipynb - Grouped modeling

### Testing

Run tests to verify installation and check for regressions:

```bash
# All tests
python -m pytest tests/ -v

# Specific component
python -m pytest tests/test_parsnip/ -v
python -m pytest tests/test_recipes/ -v
python -m pytest tests/test_workflows/ -v
```

### Common Debugging Workflow

1. **Isolate the issue:**
   ```python
   # Test with minimal example
   data = pd.DataFrame({'x': [1, 2, 3], 'y': [2, 4, 6]})
   spec = linear_reg()
   fit = spec.fit(data, 'y ~ x')
   # Does this work?
   ```

2. **Check data:**
   ```python
   print(data.dtypes)
   print(data.head())
   print(data.isna().sum())
   print(data.shape)
   ```

3. **Verify versions:**
   ```bash
   pip list | grep -E "(pandas|numpy|sklearn)"
   ```

4. **Enable logging:**
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

5. **Check source code:**
   ```python
   # For errors in specific functions
   import inspect
   print(inspect.getsourcefile(problematic_function))
   ```

### Reporting Issues

If you find a bug:

1. **Create minimal reproducible example:**
   ```python
   import pandas as pd
   from py_parsnip import linear_reg

   data = pd.DataFrame({'x': [1, 2, 3], 'y': [2, 4, 6]})
   spec = linear_reg()
   fit = spec.fit(data, 'y ~ x')  # Error occurs here
   ```

2. **Include version information:**
   ```python
   import sys
   print(f"Python: {sys.version}")
   print(f"Pandas: {pd.__version__}")
   ```

3. **Document error message:**
   - Full traceback
   - Error type and message
   - What you expected vs. what happened

4. **Check if already fixed:**
   - Review recent commits
   - Check issue tracker
   - Try latest version

---

## Formulaic Migration Issues (v0.7.0+)

### Issue 51: "AttributeError: 'ModelSpec' object has no attribute..."

**Symptom:**
```python
# Old patsy code failing after update
```

**Cause:** Project migrated from patsy to formulaic in v0.7.0.

**Solution:**
```python
# Formulaic is mostly compatible with patsy syntax
# Key differences:
# - ModelSpec is now from formulaic, not patsy
# - ModelSpec is picklable (enables parallel processing)
# - Some edge cases in formula parsing may differ

# If you encounter issues, check formula syntax:
# - Use `y ~ x1 + x2` format (unchanged)
# - I() transformations work: I(x1*x2), I(x1**2)
```

### Issue 52: "Parallel processing not working"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
results = wf_set.fit_nested(data, group_col='group', n_jobs=-1)
# Still runs sequentially or errors
```

**Cause:** n_jobs parameter requires loky backend.

**Solution:**
```python title="Illustrative: syntax. invalid syntax"
# Ensure joblib is installed
pip install joblib

# n_jobs values:
# 1 or None: Sequential (default)
# -1: Use all CPU cores
# -2: Use all cores minus 1
# N > 1: Use exactly N workers

# Methods supporting n_jobs:
# - WorkflowSet.fit_nested(), fit_nested_resamples(), fit_global_resamples()
# - Workflow.fit_nested()
# - All 8 tune methods: fit_resamples(), tune_grid(), tune_random(),
#   tune_race_anova(), tune_race_win_loss(), tune_sim_anneal(), tune_bayes(), tune_genetic()
```

### Issue 53: "Pickling error during parallel execution"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid, n_jobs=-1)
# PicklingError: Can't pickle...
```

**Cause:** Some objects not picklable for parallel processing.

**Solution:**
```python
# formulaic ModelSpec is picklable (unlike patsy)
# If you encounter pickling errors:
# 1. Ensure using formulaic (default in v0.7.0+)
# 2. Custom objects in recipes may need __reduce__ methods
# 3. Fall back to sequential: n_jobs=1
```

### Issue 54: "Shape mismatch with NaN target values"

**Symptom:**
```python title="Illustrative: NameError. NameError: name 'initial_time_split' is not defined"
split = initial_time_split(data, prop=0.8)
wf_fit = wf.fit(split.training())
# ValueError: shapes don't match or extract_outputs() crashes
```

**Cause:** Data has NaN values in the target column (trailing future rows or scattered gaps). `mold()` silently drops NaN outcome rows, causing shape mismatches downstream.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import initial_time_split

# Use target= and drop_na_target= to handle NaN targets at split time
split = initial_time_split(data, prop=0.8, target='demand', drop_na_target=True)

# Also works with time_series_cv
folds = time_series_cv(data, date_column='date', initial='2 years',
                       assess='3 months', target='demand', drop_na_target=True)
```

These parameters are available on all rsample functions: `initial_time_split()`, `time_series_cv()`, `time_series_nested_cv()`, `time_series_global_cv()`, and `vfold_cv()`.

---

## Summary

You've learned how to troubleshoot:

✓ **Installation issues** - ModuleNotFoundError, import errors, kernel issues
✓ **Model fitting errors** - Mode setting, formulas, singular matrices, multicollinearity
✓ **Prediction errors** - Missing columns, index mismatches, type errors
✓ **Recipe issues** - Column errors, XOR errors, memory issues, selector support
✓ **Formula parsing** - Categorical levels, I() functions, datetime handling
✓ **Time series issues** - Frequency errors, ARIMA/Prophet failures, recursive models
✓ **CV errors** - Insufficient data, unbalanced folds, performance issues
✓ **Workflow errors** - Missing components, preprocessor conflicts
✓ **WorkflowSet issues** - from_cross() usage, fit_resamples() errors
✓ **Grouped modeling** - Per-group preprocessing, supervised selection, CV with groups
✓ **Performance issues** - Slow fitting, memory errors, optimization strategies
✓ **Common error messages** - NaN, Inf, sample size, type errors
✓ **Formulaic migration** - patsy to formulaic changes, parallel processing, pickling

**Key Debugging Steps:**
1. Check data (types, missing values, shape)
2. Verify installation and versions
3. Test with minimal example
4. Enable logging for details
5. Consult documentation and tests

**Most Common Issues:**
- Forgetting `.set_mode('regression')` for sklearn models
- Missing `~` in formulas
- Index mismatches (use `.values`)
- Old versions (update for latest fixes!)
- Using random splits for time series
- mapie 1.2 import changes (`MapieRegressor` replaced)
- Using `isinstance(x, dict)` on frozen model params (use `collections.abc.Mapping`)
- Using `is not np.nan` instead of `not np.isnan(x)` or `pd.isna(x)`
- Calling `durbin_watson()` as method instead of accessing as property
- `n_jobs=-1` with 120+ groups causing OOM (use sequential or `n_jobs=-2`)

---

**Troubleshooting Statistics:**
- **Issues Covered:** 67 common issues with solutions
- **Error Messages:** 12 frequent error messages explained
- **Quick Diagnostics:** 5-step initial debugging process
- **Documentation Links:** 12+ guides and notebook examples

**Code References:**
- All package source: `py_parsnip/`, `py_workflows/`, `py_recipes/`, etc.
- Tests: `tests/` directory (1028 test files under `tests/`)
- Examples: `examples/` directory (104 demo notebooks)
- Architecture: CLAUDE.md (comprehensive implementation notes)

**Recent Changes (v1.0.2):**
- 78 model specs, 99 engines
- INT_PARAMS auto-detection in grid_regular, grid_random, sim_anneal, bayes (40 parameters)
- `is not np.nan` bug pattern fixed across 10+ engines (always True; use `not np.isnan()`)
- `durbin_watson` accessed as property, not method, in statsmodels engines
- Datetime columns auto-excluded from `"y ~ ."` formulas
- `I()` transformations: `I(x1*x2)` interactions, `I(x1**2)` polynomials (formulaic syntax)
- `group_vfold_cv()` exported from py_rsample
- All 8 tune methods support `n_jobs` for parallel processing

**Recent Changes (v0.8.0+):**
- mapie 1.2 migration (SplitConformalRegressor, CrossConformalRegressor, TimeSeriesRegressor)
- sarimax_reg deprecated in favor of arima_reg with seasonal parameters
- Data leakage prevention defaults: step_rolling(closed='left'), step_expanding(exclude_current=True)
- Context-aware recipe selectors (automatic outcome exclusion)
- Row-aligned CV metrics for recipes that remove rows
- PyMC coefficient column standardization (term/estimate/std_error/lower_ci/upper_ci)

**Recent Changes (v0.7.0+):**
- Formula parsing migrated from `patsy` to `formulaic` (picklable ModelSpec)
- Parallel processing via `loky`/`joblib` backend with `n_jobs` parameter
- MappingProxyType immutability for Blueprint and ModelSpec

**Related Guides:**
- GETTING_STARTED_GUIDE.md - Basics and common patterns
- DATA_PREPROCESSING_GUIDE.md - Recipe debugging
- RESAMPLING_GUIDE.md - CV troubleshooting
- COMPLETE_MODEL_REFERENCE.md - Model-specific issues
- REFERENCE_DOCUMENTATION_SUMMARY.md - Full guide index
