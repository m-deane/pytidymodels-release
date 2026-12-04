# Troubleshooting Guide

Common issues and solutions for py-tidymodels. Each Python example defines the names it uses.

## Quick Diagnostics

### First Steps When Something Goes Wrong

**1. Check Python and package versions:**

```bash
python --version
pip list | grep -E "(pandas|numpy|sklearn|statsmodels|prophet)"
```

**2. Verify installation:**

```python
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

print(linear_reg().model_type, recipe().steps, workflow().spec)
```

**3. Run a simple test:**

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
spec = linear_reg()
fit = spec.fit(data, "y ~ x")
print(type(fit).__name__)
```

**4. Check data types:**

```python
import pandas as pd

data = pd.DataFrame({"x": [1.0, 2.0, None], "y": [2.0, 4.0, 6.0]})
print(data.dtypes)
print(data.head())
print(f"Shape: {data.shape}")
print(f"Missing: {data.isna().sum().to_dict()}")
```

## Installation Issues

### ModuleNotFoundError: No module named 'py_parsnip'

The import is running in an environment where the package is not installed.

```bash
pip install -e .
python -c "from py_parsnip import linear_reg; print('Installed')"
```

### numpy.dtype size changed (binary incompatibility)

pmdarima wheels built against NumPy 1.x fail under NumPy 2. `arima_reg` can use the statsmodels engine instead of that optional backend.

```python
from py_parsnip import arima_reg

spec = arima_reg().set_engine("statsmodels")
print(spec.model_type, spec.engine)
```

```bash
pip install 'numpy<2.0'
```

### Jupyter Not Finding Package After Install

The notebook kernel is a different Python than the one that installed the package.

```bash
python -m ipykernel install --user --name=py-tidymodels-env
```

In Jupyter, choose Kernel, then Change Kernel, then `py-tidymodels-env`.

## Model Fitting Errors

### TypeError: unexpected keyword argument 'mode'

`decision_tree`, `nearest_neighbor`, `svm_rbf`, `svm_linear`, and `mlp` do not take `mode` in the constructor. Call `.set_mode("regression")` on the spec.

```python
from py_parsnip import decision_tree, mlp, nearest_neighbor, svm_linear, svm_rbf

for factory in (decision_tree, nearest_neighbor, svm_rbf, svm_linear, mlp):
    try:
        factory(mode="regression")
    except TypeError as exc:
        print(factory.__name__, type(exc).__name__)
    spec = factory().set_mode("regression")
    print(factory.__name__, spec.mode)
```

### ValueError: formula has no tilde

A formula needs a left-hand side, a tilde, and a right-hand side. `fit` raises `ValueError` when the string cannot be parsed.

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"y": [2.0, 4.0, 6.0], "x1": [1.0, 2.0, 3.0], "x2": [0.0, 1.0, 0.0]})
spec = linear_reg()
try:
    spec.fit(data, "y")
except ValueError as exc:
    print(type(exc).__name__)

fit = spec.fit(data, "y ~ x1 + x2")
fit_all = spec.fit(data, "y ~ .")
print(type(fit).__name__, type(fit_all).__name__)
```

### ValueError: column is not in the data

Column names are case-sensitive. A missing name fails while the formula is parsed.

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"sales": [1.0, 2.0, 3.0], "price": [4.0, 5.0, 6.0]})
print(data.columns.tolist())
spec = linear_reg()
try:
    spec.fit(data, "sales ~ Price")
except ValueError as exc:
    print(exc)

fit = spec.fit(data, "sales ~ price")
print(type(fit).__name__)
```

### Rank-deficient design

Duplicate columns make the design matrix rank-deficient. The statsmodels engine warns with `SingularMatrixWarning` and the coefficients are not unique. Check the correlation, drop the duplicate, or fit a penalized spec.

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame(
    {"y": [1.0, 2.0, 3.0, 4.0], "x1": [1.0, 2.0, 3.0, 4.0], "x2": [1.0, 2.0, 3.0, 4.0]}
)
print(data[["x1", "x2"]].corr())
data = data.drop(columns="x2")
spec = linear_reg(penalty=0.01, mixture=1.0)
fit = spec.fit(data, "y ~ x1")
print(fit.extract_outputs()[1]["variable"].tolist())
```

## Prediction Errors

### Required columns missing

The test frame needs every predictor the training formula used.

```python
import pandas as pd

train = pd.DataFrame({"y": [1.0, 2.0], "x1": [1.0, 2.0], "x2": [3.0, 4.0]})
test = pd.DataFrame({"y": [3.0], "x1": [5.0]})
missing = set(train.columns) - set(test.columns)
print(f"Missing in test: {sorted(missing)}")
```

### Index mismatch when comparing predictions

Predictions keep their own index. Compare the underlying arrays.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

test = pd.DataFrame({"y": [1.0, 3.0, 5.0], "x": [1.0, 2.0, 3.0]}, index=[10, 20, 30])
predictions = linear_reg().fit(test, "y ~ x").predict(test)
rmse = float(np.sqrt(np.mean((test["y"].values - predictions[".pred"].values) ** 2)))
print(round(rmse, 6))
```

## Recipe and Preprocessing Issues

### TypeError: step_dummy() missing required columns

`step_dummy(columns, one_hot=True, contrasts="treatment")` requires `columns`. A selector such as `all_nominal()` is accepted.

```python
from py_recipes import recipe
from py_recipes.selectors import all_nominal

try:
    recipe().step_dummy()
except TypeError as exc:
    print(exc)

rec = recipe().step_dummy(["category"])
rec = recipe().step_dummy(all_nominal(), one_hot=True)
print(len(rec.steps))
```

### TypeError: step_select_corr() missing required outcome

`step_select_corr(outcome, threshold=0.9, method="multicollinearity")` requires `outcome`. This is the supervised filter. `step_corr` is the unsupervised filter and does not take an outcome.

```python
from py_recipes import recipe

try:
    recipe().step_select_corr(threshold=0.9)
except TypeError as exc:
    print(exc)

supervised = recipe().step_select_corr("y", threshold=0.9, method="multicollinearity")
unsupervised = recipe().step_corr(threshold=0.9)
print(type(supervised.steps[0]).__name__, type(unsupervised.steps[0]).__name__)
```

### Powers belong inside I()

`I()` marks an arithmetic expression so the formula parser keeps it as a numeric term.

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"sales": [1.0, 4.0, 9.0], "price": [1.0, 2.0, 3.0]})
fit = linear_reg().fit(data, "sales ~ price + I(price**2)")
print(fit.extract_outputs()[1]["variable"].tolist())
```

### ValueError: could not convert string to float

`step_normalize` on a categorical column tries to cast the strings. Pass numeric columns, or `all_numeric_predictors()`.

```python
import pandas as pd
from py_recipes import all_numeric_predictors, recipe

data = pd.DataFrame(
    {"y": [1.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0], "category": ["a", "b", "a"]}
)
try:
    recipe().step_normalize(["category"]).prep(data)
except ValueError as exc:
    print(exc)

baked = recipe().step_normalize(all_numeric_predictors()).prep(data).bake(data)
print(baked.columns.tolist())
```

## Formula Parsing Errors

### ValueError: new factor levels

A formula fit rejects a test level that was absent from training. `step_dummy` keeps the training levels and encodes an unseen level as zeros, with a warning.

```python
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

train = pd.DataFrame(
    {"y": [1.0, 2.0, 3.0, 4.0], "category": ["a", "b", "a", "b"], "x": [1.0, 2.0, 3.0, 4.0]}
)
test = pd.DataFrame({"y": [1.5], "category": ["z"], "x": [2.0]})
kept = test[test["category"].isin(set(train["category"]))]
print(len(kept))

try:
    linear_reg().fit(train, "y ~ category").predict(test)
except ValueError as exc:
    print(exc)

fit = workflow().add_recipe(recipe().step_dummy(["category"])).add_model(linear_reg()).fit(train)
print(list(fit.predict(test).columns))
```

### Datetime columns in a formula

`step_date` extracts calendar fields. The default `keep_original_date=False` already drops the source column, so a following `step_rm(["date"])` cannot find it. Keep the column, then remove it, or leave the default and do not call `step_rm`. A raw-path spec such as `prophet_reg` is built for a date column; fitting it needs the optional `prophet` package, so this page only constructs the spec.

```python
import pandas as pd
from py_parsnip import linear_reg, prophet_reg
from py_recipes import recipe
from py_workflows import workflow

train = pd.DataFrame(
    {
        "y": [1.0, 2.0, 3.0, 4.0],
        "x1": [1.0, 2.0, 1.0, 2.0],
        "date": pd.date_range("2020-01-01", periods=4, freq="D"),
    }
)
fit = linear_reg().fit(train, "y ~ x1")
print(type(fit).__name__)

rec = recipe().step_date(
    "date", features=["month", "dayofweek", "year"], keep_original_date=True
).step_rm(["date"])
wf = workflow().add_recipe(rec).add_model(linear_reg())
baked = wf.fit(train)
print(type(baked).__name__)

spec = prophet_reg(seasonality_mode="additive")
print(spec.model_type, spec.args["seasonality_mode"])
```

## Time Series Specific Issues

### DatetimeIndex has no frequency

Give the index an explicit frequency when inference leaves it unset.

```python
import pandas as pd

data = pd.DataFrame(
    {"y": [1.0, 2.0, 3.0]},
    index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
)
data.index = pd.DatetimeIndex(data.index, freq="D")
print(data.index.freq)
```

### Prophet model failed to fit

Check missing values and the sign of the outcome before a multiplicative seasonal model. Non-positive values are incompatible with multiplicative seasonality. This environment may not have the `prophet` package installed, so the example cleans the frame and constructs `prophet_reg` without fitting.

```python
import pandas as pd
from py_parsnip import prophet_reg

data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=12, freq="D"),
        "y": [1.0, 2.0, None, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 2.0],
    }
)
print(data.isna().sum().to_dict())
print(data["y"].describe())
data = data.dropna()
data = data[data["y"] > 0]
spec = prophet_reg(seasonality_mode="additive")
print(len(data), spec.args["seasonality_mode"])
```

## Cross-Validation Errors

### Not enough data for time_series_cv()

`initial="1 year"` plus `assess="3 months"` needs at least 455 daily rows. On a shorter series, pass row counts.

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_cv

data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=40, freq="D"),
        "y": np.arange(40, dtype=float),
    }
)
print(f"Date range: {data['date'].min().date()} to {data['date'].max().date()}")
try:
    time_series_cv(data, date_column="date", initial="1 year", assess="3 months")
except ValueError as exc:
    print(exc)

folds = time_series_cv(data, date_column="date", initial=20, assess=5)
print(len(list(folds)))
```

### CV taking too long

Shrink the resample or the grid before launching a search. Building the objects does not fit a model.

```python
import pandas as pd
from py_rsample import vfold_cv
from py_tune import grid_random, grid_regular

data = pd.DataFrame({"y": list(range(20)), "x": list(range(20, 40))})
folds = vfold_cv(data, v=5)
params = {"penalty": {"range": (0.01, 1.0)}}
grid = grid_regular(params, levels=3)
random_grid = grid_random(params, size=5, seed=1)
print(len(list(folds)), len(grid), len(random_grid))
```

## Workflow Errors

### Workflow missing model

`fit` raises `ValueError` until the workflow has a model spec.

```python
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x1": [1.0, 2.0, 3.0, 4.0]})
rec = recipe("y ~ x1").step_normalize(["x1"])
try:
    workflow().add_recipe(rec).fit(data)
except ValueError as exc:
    print(exc)

fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(data)
print(type(fit).__name__)
```

### Workflow missing preprocessor

`fit` also raises `ValueError` until the workflow has a formula or a recipe.

```python
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [1.0, 2.0, 3.0], "x2": [0.0, 1.0, 0.0]})
try:
    workflow().add_model(linear_reg()).fit(data)
except ValueError as exc:
    print(exc)

fit_formula = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
fit_recipe = workflow().add_recipe(recipe("y ~ x1")).add_model(linear_reg()).fit(data)
print(type(fit_formula).__name__, type(fit_recipe).__name__)
```

## Performance and Memory Issues

### Model fitting very slow

Fit a smaller frame, use `linear_reg`, or drop a correlated predictor with `step_select_corr` (the outcome argument is required). Construct a smaller forest when a tree model is actually required; this page does not fit one.

```python
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_recipes import recipe

large_data = pd.DataFrame(
    {"y": [1.0, 2.0, 3.0, 4.0, 5.0], "x1": [1.0, 2.0, 3.0, 4.0, 5.0], "x2": [2.0, 4.0, 6.0, 8.0, 10.0]}
)
sampled = large_data.sample(n=4, random_state=1)
fit = linear_reg().fit(sampled, "y ~ .")
rec = recipe().step_select_corr("y", threshold=0.9)
spec = rand_forest(trees=50, min_n=20).set_mode("regression")
print(type(fit).__name__, len(rec.steps), spec.mode)
```

### Notebook kernel dying

Sample the frame, keep the forest small, and collect garbage after deleting a large object.

```python
import gc

import pandas as pd
from py_parsnip import rand_forest

data = pd.DataFrame({"y": list(range(20)), "x": list(range(20))})
data = data.sample(frac=0.5, random_state=1)
spec = rand_forest(trees=50).set_mode("regression")
large_variable = data.copy()
del large_variable
gc.collect()
print(spec.mode, len(data))
```

## Common Error Messages

### Missing values

`dropna` removes incomplete rows. `step_impute_median` fills numeric gaps from the training median. A direct `linear_reg` fit drops rows that are missing in the formula columns and warns, rather than raising `ValueError`.

```python
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, None, 3.0, 4.0]})
print(data.isna().sum().to_dict())
complete = data.dropna()
fit = linear_reg().fit(complete, "y ~ x")
baked = recipe().step_impute_median(["x"]).prep(data).bake(data)
print(type(fit).__name__, baked["x"].tolist())
```

### Infinite values

Replace infinities, or let `step_naomit` drop those rows. `step_naomit` removes both NaN and infinite values.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [1.0, np.inf, 3.0]})
finite = data.replace([np.inf, -np.inf], np.nan).dropna()
baked = recipe().step_naomit().prep(data).bake(data)
clipped = data.replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=-1e10, upper=1e10)
print(len(finite), len(baked), clipped["x"].tolist())
```

### ValueError: sample is too small for the split

`time_series_cv` states how many rows the requested windows need. Print the length, then shorten `initial` and `assess`.

```python
import pandas as pd
from py_rsample import time_series_cv

data = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=12, freq="D"), "y": list(range(12))}
)
print(len(data))
try:
    time_series_cv(data, date_column="date", initial=30, assess=10)
except ValueError as exc:
    print(exc)
```

## Common Debugging Workflow

1. **Isolate the issue:**

```python
import pandas as pd
from py_parsnip import linear_reg

data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
spec = linear_reg()
fit = spec.fit(data, "y ~ x")
print(type(fit).__name__)
```

2. **Check data:**

```python
import pandas as pd

data = pd.DataFrame({"x": [1.0, None, 3.0], "y": [2.0, 4.0, 6.0]})
print(data.dtypes)
print(data.head())
print(data.isna().sum().to_dict())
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
logging.getLogger("py_parsnip").debug("diagnostics enabled")
```

## Most Common Issues Summary

- Passing `mode=` into a constructor that only accepts it through `.set_mode("regression")`
- Omitting `~` from a formula
- Comparing predictions and outcomes on different indexes (use `.values`)
- Calling `step_dummy()` without `columns`, or `step_select_corr()` without `outcome`
- Drawing a random split on a time series

## See Also

- [Quickstart](quickstart.md)
- [Recipes](recipes.md)
- [Resampling](resampling.md)
- [Workflows](workflows.md)
