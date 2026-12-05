# Workflow Guide

Workflows compose preprocessing, model fitting, and prediction into unified pipelines.

## Basic Workflow

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n) + np.arange(n) * 0.05,
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]

wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
wf_fit = wf.fit(train)
predictions = wf_fit.predict(test)
print(predictions.head())
wf_fit = wf_fit.evaluate(test, inplace=True)
outputs, coefs, stats = wf_fit.extract_outputs()
print(stats.loc[stats["metric"] == "rmse", ["split", "value"]])
```

## Method Chaining

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(1)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]

outputs, coefs, stats = (
    workflow()
    .add_formula("y ~ .")
    .add_model(linear_reg())
    .fit(train)
    .evaluate(test, inplace=True)
    .extract_outputs()
)
print(outputs[["actuals", "fitted"]].head())
```

## With Recipes

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(2)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
    "category": rng.choice(["a", "b"], n),
})
train = frame.iloc[:28].copy()
test = frame.iloc[28:].copy()

rec = recipe("y ~ x1 + x2 + category", train).step_normalize().step_dummy(["category"])
prepped = rec.prep(train)
train_proc = prepped.bake(train)
test_proc = prepped.bake(test)

wf = workflow().add_formula("y ~ .").add_model(linear_reg())
wf_fit = wf.fit(train_proc).evaluate(test_proc, inplace=True)
print(wf_fit.extract_outputs()[2].query("metric == 'rmse'"))
```

## Parallel Processing

All fit methods accept `n_jobs`: `1` or `None` is sequential, `-1` uses every core, `-2` uses every core but one, and a positive integer uses that many workers. The run below stays on one worker.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(3)
n = 16
one = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "store_id": "north",
})
other = one.copy()
other["store_id"] = "south"
other["y"] = other["y"] + 1.0
panel = pd.concat([one, other], ignore_index=True)

wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
nested_fit = wf.fit_nested(panel, group_col="store_id", n_jobs=1, min_group_size=8)
outputs, coefs, stats = nested_fit.extract_outputs()
print(outputs.groupby("group").size())
```

## Recipe Preprocessing Control

`fit_resamples` refits the workflow on each analysis set. A recipe stored on the workflow is prepared as part of that fit. There is no `pre_prep_recipes` argument.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_workflows import workflow

rng = np.random.default_rng(4)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
folds = vfold_cv(frame, v=3)
results = fit_resamples(wf, resamples=folds)
print(results.show_best("rmse", n=1))
```

**When the recipe should be fit inside each resample:**

* The fold is small and centering, scaling, or encoding should use only that fold's analysis rows
* The recipe has a supervised step such as target encoding
* The same workflow will later be scored on data the analysis rows never saw

## Panel/Grouped Models

### Nested Approach

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(5)
n = 16
north = pd.DataFrame({
    "date": pd.date_range("2021-01-01", periods=n, freq="MS"),
    "sales": 20 + np.arange(n) * 0.2 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 6, n),
    "store_id": "north",
})
south = north.copy()
south["store_id"] = "south"
south["sales"] = south["sales"] + 3
panel = pd.concat([north, south], ignore_index=True)
train = panel.iloc[:24]
test = panel.iloc[24:]

wf = workflow().add_formula("sales ~ price").add_model(linear_reg())
nested_fit = wf.fit_nested(train, group_col="store_id", n_jobs=1, min_group_size=8)
predictions = nested_fit.predict(test)
print(predictions.head())
outputs, coefs, stats = nested_fit.extract_outputs()
print(outputs[["store_id", "actuals", "fitted"]].head())
```

### Global Approach

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(6)
n = 16
north = pd.DataFrame({
    "sales": 20 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 6, n),
    "store_id": "north",
})
south = north.copy()
south["store_id"] = "south"
south["sales"] = south["sales"] + 3
panel = pd.concat([north, south], ignore_index=True)

wf = workflow().add_formula("sales ~ price").add_model(linear_reg())
global_fit = wf.fit_global(panel, group_col="store_id")
print(global_fit.extract_outputs()[2].query("metric == 'rmse'"))
```

When to use each:

* Nested: different patterns per group, such as premium and budget stores
* Global: similar patterns, or too few rows in a group for its own model

## Forecasting

`forecast(horizon=)` builds the future dates from the training index. This example uses ARIMA. A Prophet spec is printed and not fit, because the prophet package is not installed here.

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_reg, prophet_reg
from py_workflows import workflow

rng = np.random.default_rng(7)
n = 16
months = pd.date_range("2021-01-01", periods=n, freq="MS")
train = pd.DataFrame({
    "date": months,
    "sales": 40 + np.arange(n) * 0.4 + rng.normal(0, 1, n),
})
wf = workflow().add_formula("sales ~ date").add_model(arima_reg(non_seasonal_ar=1))
wf_fit = wf.fit(train)
forecast_df = wf_fit.forecast(horizon=3)
print(forecast_df)

south = train.copy()
south["sales"] = south["sales"] + 4
panel = pd.concat([
    train.assign(store_id="north"),
    south.assign(store_id="south"),
], ignore_index=True)
nested_fit = wf.fit_nested(panel, group_col="store_id", n_jobs=1, min_group_size=8)
print(nested_fit.forecast(horizon=2))
print(prophet_reg(growth="linear", seasonality_mode="additive", n_changepoints=5))
```

## Extracting Components

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(8)
n = 24
train = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf_fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
model_fit = wf_fit.extract_fit_parsnip()
preprocessor = wf_fit.extract_preprocessor()
model_spec = wf_fit.extract_spec_parsnip()
engine = model_fit.extract_fit_engine()
print(preprocessor)
print(model_spec)
print(type(engine).__name__)
```

## Conformal Prediction

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(9)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
wf_fit = (
    workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(linear_reg())
    .fit(train)
    .evaluate(test, inplace=True)
)
preds = wf_fit.conformal_predict(test, alpha=0.05)
print(preds[[".pred", ".pred_lower", ".pred_upper"]])
outputs, coefs, stats = wf_fit.extract_fit_parsnip().extract_outputs(conformal_alpha=0.05)
print(list(outputs.columns))
```

Five methods are available on `conformal_predict`: `split`, `cv+`, `jackknife+`, `enbpi`, and `auto`.

See [conformal](conformal.md) for details.

## Model Interpretability

`explain` needs the optional `shap` package. The fence still finishes when that package is absent.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(10)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
wf_fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
try:
    shap_values = wf_fit.explain(test)
    print(shap_values.head())
    fig = wf_fit.explain_plot(test, plot_type="summary")
    print(type(fig).__name__)
except ImportError as exc:
    print(exc)
```

See [interpretability](interpretability.md) for details.

## Bayesian Models

Priors are strings parsed by `py_bayes.priors.parse_prior`, for example `"normal(0, 10)"`. The spec below is only built here, not fit (MCMC sampling is slow). The PyMC engines are an optional extra (`pip install -e ".[bayes]"`) and register as `linear_reg` engines only after `import py_bayes` (checked: before that import `set_engine("pymc")` builds a spec but `linear_reg` lists only `sklearn` and `statsmodels`). With the extra installed, `wf.fit(train)` then `predict(test, type="conf_int")` returns credible intervals.

```python
import py_bayes  # registers the PyMC engines (needs the [bayes] extra)
from py_parsnip import linear_reg
from py_workflows import workflow

spec = linear_reg().set_engine(
    "pymc",
    prior_intercept="normal(0, 10)",
    prior_coefs="normal(0, 5)",
    prior_sigma="half_cauchy(5)",
)
wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
print(wf.spec)
```

See [bayesian](bayesian.md) for details.

## Best Practices

1. Use workflows so train and test share one preprocessing path
2. Chain methods so the pipeline reads from top to bottom
3. Extract the fitted parsnip model when you need engine diagnostics
4. Use a nested fit when groups do not share one pattern
5. Add intervals with `conformal_predict`
6. Explain predictions with SHAP when that extra is installed
7. Pass `n_jobs=-1` when a large resample should use every core
8. Keep a supervised recipe inside the workflow so each resample prepares it on that fold's analysis rows

## See Also

* [workflows](../api/workflows.md) - Complete API reference
* [recipes](recipes.md) - Preprocessing with recipes
* [conformal](conformal.md) - Conformal prediction intervals
* [bayesian](bayesian.md) - Bayesian modeling
* [interpretability](interpretability.md) - Model explanations
* [panel models](../examples/panel_models.md) - Panel modeling examples
