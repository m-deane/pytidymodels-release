# Visualization Guide

The **py_visualize** module provides interactive Plotly-based visualizations for model analysis, diagnostics, and comparison. All plotting functions return Plotly figures. The examples below print `type(fig).__name__` instead of calling `fig.show()`, which needs a browser.

## Overview

py-tidymodels includes these main visualization functions:

- `plot_forecast` - Time series forecasting plots with actuals, fitted, and predictions
- `plot_forecast_multi` - Multi-model forecast comparison. The first argument is the outputs frame or a list of fits.
- `plot_residuals` - Diagnostic plots for model validation
- `plot_model_comparison` - Compare multiple models by metrics
- `plot_tune_results` - Visualize hyperparameter tuning results
- `plot_decomposition` - Seasonal decomposition (trend, seasonal, residual components)
- `plot_forecast_components` - Model-native components (actual, fitted, residuals)
- `plot_correlation` - Correlation heatmap
- `plot_correlation_pairs` - Pairwise correlation scatter plots
- `plot_acf` - Plotly ACF bar chart with 95% CI significance bands
- `plot_pacf` - Plotly PACF bar chart with 95% CI significance bands

All plots are **interactive** with Plotly's built-in features:

- Hover tooltips showing exact values
- Zoom and pan capabilities
- Toggle traces on/off by clicking legend items
- Export to PNG via the camera icon, when a frontend is attached
- Auto-scaling and responsive layouts

## Installation

The visualization module requires Plotly:

```bash
pip install plotly>=5.0.0
```

## Basic Usage Pattern

`plot_forecast(fit, prediction_intervals=True, title=None, height=500, width=None, show_legend=True, theme="emerald_dark")` takes the fit. There is no `date_column` argument. A `date` column on the training frame is used as the x-axis when `extract_outputs()` keeps it.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast, plot_residuals, plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.1 * x1 - 0.4 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "y": y}
)
train, test = data.iloc[:30], data.iloc[30:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit)
print(type(fig).__name__)
_, _, stats = fit.extract_outputs()
comparison = plot_model_comparison([stats], model_names=["Linear"], metrics=["rmse", "mae"], split="test")
print(type(comparison).__name__, type(plot_residuals(fit, plot_type="qq")).__name__)
```

----

## Forecast Visualization

### plot_forecast()

Create interactive time series plots showing actuals, fitted values, and forecasts with optional prediction intervals.

**Function Signature:**

```python
import inspect
from py_visualize import plot_forecast

print(inspect.signature(plot_forecast))
```

**Basic Example:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
temperature = rng.normal(18, 4, n)
sales = 20 + 0.8 * temperature + rng.normal(scale=1.5, size=n)
df = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "sales": sales,
        "temperature": temperature,
    }
)
train, test = df.iloc[:30], df.iloc[30:]
wf = workflow().add_formula("sales ~ temperature").add_model(linear_reg())
fit = wf.fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit, prediction_intervals=True, title="Sales Forecast")
print(type(fig).__name__)
```

**What the Plot Shows:**

- **Actuals**: one line across the training and test dates
- **Fitted (train)** and **fitted (test)**: in-sample and holdout predictions
- **Shaded regions**: prediction intervals when the outputs frame already has them

![Actuals vs fitted (blue) and forecast (orange) with 95% conformal interval bands](../_static/images/examples/forecast_viz_example.png)

**With Linear Regression:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(1)
n = 40
temperature = rng.normal(18, 4, n)
lag_7 = rng.normal(size=n)
sales = 20 + 0.5 * temperature + 0.4 * lag_7 + rng.normal(scale=1.0, size=n)
df = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "sales": sales,
        "temperature": temperature,
        "lag_7_sales": lag_7,
    }
)
train, test = df.iloc[:30], df.iloc[30:]
wf = workflow().add_formula("sales ~ temperature + lag_7_sales").add_model(linear_reg())
fit = wf.fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit, prediction_intervals=False, height=400)
print(type(fig).__name__)
```

**Panel/Grouped Models:**

For a nested fit, `plot_forecast()` draws a subplot per group when the outputs carry more than one group.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
rows = []
for store in ("A", "B"):
    x1 = rng.normal(size=16)
    sales = 5 + 0.8 * x1 + rng.normal(scale=0.3, size=16)
    for i in range(16):
        rows.append(
            {
                "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
                "store_id": store,
                "x1": float(x1[i]),
                "sales": float(sales[i]),
            }
        )
panel = pd.DataFrame(rows)
wf = workflow().add_formula("sales ~ x1").add_model(linear_reg())
nested_fit = wf.fit_nested(panel, group_col="store_id", min_group_size=8)
fig = plot_forecast(nested_fit, height=500)
print(type(fig).__name__)
```

**Customization:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
temperature = rng.normal(18, 4, n)
sales = 20 + 0.8 * temperature + rng.normal(scale=1.5, size=n)
df = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "sales": sales,
        "temperature": temperature,
    }
)
train, test = df.iloc[:30], df.iloc[30:]
fit = (
    workflow()
    .add_formula("sales ~ temperature")
    .add_model(linear_reg())
    .fit(train)
    .evaluate(test, inplace=True)
)
fig = plot_forecast(
    fit,
    prediction_intervals=True,
    title="Q1 Sales Forecast - Linear Model",
    height=500,
    width=800,
    show_legend=True,
)
fig.update_layout(font=dict(size=14), hovermode="x unified", template="plotly_white")
print(type(fig).__name__, fig.layout.title.text)
```

### plot_forecast_multi()

Compare forecasts from multiple models on the same plot. The first argument is named `outputs`: a combined outputs frame with a `model` column, or a list of fits. It is not `fits=`.

When two fits share the same model label, assign distinct `model` values before concatenating so each line is its own trace. `model_names` may be a list aligned with the unique labels, or a dict from label to display name.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast_multi
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
temperature = rng.normal(18, 4, n)
sales = 20 + 0.8 * temperature + rng.normal(scale=1.5, size=n)
df = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "sales": sales,
        "temperature": temperature,
    }
)
train, test = df.iloc[:30], df.iloc[30:]
fit_ols = (
    workflow()
    .add_formula("sales ~ temperature")
    .add_model(linear_reg())
    .fit(train)
    .evaluate(test, inplace=True)
)
fit_ridge = (
    workflow()
    .add_formula("sales ~ temperature")
    .add_model(linear_reg(penalty=0.5))
    .fit(train)
    .evaluate(test, inplace=True)
)
ols_out, _, _ = fit_ols.extract_outputs()
ridge_out, _, _ = fit_ridge.extract_outputs()
outputs = pd.concat(
    [ols_out.assign(model="ols"), ridge_out.assign(model="ridge")],
    ignore_index=True,
)
fig = plot_forecast_multi(
    outputs,
    model_names={"ols": "OLS", "ridge": "Ridge"},
    title="Model Comparison: Sales",
)
print(type(fig).__name__)
```

This overlays one forecast line per `model` value.

----

## Residual Diagnostics

### plot_residuals()

Create diagnostic plots to validate model assumptions.

**Function Signature:**

```python
import inspect
from py_visualize import plot_residuals

print(inspect.signature(plot_residuals))
```

`split` defaults to `"train"`. `"test"` needs a prior `evaluate()`. `"all"` stacks both.

**Plot Types:**

- `"all"` (default): 2×2 grid with all four diagnostic plots
- `"fitted"`: Residuals vs fitted values (homoscedasticity check)
- `"qq"`: Q-Q plot (normality check)
- `"time"`: Residuals vs time (autocorrelation check)
- `"hist"`: Histogram of residuals (distribution check)

**Complete Diagnostics (All Four Plots):**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 3 + 1.2 * x1 - 0.5 * x2 + rng.normal(scale=0.4, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "sales": sales}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("sales ~ x1 + x2").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = plot_residuals(fit, plot_type="all", height=600)
print(type(fig).__name__)
```

**What Each Plot Shows:**

1. **Residuals vs Fitted** (Top Left):

   - Check for **homoscedasticity** (constant variance)
   - Residuals should be randomly scattered around zero
   - A funnel shape indicates heteroscedasticity
   - A curve indicates the mean was not captured

2. **Q-Q Plot** (Top Right):

   - Check whether residuals are **normally distributed**
   - Points should follow the diagonal line
   - Deviations at the extremes indicate heavy tails

3. **Residuals vs Time** (Bottom Left):

   - Check for **temporal patterns**
   - A trend or a cycle means the model missed a time feature

4. **Histogram** (Bottom Right):

   - Visual check of the **residual distribution**

**Individual Diagnostic Plots:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 3 + 1.2 * x1 - 0.5 * x2 + rng.normal(scale=0.4, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "sales": sales}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("sales ~ x1 + x2").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig_qq = plot_residuals(fit, plot_type="qq", title="Normality Check")
fig_fitted = plot_residuals(fit, plot_type="fitted", height=400)
fig_time = plot_residuals(fit, plot_type="time")
print(type(fig_qq).__name__, type(fig_fitted).__name__, type(fig_time).__name__)
```

**Two specifications:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.0 + 1.4 * x1 - 0.9 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit_both = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
fit_one = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(data)
print(type(plot_residuals(fit_both, plot_type="fitted")).__name__)
print(type(plot_residuals(fit_one, plot_type="qq")).__name__)
```

The omitted `x2` leaves a pattern that the fitted-residual plot and the Q-Q plot can show. With 40 rows the picture is noisy; the call itself is the same one you use on a longer series.

**Common Issues Detected:**

- **Funnel shape in the fitted plot**: heteroscedasticity. A log transform of a positive outcome is one place to look.
- **Curved Q-Q plot**: the residuals are not normal.
- **Pattern in the time plot**: autocorrelation. Lags, or a time-series model, are the usual next step.
- **More than one peak in the histogram**: the sample may mix groups.

![2x2 grid of residual diagnostic plots — residuals vs fitted, Q-Q plot, residuals vs time, and histogram](../_static/images/examples/residuals_viz_example.png)

----

## Model Comparison

### plot_model_comparison()

Compare performance of multiple models across metrics. `stats_list` is a list of long stats frames from `extract_outputs()` (`metric`, `value`, `split`).

**Function Signature:**

```python
import inspect
from py_visualize import plot_model_comparison

print(inspect.signature(plot_model_comparison))
```

**Basic Comparison (Bar Chart):**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales})
train, test = df.iloc[:30], df.iloc[30:]
stats_list = []
model_names = []
for name, spec in (("OLS", linear_reg()), ("Ridge", linear_reg(penalty=0.3))):
    fit = workflow().add_formula("sales ~ x1 + x2").add_model(spec).fit(train).evaluate(test, inplace=True)
    _, _, stats = fit.extract_outputs()
    stats_list.append(stats)
    model_names.append(name)
fig = plot_model_comparison(
    stats_list,
    model_names=model_names,
    metrics=["rmse", "mae", "r_squared"],
    split="test",
    plot_type="bar",
    title="Model Performance Comparison",
)
print(type(fig).__name__)
```

**What the Plot Shows:**

- A grouped bar chart with one group per metric
- One colour per model
- Lower is better for RMSE and MAE. Higher is better for R².

![Grouped bar chart comparing RMSE, MAE, and R-squared across multiple models](../_static/images/examples/model_comparison_viz.png)

**Heatmap Comparison:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales})
train, test = df.iloc[:30], df.iloc[30:]
stats_list = []
model_names = []
for name, penalty in (("OLS", None), ("Ridge", 0.3)):
    spec = linear_reg() if penalty is None else linear_reg(penalty=penalty)
    fit = workflow().add_formula("sales ~ x1 + x2").add_model(spec).fit(train).evaluate(test, inplace=True)
    stats_list.append(fit.extract_outputs()[2])
    model_names.append(name)
fig = plot_model_comparison(
    stats_list,
    model_names=model_names,
    metrics=["rmse", "mae", "mape", "r_squared", "adj_r_squared"],
    plot_type="heatmap",
    height=400,
)
print(type(fig).__name__)
```

**Radar Chart (Normalized Metrics):**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales})
train, test = df.iloc[:30], df.iloc[30:]
stats_list = []
for penalty in (None, 0.1, 0.8):
    spec = linear_reg() if penalty is None else linear_reg(penalty=penalty)
    fit = workflow().add_formula("sales ~ x1 + x2").add_model(spec).fit(train).evaluate(test, inplace=True)
    stats_list.append(fit.extract_outputs()[2])
fig = plot_model_comparison(
    stats_list,
    model_names=["OLS", "Ridge 0.1", "Ridge 0.8"],
    metrics=["rmse", "mae", "mape", "r_squared"],
    plot_type="radar",
    title="Normalized Model Performance",
)
print(type(fig).__name__)
```

**Train vs Test Comparison:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales})
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("sales ~ x1 + x2").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
_, _, stats = fit.extract_outputs()
fig = plot_model_comparison(
    [stats],
    model_names=["OLS"],
    metrics=["rmse", "r_squared"],
    split="both",
    plot_type="bar",
)
print(type(fig).__name__)
```

`split="both"` keeps the train row and the test row, which is how a large train/test gap shows up.

**Custom Metric Selection:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
sales = 4 + 1.3 * x1 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"x1": x1, "sales": sales})
train, test = df.iloc[:30], df.iloc[30:]
stats_list = []
for name, penalty in (("OLS", None), ("Ridge", 0.4)):
    spec = linear_reg() if penalty is None else linear_reg(penalty=penalty)
    fit = workflow().add_formula("sales ~ x1").add_model(spec).fit(train).evaluate(test, inplace=True)
    stats_list.append(fit.extract_outputs()[2])
fig = plot_model_comparison(
    stats_list,
    model_names=["OLS", "Ridge"],
    metrics=["rmse", "mape"],
    split="test",
    height=400,
    width=700,
)
print(type(fig).__name__)
```

----

## Hyperparameter Tuning Visualization

### plot_tune_results()

Visualize how model performance varies with hyperparameter values. The examples tune `linear_reg(penalty=tune())`, which is a small grid.

**Function Signature:**

```python
import inspect
from py_visualize import plot_tune_results

print(inspect.signature(plot_tune_results))
```

**Plot Types:**

- `"auto"`: choose from the number of tuned parameters
- `"line"`: one parameter
- `"heatmap"`: two parameters
- `"parallel"`: several parameters on one chart
- `"scatter"`: pairwise scatter of the tuned parameters

**Single Parameter Tuning:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
train = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales}).iloc[:32]
wf = workflow().add_formula("sales ~ x1 + x2").add_model(linear_reg(penalty=tune()))
grid = grid_regular({"penalty": {"range": (0.01, 1.0)}}, levels=4)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
fig = plot_tune_results(
    results,
    metric="rmse",
    plot_type="line",
    title="RMSE vs Penalty",
    show_best=2,
)
print(type(fig).__name__)
```

**Two Parameter Tuning:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
train = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales}).iloc[:32]
wf = workflow().add_formula("sales ~ x1 + x2").add_model(
    linear_reg(penalty=tune(), mixture=tune())
)
grid = grid_regular(
    {"penalty": {"range": (0.01, 1.0)}, "mixture": {"range": (0.0, 1.0)}},
    levels=3,
)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
fig = plot_tune_results(results, metric="rmse", plot_type="heatmap", title="RMSE: Penalty vs Mixture")
print(type(fig).__name__)
```

The heatmap puts the first parameter on one axis, the second on the other, and the metric in the colour.

**Several parameters:**

`plot_type="parallel"` draws one vertical axis per tuned parameter. Two parameters are enough for the chart; a larger grid uses the same call.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
train = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales}).iloc[:32]
wf = workflow().add_formula("sales ~ x1 + x2").add_model(
    linear_reg(penalty=tune(), mixture=tune())
)
grid = grid_regular(
    {"penalty": {"range": (0.01, 1.0)}, "mixture": {"range": (0.0, 1.0)}},
    levels=3,
)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
fig = plot_tune_results(results, metric="rmse", plot_type="parallel", show_best=3, height=500)
print(type(fig).__name__)
```

**Scatter Matrix:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
train = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales}).iloc[:32]
wf = workflow().add_formula("sales ~ x1 + x2").add_model(
    linear_reg(penalty=tune(), mixture=tune())
)
grid = grid_regular(
    {"penalty": {"range": (0.01, 1.0)}, "mixture": {"range": (0.0, 1.0)}},
    levels=3,
)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
fig = plot_tune_results(results, metric="r_squared", plot_type="scatter", title="Parameter Relationships")
print(type(fig).__name__)
```

**Highlighting Best Configurations:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
sales = 4 + 1.3 * x1 - 0.6 * x2 + rng.normal(scale=0.5, size=n)
train = pd.DataFrame({"x1": x1, "x2": x2, "sales": sales}).iloc[:32]
wf = workflow().add_formula("sales ~ x1 + x2").add_model(linear_reg(penalty=tune()))
grid = grid_regular({"penalty": {"range": (0.01, 1.0)}}, levels=4)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
fig = plot_tune_results(results, metric="rmse", show_best=2, plot_type="auto")
print(type(fig).__name__)
```

![Line plot showing RMSE versus number of trees with the 2 best configurations highlighted](../_static/images/examples/tune_results_viz.png)

----

## Seasonal Decomposition

### plot_decomposition()

Decompose a series into trend, seasonal, and residual components. `date_column` is the date column on the frame you pass in. `period` is the seasonal length.

```python
import numpy as np
import pandas as pd
from py_visualize import plot_decomposition

rng = np.random.default_rng(0)
n = 40
season = np.sin(2 * np.pi * np.arange(n) / 7)
sales = np.linspace(10, 14, n) + season + rng.normal(scale=0.15, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "sales": sales}
)
fig = plot_decomposition(
    df,
    value_col="sales",
    date_column="date",
    period=7,
    method="stl",
    title="Sales Decomposition",
)
print(type(fig).__name__)
```

The figure stacks the original series, the trend, the seasonal component, and the remainder.

![Four-panel decomposition chart showing original series, trend, seasonal component, and residuals](../_static/images/examples/decomposition_viz.png)

----

## Saving and Exporting Plots

All plotting functions return Plotly figures.

**HTML (Interactive):**

```python
import os
import tempfile
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit)
path = os.path.join(tempfile.mkdtemp(), "forecast.html")
fig.write_html(path)
print(os.path.basename(path), os.path.getsize(path))
```

**Static Images:**

`write_image` needs kaleido. The snippet records the figure either way.

```python
import importlib.util
import os
import tempfile
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
data = pd.DataFrame({"x1": x1, "y": y})
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(data)
fig = plot_residuals(fit, plot_type="fitted")
if importlib.util.find_spec("kaleido") is None:
    print("kaleido is not installed; write_image needs it")
else:
    path = os.path.join(tempfile.mkdtemp(), "diagnostics.png")
    fig.write_image(path, width=800, height=500)
    print(os.path.basename(path), os.path.getsize(path))
print(type(fig).__name__)
```

**Notebook Display:**

`fig.show()` opens a frontend. This page prints the figure type so the example runs without one.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit)
print(type(fig).__name__)
```

----

## Advanced Customization

**Layout Customization:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit)
fig.update_layout(
    title="Sales Forecast",
    title_font_size=20,
    title_x=0.5,
    font=dict(family="Arial", size=12),
    hovermode="x unified",
    template="plotly_white",
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
print(fig.layout.title.text)
```

**Axis Customization:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
sales = 4 + x1 + rng.normal(scale=0.4, size=n)
df = pd.DataFrame({"x1": x1, "sales": sales})
train, test = df.iloc[:30], df.iloc[30:]
stats_list = []
for penalty in (None, 0.2, 0.8):
    spec = linear_reg() if penalty is None else linear_reg(penalty=penalty)
    fit = workflow().add_formula("sales ~ x1").add_model(spec).fit(train).evaluate(test, inplace=True)
    stats_list.append(fit.extract_outputs()[2])
fig = plot_model_comparison(stats_list, model_names=["A", "B", "C"], metrics=["rmse", "mae"], split="test")
fig.update_xaxes(title="Metric", title_font_size=14)
fig.update_yaxes(title="Value", title_font_size=14, gridcolor="lightgray")
print(type(fig).__name__)
```

**Color Schemes:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
sales = 3 + x1 + rng.normal(scale=0.3, size=n)
train = pd.DataFrame({"x1": x1, "sales": sales})
wf = workflow().add_formula("sales ~ x1").add_model(linear_reg(penalty=tune()))
grid = grid_regular({"penalty": {"range": (0.01, 1.0)}}, levels=4)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
fig = plot_tune_results(results, metric="rmse")
fig.update_traces(marker=dict(colorscale="Viridis"))
print(type(fig).__name__)
```

**Adding Annotations:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 10 + 0.5 * x1 + rng.normal(scale=0.4, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit)
fig.add_annotation(
    x="2020-01-15",
    y=float(df["y"].median()),
    text="Mid sample",
    showarrow=True,
    arrowhead=2,
)
fig.add_hline(y=float(df["y"].mean()), line_dash="dash", line_color="red", annotation_text="Mean")
print(type(fig).__name__)
```

**Combining Plots:**

```python
import numpy as np
import pandas as pd
from plotly.subplots import make_subplots
from py_parsnip import linear_reg
from py_visualize import plot_forecast, plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.3, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = make_subplots(rows=2, cols=1, subplot_titles=("Forecast", "Residuals"), vertical_spacing=0.15)
fig_forecast = plot_forecast(fit)
fig_residuals = plot_residuals(fit, plot_type="fitted")
for trace in fig_forecast.data:
    fig.add_trace(trace, row=1, col=1)
for trace in fig_residuals.data:
    fig.add_trace(trace, row=2, col=1)
fig.update_layout(height=700, showlegend=True)
print(type(fig).__name__, len(fig.data))
```

----

## Best Practices

**1. Check residuals after the fit:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.3, size=n)
df = pd.DataFrame({"x1": x1, "y": y})
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
print(type(plot_residuals(fit, plot_type="all")).__name__)
```

**2. Compare more than one specification:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_model_comparison
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2 + x1 - 0.5 * x2 + rng.normal(scale=0.3, size=n)
df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = df.iloc[:30], df.iloc[30:]
stats = []
for formula in ("y ~ x1", "y ~ x1 + x2"):
    fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
    stats.append(fit.extract_outputs()[2])
print(type(plot_model_comparison(stats, model_names=["x1 only", "both"], metrics=["rmse"], split="test")).__name__)
```

**3. Plot the tuning grid:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.3, size=n)
train = pd.DataFrame({"x1": x1, "y": y})
wf = workflow().add_formula("y ~ x1").add_model(linear_reg(penalty=tune()))
grid = grid_regular({"penalty": {"range": (0.01, 1.0)}}, levels=3)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
print(type(plot_tune_results(results, metric="rmse", show_best=2)).__name__)
```

**4. Save the figure:**

```python
import os
import tempfile
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
fig = plot_forecast(fit, title="Production Model")
path = os.path.join(tempfile.mkdtemp(), "forecast.html")
fig.write_html(path)
print(os.path.exists(path))
```

**5. Pick the plot from the question:**

- Forecasting: `plot_forecast(fit)`
- Diagnostics: `plot_residuals(fit, plot_type="all")`
- Model choice: `plot_model_comparison(stats_list, ...)`
- Tuning: `plot_tune_results(results, metric="rmse")`

----

## Troubleshooting

**Evaluate before you plot the holdout:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
print(type(plot_forecast(fit)).__name__)
```

**Use a metric name the tune result actually has:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_visualize import plot_tune_results
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 36
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.3, size=n)
train = pd.DataFrame({"x1": x1, "y": y})
wf = workflow().add_formula("y ~ x1").add_model(linear_reg(penalty=tune()))
grid = grid_regular({"penalty": {"range": (0.01, 1.0)}}, levels=3)
results = tune_grid(wf, resamples=vfold_cv(train, v=3, seed=0), grid=grid)
print(sorted(results.metrics["metric"].unique()))
print(type(plot_tune_results(results, metric="rmse")).__name__)
```

**A time plot uses the date column when the outputs have one:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(df)
outputs, _, _ = fit.extract_outputs()
print("date" in outputs.columns)
print(type(plot_residuals(fit, plot_type="time")).__name__)
```

**Skip interval shading when you only need the lines:**

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
y = 2 + x1 + rng.normal(scale=0.2, size=n)
df = pd.DataFrame(
    {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "y": y}
)
train, test = df.iloc[:30], df.iloc[30:]
fit = workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train).evaluate(test, inplace=True)
print(type(plot_forecast(fit, prediction_intervals=False)).__name__)
```

----

## React Dashboard

In addition to the Plotly-based programmatic visualizations above, py-tidymodels ships a full-stack **Tidymodels Studio** (`react-dashboard/` in the repo root) for interactive no-code exploration.

**Spatial Hub at** `/` **is the default shell** (local `http://localhost:5173/` and the production Space). Classic `/workflow/*`, `/classic`, and `/dashboard/*` are opt-in. Routes live under `/api` (not `/api/v1`). The backend default port is **8000**.

When the Hub Build config is valid, Mission Overview's **Run workflow** CTA executes immediately via the same `useRunExecution` / `POST /api/workflow/run` path as Build (no second config system). Incomplete config steers to the Build station.

### Starting the Dashboard

```bash
# Terminal 1 — FastAPI backend
cd react-dashboard/backend
source ../../py-tidymodels2/bin/activate
uvicorn main:app --reload --port 8000

# Terminal 2 — Vite frontend (Spatial Hub at http://localhost:5173/)
cd react-dashboard/frontend
npm run dev
```

### Hub stations (same feature tabs as Classic)

* **Data / Build** — Upload CSV, configure recipe + model, execute workflow
* **Models** — Forecast plot, residual diagnostics, coefficients table
* **Compare** — Side-by-side metric comparison, with the ranked Model
  Leaderboard (Pareto front, desirability) and the Backtest and Stacking
  sub-tabs
* **Tuning** — Grid / random / Bayes / racing / SA / genetic results
* **Forecast** — h-step `WorkflowFit.forecast(horizon=)`
* **What-If** — Interactive feature sliders with live prediction updates
* **Reconcile / Reports / Causal Studio / Monitoring** — Hierarchical
  coherence, `py_story`, CATE, residual snapshot

### What-If Analysis Tab

The What-If station lets you adjust individual feature values interactively and observe how the predicted output changes in real time. It connects to the `GET /api/whatif/features/{workflow_id}` endpoint, which computes feature ranges, medians, and distributions from training data.

**Group Context Selector**

For grouped or panel workflows (one model per group), the What-If tab provides a **Group Context** selector. Choosing a group filters the training-data statistics to that group, ensuring that slider defaults and valid ranges reflect the actual data for the selected segment rather than pooled statistics across all groups.

```text
┌─────────────────────────────────────────────────────────┐
│  Group Context   [ All groups (pooled) ▼ ]              │
│                                                         │
│  Feature ranges and slider defaults now reflect         │
│  the selected group's training data only.               │
└─────────────────────────────────────────────────────────┘
```

The selector syncs bidirectionally with the **global dashboard filter** (`groupFilter` in Zustand store) — changing the group in Model Details or Model Comparison updates the What-If context and vice versa.

**Technical notes:**

- The backend `GET /whatif/features/{workflow_id}?group_val=<group>` accepts an optional `group_val` query parameter.
- Group detection uses a three-tier fallback: known `group_column` attribute → object-column scan → unfiltered fallback (graceful degradation for non-grouped models).
- Predictions are debounced (300 ms) to avoid excessive API calls while dragging sliders.

### Global Filter System

All dashboard tabs (Model Details, Model Comparison, Tuning, What-If) share a persisted filter state:

- `selectedModels` — which model IDs to display
- `groupFilter` — active group(s) for grouped workflows
- `dateRange` — start/end date window
- `metricFilter` — which metrics to render

Changing any filter updates all tabs simultaneously, so Model Details and What-If always show the same group context.

### Security Notes (v1.0.2)

The backend default is port **8000** (`API_PREFIX=/api`). `/docs`, `/redoc`, and `/openapi.json` are suppressed when `DEBUG=False`. On a public bind, an API key is required for writes and for data/results reads; localhost stays open unless a key is set. See `docs/security/security-review-2026-05-26.md` for the pre-LAN checklist.

----

## API Reference

For complete API documentation, see:

- [visualize](../api/visualize.md) - Complete py_visualize API reference

## Examples

For more examples, see:

- [time series forecasting](../examples/time_series_forecasting.md) - Time series visualization examples
- [hyperparameter tuning](../examples/hyperparameter_tuning.md) - Tuning visualization examples
- [model stacking](../examples/model_stacking.md) - Multi-model comparison examples

!!! note "See also"

    - [Plotly Documentation](https://plotly.com/python/) - For advanced customization
    - [time series](time_series.md) - Time series modeling guide
    - [tuning](tuning.md) - Hyperparameter tuning guide
    - [workflows](workflows.md) - Workflow composition guide
