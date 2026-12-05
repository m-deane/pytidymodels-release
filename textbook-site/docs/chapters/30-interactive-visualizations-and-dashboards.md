# Chapter 82: Interactive Visualizations and Dashboards

## Learning Objectives

- Create publication-quality interactive plots with Plotly via py-visualize
- Diagnose model residuals with four-panel diagnostics, ACF, and PACF plots
- Compare multiple models visually using bar, heatmap, and radar charts
- Decompose time series into trend, seasonal, and residual components
- Build interactive dashboards with Dash for stakeholder exploration
- Customize themes and styling across all visualizations

## Introduction

A model is only as useful as the story its outputs tell. Raw metric tables can confirm that one model outperforms another, but a well-designed visualization reveals *why* --- exposing residual patterns, forecast drift, or feature correlations that numbers alone obscure. The **py-visualize** package provides a complete suite of Plotly-based interactive plotting functions that integrate directly with py-tidymodels fitted objects. Every chart supports hover tooltips, zoom, pan, and export, and every function accepts a `theme` parameter for consistent styling across reports and presentations.

> **py-tidymodels Extra:** All plotting functions in py-visualize accept fitted py-tidymodels objects directly --- no manual data extraction is required. Pass a `WorkflowFit` or `NestedWorkflowFit` and the function handles the rest.

## 30.1 The Plotting API at a Glance

`py_visualize.__all__` exports 19 public names: 17 plotting functions plus `create_dashboard()`/`run_dashboard()` for the optional Dash system (Section 30.11). This chapter demonstrates 15 of the 17 plotting functions in depth; the remaining two, `plot_panel_eda()` and `plot_panel_acf()`, get their own worked treatment in Chapter 157 alongside the closely related `plot_series_with_events()` below --- all three take the same long-format panel `DataFrame` (`date_col`/`value_col`/`group_col`-style arguments) as input, and `plot_series_with_events()` lives in the same `py_visualize.panel` module as the other two.

| Function | Purpose |
|----------|---------|
| `plot_forecast()` | Actual vs fitted/forecast for a single workflow |
| `plot_forecast_multi()` | Overlay multiple models on one chart |
| `plot_residuals()` | Four-panel residual diagnostics |
| `plot_acf()` | Autocorrelation function bar chart |
| `plot_pacf()` | Partial autocorrelation function bar chart |
| `plot_quantile_scatter()` | Scatter plot stratified by response-quantile group |
| `plot_model_comparison()` | Bar, heatmap, or radar comparison of metrics |
| `plot_tune_results()` | Hyperparameter tuning visualizations |
| `plot_decomposition()` | STL or classical seasonal decomposition |
| `plot_forecast_components()` | Model-native components (fitted, residuals) |
| `plot_correlation()` | Correlation matrix heatmap |
| `plot_correlation_pairs()` | Top correlated feature pairs |
| `plot_lag_coverage()` | Non-missing coverage per lagged/rolling engineered feature |
| `plot_series_with_events()` | Single series with holiday/event markers overlaid |
| `plot_cv_splits()` | Faceted train/test view of a `py_rsample` CV fold structure |

```mermaid
flowchart TD
    Q["What do you want to check?"] --> A["Raw data and features"]
    Q --> B["One fitted model"]
    Q --> C["Several models"]
    Q --> D["The CV or tuning set-up"]
    A --> A1["plot_correlation, plot_correlation_pairs"]
    A --> A2["plot_decomposition, plot_series_with_events"]
    A --> A3["plot_lag_coverage"]
    B --> B1["plot_forecast, plot_forecast_components"]
    B --> B2["plot_residuals, plot_quantile_scatter"]
    B --> B3["plot_acf, plot_pacf"]
    C --> C1["plot_forecast_multi, plot_model_comparison"]
    D --> D1["plot_cv_splits, plot_tune_results"]
```

All functions return a `plotly.graph_objects.Figure` that can be displayed inline in Jupyter, saved as HTML, or embedded in a Dash application.

![Residual Diagnostics Panel](../images/ch30_residual_diagnostics.png)

The four-panel residual diagnostic plot above illustrates one of py-visualize's core outputs: a histogram of residuals with a normal curve overlay, a Q-Q plot for normality assessment, a residuals-vs-fitted scatter for heteroscedasticity detection, and a residuals-over-time plot for autocorrelation detection.

| Function | Output |
|----------|--------|
| `plot_forecast()` | Time series with actuals, fitted, and forecast bands |
| `plot_residuals()` | 4-panel: histogram, Q-Q, fitted vs residuals, time series |
| `plot_acf()` | ACF/PACF bar charts with significance bands |
| `plot_comparison()` | Grouped bar chart of metrics across models |
| `plot_decomposition()` | Stacked: observed, trend, seasonal, residual |
| `plot_correlation()` | Heatmap matrix that marks cells above a threshold |
| `create_dashboard()` | Interactive Dash app with all panels |

```python
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals,
    plot_acf, plot_pacf, plot_model_comparison,
    plot_tune_results, plot_decomposition,
    plot_forecast_components, plot_correlation,
    plot_correlation_pairs,
)
```

## 30.2 Forecast Plots

### Single-Model Forecasts

The `plot_forecast()` function creates an interactive chart showing actuals as a continuous line, with fitted values split by train/test, and optional prediction interval shading.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_workflows.workflow import Workflow
from py_parsnip.models.arima_reg import arima_reg
from py_visualize import plot_forecast

# Build and fit a workflow
wf = Workflow().add_formula("sales ~ date").add_model(arima_reg())
fit = wf.fit(train_data).evaluate(test_data)

# Create the forecast plot
fig = plot_forecast(fit, prediction_intervals=True, theme="emerald_dark")
print(type(fig).__name__)
```

![Single-Model Forecast: Train, test, and forecast regions with prediction intervals](../images/ch30_code_forecast_single.png)

![Forecast Visualization: Train / Test / Forecast Regions](../images/ch30_forecast.png)

The forecast plot shows the complete model lifecycle: grey actuals during training (green region), dark actuals during testing (blue region) with blue predicted values, and red forecast projections with 95% confidence bands (red region). This single visualization communicates model fit quality, test accuracy, and future uncertainty to stakeholders.

The key parameters are:

- **`fit`**: A `WorkflowFit` or `NestedWorkflowFit`. For nested fits, all groups are plotted in a faceted layout.
- **`prediction_intervals`**: When `True`, shaded regions display conformal or model-native intervals if available.
- **`theme`**: One of `"emerald_dark"`, `"corporate"`, `"academic"`, `"minimal"`, or `"dark"`.

### Multi-Model Comparison

When you have fitted several models and want to compare their forecasts on the same axes, use `plot_forecast_multi()`:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_visualize import plot_forecast_multi

# Fit two models. Prophet is an optional extra; the forest is in the default install.
wf1 = Workflow().add_formula("sales ~ temperature").add_model(linear_reg())
wf2 = Workflow().add_formula("sales ~ temperature").add_model(rand_forest(trees=20))
fit1 = wf1.fit(train_data).evaluate(test_data)
fit2 = wf2.fit(train_data).evaluate(test_data)

# Pass a list of fits directly
fig = plot_forecast_multi(
    [fit1, fit2],
    model_names=["Linear Regression", "Prophet"],
    include_residuals=True,
    height=600,
)
print(type(fig).__name__)
```

![Multi-Model Forecast Comparison: Two models overlaid with residual subplot](../images/ch30_code_forecast_multi.png)

Alternatively, extract outputs manually and concatenate them into a single DataFrame with a `model` column:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

import pandas as pd

outputs1, _, _ = fit1.extract_outputs()
outputs2, _, _ = fit2.extract_outputs()
combined = pd.concat([outputs1, outputs2], ignore_index=True)

fig = plot_forecast_multi(
    combined,
    model_names={"linear_reg": "OLS", "prophet_reg": "Prophet"},
)
```

Setting `include_residuals=True` adds a subplot beneath the forecast chart showing residuals for each model, which is useful for spotting systematic bias.

> **py-tidymodels Extra:** `plot_forecast_multi()` accepts either a list of fitted objects or a pre-combined DataFrame --- the function detects the input type automatically.

## 30.3 Residual Diagnostics

### Four-Panel Diagnostics

The `plot_residuals()` function produces a 2x2 diagnostic grid covering the four standard residual checks:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_residuals

# All four diagnostics
fig = plot_residuals(fit, plot_type="all", height=600)
print(type(fig).__name__)
```

![Residual Diagnostics 4-Panel: Histogram, Q-Q, fitted vs residuals, residuals over time](../images/ch30_code_residuals_all.png)

The four panels are:

1. **Histogram** (`plot_type="hist"`): Tests normality of residuals. A bell-shaped distribution suggests the model captures systematic patterns well.
2. **Q-Q Plot** (`plot_type="qq"`): Points should fall along the diagonal if residuals are normally distributed. Heavy tails or curvature indicate non-normality.
3. **Fitted vs Residuals** (`plot_type="fitted"`): Checks for heteroscedasticity. A random scatter is ideal; a funnel shape suggests variance changes with the predicted value.
4. **Residuals vs Time** (`plot_type="time"`): Detects autocorrelation. Patterns or trends indicate the model misses temporal structure.

You can also generate any single panel by setting `plot_type` to one of `"hist"`, `"qq"`, `"fitted"`, or `"time"`.

### Choosing Which Split to Diagnose

`plot_residuals()` also takes a `split` parameter that controls which observations feed the four panels:

- **`split="train"`** (the default): in-sample residuals only. This is the classical diagnostic view --- did the model capture the systematic structure in the data it was fit on?
- **`split="test"`**: out-of-sample residuals only. This requires that `fit.evaluate(test_data)` was already called; the fit otherwise has no test-split outputs to draw from. Out-of-sample diagnostics are the more honest check for generalisation, since in-sample residuals can look deceptively clean even when the model overfits.
- **`split="all"`**: concatenates train and test residuals into one set of panels, useful for eyeballing the full residual distribution across the entire dataset in a single figure.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_workflows.workflow import Workflow
from py_parsnip.models.linear_reg import linear_reg
from py_visualize import plot_residuals

wf = Workflow().add_formula("sales ~ temperature").add_model(linear_reg())
fit = wf.fit(train_data)

# Pitfall: split="test" before evaluate() raises, it doesn't silently fall back
try:
    fig_test = plot_residuals(fit, split="test")
except ValueError as exc:
    print(f"{type(exc).__name__}: {exc}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: No test-split data found in fit outputs. Call fit.evaluate(test_data) before using split='test'.</div>

Calling `fit.evaluate(test_data)` first fixes it, and `split="test"` / `split="all"` both work as documented:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

fit = fit.evaluate(test_data)

fig_train = plot_residuals(fit, split="train", plot_type="hist")   # 48 in-sample points
fig_test = plot_residuals(fit, split="test", plot_type="hist")     # 10 out-of-sample points
fig_all = plot_residuals(fit, split="all", plot_type="hist")       # 58 points, both splits
```

On a 48-row train / 10-row test split, the three histogram panels' point counts confirm exactly this partition: 48, 10, and 58 residuals respectively --- `split="all"` is a strict concatenation with no re-sample or re-fit.

### ACF and PACF Plots

For time series models, autocorrelation and partial autocorrelation diagnostics are essential for evaluating whether residuals behave like white noise. py-visualize provides dedicated functions that display bar charts with 95% confidence bands.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_acf, plot_pacf

# Extract residuals from the fitted model
outputs, _, _ = fit.extract_outputs()
residuals = outputs["residuals"].dropna()

# ACF plot with 30 lags
fig_acf = plot_acf(residuals, max_lags=8, alpha=0.05)
print(type(fig_acf).__name__)
```

![ACF: Autocorrelation function with 95% confidence bands](../images/ch30_code_acf.png)

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

# PACF plot
fig_pacf = plot_pacf(residuals, max_lags=8, alpha=0.05)
print(type(fig_pacf).__name__)
```

![PACF: Partial autocorrelation function with 95% confidence bands](../images/ch30_code_pacf.png)

Both functions display:

- **Bars**: The correlation coefficient at each lag.
- **Dashed lines**: The +/-1.96/sqrt(n) white-noise significance bands. Bars exceeding these lines indicate statistically significant autocorrelation.
- **Error bars**: Individual lag confidence intervals from statsmodels.

> **py-tidymodels Extra:** Use `plot_acf()` and `plot_pacf()` together to determine ARIMA order selection. Significant ACF lags that cut off suggest an MA(q) term; significant PACF lags that cut off suggest an AR(p) term.

If `max_lags` is past what the sample can support, `plot_pacf` warns and draws the shorter series. On 36 observations, `max_lags=20` warns `Showing 17` and the bar trace has 18 values (lag 0 plus 17 correlations).

```python
import warnings
import numpy as np
from py_visualize import plot_pacf

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fig_short = plot_pacf(np.arange(36, dtype=float), max_lags=20)
print(len(fig_short.data[0].y))
print(caught[0].message)
```

```text
18
max_lags=20 does not fit 36 observations (partial correlations stop at 17). Showing 17.
```

## 30.4 Quantile-Stratified Scatter Plots

`plot_residuals(plot_type="fitted")` answers "is there heteroscedasticity, in general?" `plot_quantile_scatter()` answers a sharper question: "does the x-y relationship change *specifically* at the low or high end of the response distribution?" It bins `y_col` into `n_quantiles` groups with `pd.qcut`, then draws one colour-coded scatter trace per bin --- so instead of one undifferentiated cloud of points, you get a small legend of quantile bands you can click to isolate.

It accepts either a plain `DataFrame`, or a `WorkflowFit`/`ModelFit` directly (it calls `.extract_outputs()` for you and plots the resulting `outputs` table):

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_workflows.workflow import Workflow
from py_parsnip.models.linear_reg import linear_reg
from py_visualize import plot_quantile_scatter

# Synthetic data where variance grows with temperature (heteroscedastic)
wf = Workflow().add_formula("sales ~ temperature").add_model(linear_reg())
fit = wf.fit(train_data)

outputs, _, _ = fit.extract_outputs()
fig = plot_quantile_scatter(outputs, x_col="fitted", y_col="residuals", n_quantiles=4)
print("title:", fig.layout.title.text)
print("n_traces:", len(fig.data))
for trace in fig.data:
    print(f"  trace: {trace.name}  n_points: {len(trace.x)}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">title: fitted vs residuals by 4-Quantile Group
n_traces: 4
  trace: Q1 (0-25%)  n_points: 12
  trace: Q2 (25-50%)  n_points: 12
  trace: Q3 (50-75%)  n_points: 12
  trace: Q4 (75-100%)  n_points: 12</div>

Each quantile group is an even split of the 48-row training set (12 points apiece) coloured on a blue-to-red HSL ramp from `Q1` to the highest quantile, with the legend title set to `"<y_col> quantile"`. Clicking a legend entry isolates that band --- a fast way to confirm, for example, that the residual spread in the top quantile of fitted values is visibly wider than in the bottom quantile, which a single unstratified scatter plot would blur together.

Passing the fit directly works the same way and is the more common call pattern:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

fig = plot_quantile_scatter(fit, x_col="fitted", y_col="actuals", n_quantiles=3)
```

Key parameters:

- **`x_col` / `y_col`**: any two columns present in the resolved data --- typically a predictor or `fitted` on the x-axis, and `actuals` or `residuals` on the y-axis. `y_col` is also the column the quantile bins are computed from.
- **`n_quantiles`**: number of quantile groups (default `4` = quartiles).
- **`group_col`**: optional. Each observed value gets its own panel. Quantile cuts use the rows that remain. An unknown name raises `ValueError`.
- **`theme`** / **`title`**: same as every other py-visualize function.

**Pitfall --- `extract_outputs()` names the actuals column `"actuals"` (plural), not `"actual"`.** Passing `y_col="actual"` against a fit's `outputs` table raises `ValueError: y_col 'actual' not found in data. Available: ['actuals', 'fitted', 'forecast', 'residuals', 'split', 'model', 'model_group_name', 'group']` --- the error message lists the real column names, but it's an easy typo to make from muscle memory with other packages.

**`group_col` opens one panel per observed value.** Quantile cuts use the rows that remain in that panel. A missing group value is dropped. An unknown column raises `ValueError` and names the column.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
df["region"] = np.where(np.arange(n) < n // 2, "north", "south")
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

fig_no_group = plot_quantile_scatter(df, x_col="temperature", y_col="sales", n_quantiles=4)
fig_with_group = plot_quantile_scatter(
    df, x_col="temperature", y_col="sales", n_quantiles=4, group_col="region"
)
try:
    plot_quantile_scatter(
        df, x_col="temperature", y_col="sales", n_quantiles=4, group_col="does_not_exist"
    )
    bad_msg = "no error"
except ValueError as err:
    bad_msg = str(err).split(". Available")[0]
print([a.text for a in fig_with_group.layout.annotations][:2])
print(len(fig_no_group.data), "xaxis2" in fig_no_group.layout)
print(bad_msg)
```

```text
['north', 'south']
4 False
group_col 'does_not_exist' not found in data
```

The one-panel call still returns 4 traces and no second x axis. `group_col="region"` labels the panels `north` and `south`. Pass a real column when you want those panels.

## 30.5 Model Comparison Charts

When evaluating several candidate models, `plot_model_comparison()` provides three visualization styles:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_model_comparison

# Extract stats from multiple models
_, _, stats1 = fit1.extract_outputs()
_, _, stats2 = fit2.extract_outputs()

# Bar chart (default)
fig = plot_model_comparison(
    [stats1, stats2],
    model_names=["Linear Regression", "Random Forest"],
    metrics=["rmse", "mae", "r_squared"],
    split="test",
    plot_type="bar",
)
print(type(fig).__name__)
```

![Model Comparison Bar Chart: Grouped bars showing RMSE, MAE, R-squared per model](../images/ch30_code_model_comparison_bar.png)

The three `plot_type` options are:

![Model Comparison: 4 Models x 3 Metrics](../images/ch30_comparison_bars.png)

The grouped bar chart compares four models across three metrics (RMSE, MAE, MAPE). Each metric is a distinct color, making it easy to identify which model performs best on each criterion. XGBoost leads on all three metrics, while Linear Regression trails.

- **`"bar"`**: Grouped bar chart. Best for comparing 2-5 models on 2-4 metrics. Each model gets a color, each metric gets a group.
- **`"heatmap"`**: Color-coded matrix. Best for many models or many metrics where bars become cluttered.
- **`"radar"`**: Radar (spider) chart with normalized metrics. Best for comparing multi-dimensional performance profiles --- shows at a glance which model excels in which area.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

# Radar chart for multi-dimensional comparison
fig_radar = plot_model_comparison(
    [stats1, stats2, stats3],
    model_names=["OLS", "RF", "XGBoost"],
    metrics=["rmse", "mae", "mape", "r_squared"],
    plot_type="radar",
)
```

![Model Comparison Radar Chart: Multi-dimensional performance profiles for three models](../images/ch30_code_radar.png)

## 30.6 Seasonal Decomposition

### Data-Level Decomposition

The `plot_decomposition()` function performs and visualizes STL or classical seasonal decomposition, producing four vertically stacked subplots: observed, trend, seasonal, and residual.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_decomposition

fig = plot_decomposition(
    data=monthly_sales,
    value_col="sales",
    date_col="date",
    period=12,           # Monthly seasonality
    model="additive",    # or "multiplicative"
    method="stl",        # or "classical"
    height=800,
)
print(type(fig).__name__)
```

![Seasonal Decomposition: Four-panel STL showing observed, trend, seasonal, and residual](../images/ch30_code_decomposition.png)

The `period` parameter controls the seasonal cycle length. If omitted, it is auto-detected from the data frequency. The `method` parameter selects between STL (resistant to outliers) and classical decomposition.

![Seasonal Decomposition (STL)](../images/ch30_decomposition.png)

The four-panel stacked decomposition shows the original observed series, the extracted trend component (green), the seasonal pattern (blue), and the residuals (orange). The trend captures the long-term upward drift; the seasonal component reveals a repeating 30-period cycle; the residuals should appear as white noise if the decomposition is successful.

### Model-Level Components

For fitted models, `plot_forecast_components()` extracts model-native components. For ARIMA/SARIMAX models, this shows fitted values and residuals. For other models, it shows actual, fitted, and residual components.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_forecast_components

fig = plot_forecast_components(fit, height=700)
print(type(fig).__name__)
```

![Forecast Components: Three-panel showing actual vs fitted, fitted values, and residuals](../images/ch30_code_forecast_components.png)

## 30.7 Correlation Analysis

### Correlation Heatmap

The `plot_correlation()` function generates an interactive correlation matrix with optional hierarchical clustering and marked significance.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_correlation

fig = plot_correlation(
    data=train_data,
    columns=["temperature", "sales"],
    method="pearson",
    threshold=0.7,       # Bold annotations for |r| >= 0.7
    mask_upper=True,     # Show lower triangle only
    cluster=True,        # Reorder by hierarchical clustering
)
print(type(fig).__name__)
```

![Correlation Heatmap: Annotated lower-triangle matrix with cells above a threshold marked](../images/ch30_code_correlation_heatmap.png)

![Correlation Heatmap with Marked Thresholds](../images/ch30_correlation.png)

The annotated correlation heatmap displays Pearson correlations between features. Cells with |r| >= 0.7 are shown in bold, which marks strong relationships: sales-lag_1 (0.91), price-sales (0.82), and temperature-humidity (0.75). The lower-triangle layout avoids redundancy and the color scale spans from negative (blue) to positive (red) correlations.

Key parameters:

- **`method`**: `"pearson"`, `"spearman"`, or `"kendall"`.
- **`threshold`**: Highlights cells with absolute correlation above this value in bold.
- **`cluster`**: Reorders rows and columns using hierarchical clustering (requires scipy) to group correlated features together.

### Top Correlated Pairs

For a quick summary of the strongest relationships, `plot_correlation_pairs()` displays a horizontal bar chart of the top N most-correlated feature pairs:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_correlation_pairs

fig = plot_correlation_pairs(train_data, n_top=10, method="spearman")
print(type(fig).__name__)
```

![Top Correlated Pairs: Horizontal bar chart of the 10 strongest feature pair correlations](../images/ch30_code_correlation_pairs.png)

## 30.8 Feature Coverage, Event Annotations, and CV Fold Diagnostics

Three functions round out the plotting API by targeting the steps *before* and *around* model fitting rather than the fitted model itself: how much of an engineered feature is actually usable after lag/rolling warm-up, whether a series' spikes line up with known events, and what a cross-validation splitter's folds actually look like on the calendar.

### Lag/Rolling Warm-Up Coverage

Every lag, rolling-window, expanding-window, and EWM step in `py_recipes` leaves the first N rows of its output column as `NaN` --- the "warm-up" period the step needs before it can compute a value. `plot_lag_coverage()` visualizes exactly how much of each engineered column survives that warm-up, so you can see at a glance which features are going to cost you the most rows once you drop or impute the NaNs.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_recipes import recipe
from py_visualize import plot_lag_coverage

rec = (
    recipe(train_data, "sales ~ .")
    .step_lag(["sales"], lags=[1, 7, 14])
    .step_rolling(["sales"], window=7, stats=["mean"])
)
baked = rec.prep(train_data).bake(train_data)

fig = plot_lag_coverage(baked)          # plot_type="bar" (default)
print("baked columns:", list(baked.columns))
print("title:", fig.layout.title.text)
for col, label in zip(fig.data[0].y, fig.data[0].text):
    print(f"{col:22s}{label} coverage  ({int(baked[col].isna().sum())} NaN rows)")

fig_heatmap = plot_lag_coverage(baked, plot_type="heatmap")  # row-by-row missingness
```

On a 48-row synthetic series, `step_lag(lags=[1, 7, 14])` plus a 7-period rolling mean produces:

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">baked columns: ['date', 'temperature', 'sales', 'sales_lag_1', 'sales_lag_7', 'sales_lag_14', 'sales_rolling_7_mean']
title: Feature Coverage (48 rows)
sales_lag_14          70.8% coverage  (14 NaN rows)
sales_lag_7           85.4% coverage  (7 NaN rows)
sales_rolling_7_mean  85.4% coverage  (7 NaN rows)
sales_lag_1           97.9% coverage  (1 NaN rows)</div>

`plot_type="bar"` renders a horizontal bar per feature sorted by coverage; `plot_type="heatmap"` instead draws a features x row-index grid so you can see *where* the warm-up NaNs fall (always the first N rows, confirming the steps are leak-safe and causal rather than randomly missing). If `columns` is omitted, the function auto-detects "every numeric column that has at least one missing value" --- which means the original, non-lagged `sales` column (zero NaNs) is correctly excluded from the chart even though it's numeric.

> **py-tidymodels Extra:** Run `plot_lag_coverage()` right after `rec.prep(data).bake(data)` and before `step_naomit()` (or any row-dropping step) to decide how many lags/rolling windows you can actually afford --- a 14-row lag warm-up on a 48-row series already costs about 30 percent of the rows.

### Event/Holiday Overlays on a Single Series

`plot_series_with_events()` draws one series as a line and overlays a marker on every row where an event or holiday column is "truthy" (non-null, non-zero, non-empty). Each event column gets its own colour and legend entry, so several event types can be layered on one chart:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_series_with_events

df = df.copy()
df["holiday"] = False
df["promo"] = 0
df.loc[df.index[:3], "holiday"] = True
df.loc[df.index[3:8], "promo"] = 1
fig = plot_series_with_events(
    df, date_col="date", value_col="sales",
    event_columns=["holiday", "promo"],
)
print("n_traces:", len(fig.data))
for trace in fig.data:
    print(f"  trace: {trace.name}  n_points: {len(trace.x)}")
print("title:", fig.layout.title.text)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_traces: 3
  trace: sales  n_points: 48
  trace: holiday  n_points: 3
  trace: promo  n_points: 5
title: sales with Event Overlay</div>

On a 48-day synthetic sales series with 3 holiday rows and 5 promo rows, the function produces exactly 3 traces: the continuous `sales` line, plus one diamond-marker trace per event column, positioned at the dates flagged `True` in that column. This is the single-series complement to `plot_lag_coverage()` and `plot_panel_eda()`/`plot_panel_acf()` (Chapter 157): where those two summarize many series or many features at once, `plot_series_with_events()` zooms into one series to explain a specific spike or dip visually, without cross-referencing a separate events table by hand.

Key parameters:

- **`event_columns`**: a single column name or a list. Boolean columns count `True` as an event; numeric columns count any non-zero value; text columns (e.g. holiday names) count any non-empty string.
- **`marker_symbol`** / **`marker_size`**: defaults `"diamond"` / `12`, matching the "little diamonds" callout style used elsewhere in the ecosystem's docs.

### Visualizing CV Fold Structure

`plot_cv_splits()` takes the output of `py_rsample`'s `time_series_cv()` or `vfold_cv()` --- or any iterable of `RSplit` objects --- and renders one subplot per fold, colouring train rows and test rows differently. It is the general-purpose counterpart to `py_backtest.plot_vintage_cv_folds()` for splitters that have no as-of/vintage date.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_rsample import time_series_cv
from py_visualize import plot_cv_splits

cv = time_series_cv(train_data, date_column="date", initial="20 days",
                     assess="7 days", slice_limit=3)
fig = plot_cv_splits(cv, target_col="sales")
print("title:", fig.layout.title.text)
print("n_traces:", len(fig.data), "  (one Train + one Test trace per fold)")
print("subplot titles:")
for ann in fig.layout.annotations:
    print(" ", ann.text)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">title: Cross-Validation Fold Structure (3 folds)
n_traces: 6   (one Train + one Test trace per fold)
subplot titles:
  Slice001 — train=20, test=7
  Slice002 — train=27, test=7
  Slice003 — train=34, test=7</div>

Each fold gets its own subplot row, drawn as a line + markers series against calendar time, with a dashed vertical boundary line marking the first test-set date --- the training window growing 7 days per slice is immediately visible from the panel titles. When a datetime column is *not* available (for example, `vfold_cv()` on non-time-indexed tabular data), `plot_cv_splits()` falls back to the split's original row positions on the x-axis and draws unconnected markers instead of a connected line, since fold membership in k-fold CV need not be contiguous:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_rsample import vfold_cv

folds = vfold_cv(tabular_data, v=5)
fig = plot_cv_splits(folds, target_col="sales")   # markers only, no boundary line
```

![Two panels of train and test row positions per fold. time_series_cv shows three folds whose training window grows and whose test window always lies later. vfold_cv shows five folds whose test rows are scattered across the whole series.](../images/ch30_cv_fold_layout.png)

*Fold layout of time_series_cv and vfold_cv on a synthetic 140-day series, drawn from the RSplit indices (matplotlib, not plot_cv_splits).*

> **py-tidymodels Extra:** Pair `plot_cv_splits()` with the CV setup step in Chapter 18 --- calling it immediately after `time_series_cv()` and before `fit_resamples()`/`tune_grid()` catches misconfigured `initial=`/`assess=` windows (e.g. a test window that's too short, or folds that don't actually advance) before you spend compute fitting every fold.

## 30.9 Hyperparameter Tuning Visualization

The `plot_tune_results()` function visualizes how model performance varies across hyperparameter configurations. It auto-selects the chart type based on the number of tuned parameters:

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize import plot_tune_results

fig = plot_tune_results(
    tune_results,
    metric="rmse",
    plot_type="auto",    # Auto-selects based on parameter count
    show_best=3,         # Highlight top 3 configurations
)
print(type(fig).__name__)
```

![Tuning Results: Line chart of RMSE vs number of trees with top 3 configurations highlighted](../images/ch30_code_tune_results.png)

The `plot_type` options are:

| Type | When to Use |
|------|-------------|
| `"line"` | Single parameter --- shows metric vs parameter value |
| `"heatmap"` | Two parameters --- color-coded 2D grid |
| `"scatter"` | Two or more parameters --- scatter matrix |
| `"parallel"` | Three or more parameters --- parallel coordinates |
| `"auto"` | Automatically selects based on parameter count |

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

# Force parallel coordinates for a 4-parameter grid
fig = plot_tune_results(
    tune_results,
    metric="rmse",
    plot_type="parallel",
    show_best=5,
)
```

## 30.10 Themes and Customization

Every plotting function accepts a `theme` parameter. Five built-in themes are available:

| Theme | Description | Best For |
|-------|-------------|----------|
| `"emerald_dark"` | Dark green palette with high contrast | Dashboards, presentations |
| `"corporate"` | Professional blue palette on white | Business reports |
| `"academic"` | Clean, minimal styling | Publications, papers |
| `"minimal"` | Simple, distraction-free | Notebooks, exploration |
| `"dark"` | Dark background with bright colors | Dark-mode presentations |

These five names are `py_visualize` Plotly themes. The React studio header presets (Light, Dark, and BP) are a separate palette, documented in §30.12.

You can also apply themes to any Plotly figure directly:

```python
from py_visualize.themes import apply_theme, list_themes, get_theme_colors

# List available themes
for name, desc in list_themes().items():
    print(f"{name}: {desc}")

# Apply theme to an existing figure
import plotly.graph_objects as go

fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[4, 5, 6])])
fig = apply_theme(fig, "corporate")

# Apply with custom color overrides
fig = apply_theme(fig, "corporate", custom_colors={"primary": "#e74c3c"})

# Get theme color palette for manual use
colors = get_theme_colors("emerald_dark")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">corporate: Professional business reports
academic: Publication-ready styling
minimal: Clean, distraction-free design
dark: Dark background for presentations
emerald_dark: Dark emerald theme for dashboards
light: Dashboard light preset (slate paper, emerald accent)
bp: Neutral placeholder pending confirmation. Derived from the light preset. Not a brand palette.</div>

> **py-tidymodels Extra:** The theming system in `py_visualize/themes.py` is the function this chapter imports, and `py_story.visualizations.themes.apply_theme` is that same function. `py_visualize.dash.components.plots.apply_theme` only distinguishes `"light"` from every other string, and it has no `custom_colors` argument. On one three-point scatter, `apply_theme(fig, "corporate")` sets the paper to `#f8f9fa`. The dash helper sets the paper to `#1e293b` for `"corporate"`. Passing `custom_colors` to the dash helper raises `TypeError`.

```python
import plotly.graph_objects as go
from py_visualize.themes import apply_theme
from py_visualize.dash.components.plots import apply_theme as dash_apply

fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[4, 5, 6])])
print(apply_theme(fig, "corporate").layout.paper_bgcolor)
print(dash_apply(go.Figure(), "corporate").layout.paper_bgcolor)
```

```text
#f8f9fa
#1e293b
```

`plot_calibration(truth, quantile_preds, plot_type="reliability")` is exported from `py_visualize`. A reliability figure has a trace named `perfect` and a trace named `observed`. `py_signals` has its own `plot_calibration_curve` for signal reports. This one is the quantile-forecast figure.

```python
import numpy as np
import pandas as pd
from py_visualize import plot_calibration

truth = np.arange(1, 9, dtype=float)
preds = pd.DataFrame({
    ".pred_q10": truth - 1,
    ".pred_q50": truth,
    ".pred_q90": truth + 1,
})
print([t.name for t in plot_calibration(truth, preds, plot_type="reliability").data])
```

```text
['perfect', 'observed']
```

## 30.11 Interactive Dashboards

For interactive exploration beyond static charts, py-visualize includes a Dash-based dashboard system. The `create_dashboard()` function assembles a full Model Health Check Dashboard from the three-DataFrame output pattern.

### Creating a Dashboard

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

from py_visualize.dash import create_dashboard, run_dashboard

# Extract outputs from a WorkflowSet
outputs, coefficients, stats = wf_set_results.extract_outputs()

# Create the Dash application
app = create_dashboard(
    outputs=outputs,
    coefficients=coefficients,
    stats=stats,
    processed_data=baked_train_data,   # For feature exploration
    title="Sales Forecast Health Check",
)

# The snippet stops before serving. app.run_server(debug=True, port=8050) starts Dash.
print(type(app).__name__)
```

The one-call shortcut combines creation and serving:

```python
from py_visualize.dash import run_dashboard
import inspect
print("port" in inspect.signature(run_dashboard).parameters)
```

### Dashboard Components

The dashboard provides multiple tabs for different analysis perspectives:

- **EDA**: Exploratory data analysis plots for the input features.
- **Model Details**: Coefficient tables, residual diagnostics, and forecast components for individual models.
- **Model Comparison**: Side-by-side metric comparison across all models in the set, with traffic-light indicators for metric quality. Selecting two or more models also opens a prediction profiler: one What-If sweep per model on a shared factor.
- **Traffic Lights**: At-a-glance pass/fail indicators for key model health metrics.

### Processed Data Best Practice

When passing `processed_data`, use the baked (preprocessed) data rather than raw data for models that include normalization or scaling steps. Partial residual plots use this data to show feature-outcome relationships, and passing raw data when the model was trained on normalized data will produce misleading visualizations.

```python
# standalone setup so this block runs alone
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_visualize import (
    plot_forecast, plot_forecast_multi, plot_residuals, plot_acf, plot_pacf,
    plot_quantile_scatter, plot_model_comparison, plot_decomposition,
    plot_forecast_components, plot_correlation, plot_correlation_pairs,
    plot_series_with_events, plot_tune_results, plot_cv_splits, plot_lag_coverage,
)
from py_rsample import time_series_cv, vfold_cv
from py_recipes import recipe
rng = np.random.default_rng(2026)
n = 48
train_data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    "temperature": rng.normal(12, 3, n),
})
train_data["sales"] = 80 + train_data["temperature"] + rng.normal(0, 2, n)
test_data = train_data.iloc[-10:].copy()
df = train_data.copy()
monthly_sales = train_data.copy()
tabular_data = train_data.copy()
fit = workflow().add_formula("sales ~ temperature").add_model(linear_reg()).fit(train_data).evaluate(test_data)
fit1 = fit
fit2 = fit
outputs, coefficients, stats = fit.extract_outputs()
stats1 = stats
stats2 = stats
stats3 = stats
residuals = outputs["residuals"].dropna()
wf_set_results = fit
baked_train_data = train_data.copy()
class _TuneView:
    grid = None
    metrics = pd.DataFrame({"trees": [50, 100, 150], "rmse": [1.2, 0.9, 1.0]})
tune_results = _TuneView()

# A formula fit has no prepared recipe. Bake from a recipe workflow.
from py_visualize.dash import create_dashboard
from py_recipes import recipe
from py_parsnip import linear_reg
from py_workflows import workflow
rec = recipe(train_data, "sales ~ temperature")
rec.step_normalize(["temperature"])
fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train_data).evaluate(test_data)
outputs, coefficients, stats = fit.extract_outputs()
baked_data = fit.pre.bake(train_data)
app = create_dashboard(outputs, coefficients, stats, processed_data=baked_data)
print(type(app).__name__)
```

### Theme Switching

The dashboard supports light and dark themes via CSS variables and the `data-theme` attribute on the HTML root element. The header palette also offers named presets: Dark, Light, and BP (pending confirmation). BP is a neutral placeholder derived from the Light preset; the palette is pending confirmation. `py_visualize.themes` registers the same preset names (`dark`, `light`, `bp`) for Plotly figures. Chart colours follow the active preset.

## 30.12 React Tidymodels Studio

In addition to the Plotly/Dash system, py-tidymodels ships a full-stack **React + FastAPI Tidymodels Studio** in `react-dashboard/`. It provides a browser-based GUI for the entire modeling workflow, with no Python coding required for interactive exploration.

```bash
# Start the backend (FastAPI, port 8000)
cd react-dashboard/backend && uvicorn main:app --reload --port 8000

# Start the frontend (React + Vite, port 5173)
cd react-dashboard/frontend && npm run dev
# Open http://localhost:5173
```

### Workflow Builder

The studio walks through four stages:

1. **Data Upload**: drag-and-drop CSV; frequency auto-detected for Fourier defaults.
2. **Recipe Builder**: select feature-engineering steps from a searchable palette; each step exposes its parameters inline. **Feature-selection catalogue** filters that list by step, role, or group and adds a selection step.
3. **Model Config**: 77 model types from `py_core.list_models()` (the same list `generatedCatalog.ts` joins into `modelDefinitions.ts`). 76 are selectable. `sarimax_reg` is marked deprecated. `chronos_reg` is a library spec the catalog does not list. Tunable parameters are flagged for optional cross-validation.
4. **Execute**: `POST /api/workflow/run`; status polling uses exponential back-off (1 s → 5 s max).

### Dashboard Tabs

After a run, the dashboard tabs are the ones in `DASHBOARD_TABS` (`navigationStore.ts`): Model Details, Model Comparison (the leaderboard lives here), Backtest, Explain, Tuning, Forecast, What-If, Optimise, Reconcile, Reports, Signals and Experiments. Data Exploration, Feature Selection and Recipes are their own sections.

The header palette is Light, Dark, and BP. BP is labeled “BP (pending confirmation)” in the preset list.

On Model Details, a coefficient that breaks a sign declared before the fit raises an alert: the expected sign was violated, and the fitted coefficient points the other way.

The Forecast station sends horizon (modeltime `h`) and, when a coverage is chosen, optional `conf_interval`.

What-If **Fold stability** runs `importance_over_resamples` on held-out resample windows and shows the mean, the SD and the mean rank. That is the same permutation-importance family as [Chapter 134](34-sensitivity-analysis.md), scored on assessment rows.

### Prediction profiler

Model Comparison draws a side-by-side prediction profiler once two or more models are selected (`CompareProfiler`). The curves come from `POST /api/whatif/profiler`.

### Data Exploration: Log-Scale and Facet-by-Group Controls

The Exploration section includes two chart controls next to the chart-type selector (added in Dashboard M3):

- **Lin Y / Log Y**: switches the Plotly y-axis between linear and logarithmic scale. Useful when a dominant group or large-magnitude series compresses all others into a flat line.
- **Facet**: renders each group as its own mini-plot in a three-column CSS grid. Comparing seasonal patterns across groups is much easier with separate y-axes than a single shared axis.

These controls are available for all chart types and take effect immediately without a page reload.

### Hierarchical Reconciliation Panel

The Reconcile station exposes hierarchical reconciliation through `/api/reconcile`:

- **Coherence check**: reports which series violate the hierarchy summing constraint and by how much.
- **Reconcile**: apply one method and inspect per-series base-vs-reconciled means and adjustment statistics.
- **Method comparison**: run the available methods in a single call and rank by RMSE improvement.

```python
# NestedWorkflowFit.reconcile takes these method objects, not a method string.
from py_reconcile import BottomUp, MinTrace, TopDown

print(type(MinTrace("ols")).__name__)
print(type(BottomUp()).__name__, type(TopDown()).__name__)
```

That is `NestedWorkflowFit.reconcile` with `MinTrace("ols")`, `BottomUp`, and `TopDown`; a `"mint_shrink"` string is not involved. The panel calls the same library path without writing Python.

### Architecture Notes

- State is managed by Zustand (`workflowStore.ts`, `resultsStore.ts`, `navigationStore.ts`); config is persisted to `localStorage`. Data fetching is a hand-rolled `fetch` wrapper. There is no TanStack Query.
- All heavy tabs are code-split via `React.lazy()` for fast initial load.
- In development, Vite proxies `/api` → `http://localhost:8000` automatically; no `.env.local` needed.
- For separate frontend/backend deployments set `VITE_API_URL=https://your-backend/api`.

## Summary

`py_visualize.__all__` exports 32 names: 29 `plot_*` functions, `chart_fact_sheet`, `create_dashboard` and `run_dashboard`. The Plotly and Dash helpers take a fitted py-tidymodels object. Forecast plots compare actuals against predictions with optional confidence intervals. Residual diagnostics expose normality violations, heteroscedasticity, and autocorrelation, with a `split` parameter to check in-sample, out-of-sample, or combined residuals. Quantile-stratified scatter plots isolate how an x-y relationship changes at the low or high end of the response distribution. ACF and PACF plots guide time series model order selection. Model comparison charts support bar, heatmap, and radar layouts. Decomposition plots reveal trend and seasonal structure. Correlation analysis identifies multicollinearity and feature relationships. Feature-coverage, event-overlay, and CV-fold-structure plots diagnose the data and resampling setup before and around model fitting. Tuning visualizations show how hyperparameters affect performance. Five built-in themes ensure consistent styling from notebook exploration through to stakeholder presentations, and the dashboard system enables interactive exploration without writing additional code. The React studio is the no-code builder. Its dashboard tabs are Model Details, Model Comparison (leaderboard included), Backtest, Explain, Tuning, Forecast, What-If, Optimise, Reconcile, Reports, Signals and Experiments. Data Exploration, Feature Selection and Recipes sit beside that tab list. A FastAPI server calls py-tidymodels for the run.

## Exercises

1. Fit three different models (linear regression, random forest, and an ARIMA model) to a time series dataset. Use `plot_forecast_multi()` to compare their forecasts on the same chart with `include_residuals=True`. Which model shows the least systematic bias in the residual subplot?

2. Generate ACF and PACF plots for the residuals of your best-performing time series model. Based on the significant lags, what ARIMA(p,d,q) order would you suggest? Refit with that order and check whether the significant lags disappear.

3. Create a correlation heatmap with `cluster=True` for a dataset with at least 10 numeric features. Identify clusters of highly correlated features (|r| > 0.7) and discuss which features might be redundant. Then use `plot_correlation_pairs()` to display the top 5 most correlated pairs.

4. Run a hyperparameter grid search on a random forest model tuning `trees` and `min_n`. Visualize the results with `plot_tune_results()` using both `plot_type="heatmap"` and `plot_type="scatter"`. Do the two visualizations point to the same optimal region?

5. Build a complete Model Health Check Dashboard for a WorkflowSet with three models. Include `processed_data` for the EDA tab. Experiment with switching between dark and light themes in the dashboard and discuss which is more effective for a presentation audience versus a data exploration session.
