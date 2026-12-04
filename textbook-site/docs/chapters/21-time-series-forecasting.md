# Chapter 21: Time Series Forecasting

![Part V opener: parallel time-series strands flowing into a branching hierarchy tree, with a night owl on a branch.](../images/art/art-part05-time-series-panels.jpg)

## Learning Objectives

- Understand the dual-path architecture for time series models in py-tidymodels
- Fit time series models using ARIMA, Prophet, exponential smoothing, and hybrid approaches
- Use time series cross-validation with `time_series_cv()`
- Generate multi-step forecasts with the `forecast()` method, including `h`, `conf_interval`, `alpha`, and `actual_data`
- Flag residual outliers with `detect_anomalies` and nowcast the current period with `predict_nowcast`
- Compose a direct multi-horizon forecast (`fit_direct_multi_horizon`) versus recursive `forecast(horizon=)`
- Combine time series models with feature engineering via recipes
- Fit nested time series models for panel forecasting

## The Dual-Path Architecture

py-tidymodels handles two fundamentally different kinds of models through a dual-path architecture:

### Standard Path (Tabular Models)

For models that take a feature matrix and target vector (linear regression, random forests, gradient boosting):

```
mold() -> fit() -> forge() -> predict()
```

The formula is parsed into a model matrix (predictors) and outcome vector. The model sees features as columns and makes predictions row by row.

### Raw Path (Time Series Models)

For models that take a time series directly and handle their own feature extraction (ARIMA, exponential smoothing, Prophet):

```
fit_raw() -> predict_raw()
```

These models receive the raw DataFrame including the datetime column. They internally manage lag structures, seasonal decomposition, and trend estimation.

The engine indicates which path to use via `hasattr(engine, "fit_raw")`. You do not need to choose --- the workflow dispatches automatically.

![Style A: standard mold / forge path for tabular specs versus raw-path fit_raw / predict_raw for ARIMA, Prophet, dynamic_reg. hasattr(engine, 'fit_raw') dispatches.](../images/style-a/sa_ch21_dual_path.png)

![Dual path: standard mold → fit(X, y) → forge → predict for tabular specs; raw-path fit_raw / predict_raw for ARIMA, Prophet, dynamic_reg. Dispatch is hasattr(engine, 'fit_raw'). SHAP is NotImplementedError on raw-path TS; use sensitivity(method='pfi').](../images/ch21_dual_path.png)

```mermaid
graph TD
    subgraph "Standard Path (Regression Models)"
        direction LR
        S1[mold<br/>Formula → Matrix] --> S2[fit<br/>X, y arrays] --> S3[forge<br/>Transform new] --> S4[predict<br/>Output .pred]
    end
    subgraph "Raw Path (Time Series Models)"
        direction LR
        R1[fit_raw<br/>Full DataFrame] --> R2[predict_raw<br/>Date-aware]
    end
    style S1 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style S2 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style R1 fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
    style R2 fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
```

## Time Series Models

py-tidymodels includes 25+ time series model specifications. Here are the most commonly used:

### ARIMA

The workhorse of time series forecasting. Captures autoregressive patterns, differencing for stationarity, and moving average components:

```python title="Auto-ARIMA spec — raw path, date column required"
from py_parsnip.models.arima_reg import arima_reg

# Auto-ARIMA: automatically selects p, d, q
spec = arima_reg()

# Manual specification
spec = arima_reg(
    non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,   # (p, d, q)
    seasonal_ar=1, seasonal_differences=1, seasonal_ma=1,               # (P, D, Q)
    seasonal_period=12,                                                 # m: monthly seasonality
)
```

ARIMA supports exogenous regressors (ARIMAX) when you include predictors in the formula:

```python
from py_workflows.workflow import workflow

wf = (
    workflow()
    .add_formula("sales ~ temperature + promotion")
    .add_model(arima_reg())
)
wf_fit = wf.fit(train_data)
```

### Prophet

Facebook's additive decomposition model, well-suited for data with strong seasonal effects and holidays:

```python
from py_parsnip.models.prophet_reg import prophet_reg

spec = prophet_reg(
    growth="linear",              # "linear" or "logistic"
    seasonality_yearly=True,
    seasonality_weekly=True,
    n_changepoints=25,
)
```

![Seasonal Decomposition (STL): A time series decomposed into four components. The observed data (top) is the sum of trend (smooth upward curve), seasonal (repeating annual and weekly cycles), and residual (random noise centered around zero). STL decomposition helps identify which patterns a model needs to capture.](../images/ch21_decomposition.png)

![ACF and PACF: Side-by-side autocorrelation and partial autocorrelation plots for an AR(2) process. The ACF shows slowly decaying correlation (geometric decline), while the PACF cuts off sharply after lag 2 --- the signature pattern of an AR(2) process. Blue dashed lines show the 95% confidence bands; bars exceeding these are statistically significant.](../images/ch21_acf_pacf.png)

### Exponential Smoothing

State space models for trend and seasonal patterns:

```python
from py_parsnip.models.exp_smoothing import exp_smoothing

spec = exp_smoothing(
    trend="additive",             # None, "additive", or "multiplicative"
    season="multiplicative",      # None, "additive", or "multiplicative"
    seasonal_period=12,
)
```

> **Important:** The `trend` and `season` parameters must be `None` or the strings `"additive"` / `"multiplicative"`. Never pass the string `"none"` --- use Python's `None` instead.

### TBATS, Theta, and Croston

Specialized models for specific patterns:

```python
from py_parsnip.models.tbats_reg import tbats_reg
from py_parsnip.models.theta_reg import theta_reg
from py_parsnip.models.croston_reg import croston_reg

# TBATS: complex seasonality (e.g., daily + weekly + yearly)
spec_tbats = tbats_reg(seasonal_period=[7, 365])

# Theta: simple decomposition, good benchmark
spec_theta = theta_reg()

# Croston: intermittent demand (many zeros)
spec_croston = croston_reg()
```

### Hybrid Models

Combine time series models with machine learning:

```python
from py_parsnip.models.arima_boost import arima_boost
from py_parsnip.models.prophet_boost import prophet_boost

# ARIMA residuals modeled by XGBoost
spec = arima_boost(trees=200, learn_rate=0.1)

# Prophet residuals modeled by XGBoost
spec = prophet_boost(trees=200, learn_rate=0.1)
```

Hybrid models first fit the time series component, then fit the ML model on the residuals. This captures both temporal patterns and feature-driven effects.

**Dates after recipes and row drops.** The residual-correction specs (`arima_boost`, `prophet_boost`, `ets_boost`, `stl_boost`) call `ensure_dates_for_fit` (`py_parsnip/utils/time_series_utils.py:268`). If a recipe removed the date column, the helper restores it from the original training frame. Row drops such as `step_naomit` can leave gaps in the training index. `arima_boost` then forecasts with an explicit datetime index, so statsmodels can extend the series (`py_parsnip/engines/hybrid_arima_boost.py`, `_forecast_kwargs` at line 27). When the prediction frame carries the date column, the ARIMA hybrid forecasts from those recovered dates rather than from a RangeIndex.

The same residual-correction stack continues beyond ARIMA/Prophet: `ets_boost`, `stl_boost`, `gam_boost`, `lm_boost`, and `lm_gam` (linear first, then a GAM; the inverse of `gam_boost`). Chapter 21 stops at the two worked hybrids. **Chapter 43** is the family walkthrough and decision table; the QuickStart [LM_GAM_GUIDE.md](../quickstart/LM_GAM_GUIDE.md) is the `lm_gam` operator manual. Do not confuse those *model-level* hybrids with `NestedWorkflowFit.fit_residuals()` (Chapter 38).

## Score a Baseline Before You Score a Model

A forecast error means little on its own: an RMSE of 2.8 might be excellent or useless depending on how hard the series is. Always score a seasonal-naive forecast (repeat the value from one season ago) on exactly the same holdout, and read every other model relative to it. `mase(truth, estimate, train=, m=)` bakes that comparison into one number: it divides your MAE by the in-sample MAE of a naive forecast with period `m`, so a MASE below 1.0 beats the naive benchmark.

The data below is WTI crude (`CL=F`) from the 24-ticker commodity futures file (daily, 2000-2024); the holdout is the last 20 trading days. Futures trade five days a week, so the seasonal period is `m=5`.

```python title="Seasonal-naive baseline next to naive and ARIMA on one holdout"
import pandas as pd
from py_parsnip import naive_reg, arima_reg
from py_workflows import workflow
from py_yardstick import mase, rmse

raw = pd.read_csv("_md/__data/all_commodities_futures_collection.csv", parse_dates=["date"])
wti = (raw[raw["ticker"] == "CL=F"][["date", "close"]]
       .sort_values("date").query("date >= '2022-01-01'").reset_index(drop=True))
train, test = wti.iloc[:-20], wti.iloc[-20:]

rows = []
def score(name, spec):
    fit = workflow().add_formula("close ~ date").add_model(spec).fit(train)
    pred = fit.predict(test)[".pred"].to_numpy()
    rows.append({"model": name,
                 "rmse": rmse(test["close"], pd.Series(pred)).iloc[0]["value"],
                 "mase": mase(test["close"], pd.Series(pred), train=train["close"], m=5).iloc[0]["value"]})

score("seasonal naive (m=5)", naive_reg(strategy="seasonal_naive", seasonal_period=5))
score("naive", naive_reg())
score("ARIMA(1,1,1)", arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1))
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">               model  rmse  mase
seasonal naive (m=5) 2.940 0.617
               naive 2.805 0.669
        ARIMA(1,1,1) 2.823 0.674</div>

The ARIMA row is not better than the naive row, and the seasonal-naive row has the lowest MASE. Twenty days is a short holdout, so treat the ranking as a warning rather than a verdict; the point is that without the first two rows the ARIMA number would have looked like a result. To test whether a gap between two forecasts is more than noise, use `py_yardstick.dm_test` (Diebold-Mariano); to check for systematic over- or under-forecasting use `py_yardstick.bias` and `py_yardstick.tracking_signal`.

## Time Series Cross-Validation

Standard k-fold CV is inappropriate for time series because it breaks temporal ordering. `time_series_cv()` creates rolling or expanding window splits:

```python
from py_rsample.time_series_cv import time_series_cv

cv = time_series_cv(
    data,
    date_column="date",
    initial="2 years",    # Training window
    assess="3 months",    # Test window
    skip="1 month",       # Gap between consecutive splits
    cumulative=True,      # Expanding window (vs. sliding)
)
```

Each fold respects temporal ordering: the training set always precedes the test set.

```mermaid
gantt
    title Time Series CV — Expanding Window
    dateFormat YYYY-MM
    section Fold 1
    Train :done, 2018-01, 2020-06
    Test  :active, 2020-07, 2020-12
    section Fold 2
    Train :done, 2018-01, 2020-12
    Test  :active, 2021-01, 2021-06
    section Fold 3
    Train :done, 2018-01, 2021-06
    Test  :active, 2021-07, 2021-12
```

### Cross-Validating Time Series Workflows

```python
from py_tune.tune import fit_resamples
from py_yardstick.metrics import metric_set, rmse, mae

wf = workflow().add_formula("sales ~ .").add_model(arima_reg())

results = fit_resamples(wf, cv, metrics=metric_set(rmse, mae))
print(results.collect_metrics())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        wflow_id  metric    mean     std   n
0  sales ~ ._arima    rmse  12.34    2.15   5
1  sales ~ ._arima     mae   9.87    1.63   5</div>

## Forecasting with `forecast()`

The `forecast()` method on `WorkflowFit` generates multi-step ahead predictions:

```python
wf_fit = wf.fit(train_data)

# 12-step ahead forecast
fcast = wf_fit.forecast(horizon=12)
print(fcast.columns.tolist())
# ['date', '.pred']
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', '.pred']</div>

For models with exogenous regressors, provide future predictor values:

```python
fcast = wf_fit.forecast(horizon=6, new_data=future_exog)
```

Add prediction intervals:

```python
fcast = wf_fit.forecast(horizon=12, conf_level=0.95)
print(fcast.columns.tolist())
# ['date', '.pred', '.pred_lower', '.pred_upper']
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', '.pred', '.pred_lower', '.pred_upper']</div>

`h` is an alias of `horizon`. `conf_interval` is an alias of `conf_level`: both are a coverage in (0, 1). `alpha` is the two-sided tail, so the coverage is `1 - alpha`, and it must agree with the other coverage arguments when more than one is set. When both `horizon` and `h` are omitted and `new_data` is given, the horizon is the row count of `new_data`. Intervals use conformal prediction when coverage is set. The columns are `date` and `.pred`, plus `.pred_lower` and `.pred_upper` when coverage is set.

```python
fcast = wf_fit.forecast(h=12, conf_interval=0.95)
```

Pass `actual_data` and the reference rows are labeled `.key` `"actual"` while the forecast rows are `.key` `"prediction"`; omit it and the result has no `.key` column.

![Time Series Forecast with Prediction Intervals](../images/ch21_forecast_plot.png)

## Feature Engineering for Time Series

Use recipes to create lag features, rolling statistics, and calendar features:

```python
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

rec = (
    recipe(data, "sales ~ temperature + promotion")
    .step_lag(["sales"], lags=[1, 7, 14])
    .step_rolling(["sales"], window=7, stats=["mean", "std"])
    .step_date(["date"])
    .step_fourier(["date"], period=365.25, K=3)
    .step_naomit()  # Remove rows with NaN from lag/rolling
)

wf = workflow().add_recipe(rec).add_model(boost_tree(trees=200))
wf_fit = wf.fit(train_data)
```

> **Data Leakage Note:** `step_rolling()` defaults to `closed='left'`, which excludes the current observation from the rolling window. `step_expanding()` defaults to `exclude_current=True`. These defaults prevent data leakage in time series feature engineering.

![Multi-Group Forecast: Four stores shown in a faceted layout, each with historical data (green), 30-day forecast (orange), and 95% prediction intervals (shaded). Each group has its own trend and seasonality. Prediction intervals widen with the forecast horizon, reflecting increasing uncertainty.](../images/ch21_multigroup.png)

## Nested Time Series Modeling

For panel data with multiple time series (e.g., sales by store), use `fit_nested()`:

```python
wf = workflow().add_formula("sales ~ temperature + promotion").add_model(arima_reg())

nested_fit = wf.fit_nested(data, group_col="store_id")

# Per-group forecasts
forecasts = nested_fit.forecast(horizon=12)
```

### Multi-Model Panel Comparison

```python
from py_workflowsets.workflowset import WorkflowSet

models = {
    "arima": arima_reg(),
    "prophet": prophet_reg(),
    "xgb": boost_tree(trees=200),
}

wf_set = WorkflowSet.from_cross(
    formulas=["sales ~ temperature + promotion"],
    models=models
)

nested_results = wf_set.fit_nested(data, group_col="store_id", n_jobs=-1)
ranked = nested_results.rank_results("rmse")
print(ranked)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank                     wflow_id  metric   mean    std
0     1  sales ~ temperature_prophet    rmse  10.23   2.14
1     2      sales ~ temperature_xgb    rmse  11.87   3.05
2     3    sales ~ temperature_arima    rmse  12.45   2.67</div>

## A Complete Time Series Workflow

```python
import pandas as pd
from py_workflows.workflow import workflow
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_boost import arima_boost
from py_workflowsets.workflowset import WorkflowSet
from py_rsample.initial_split import initial_time_split
from py_rsample.time_series_cv import time_series_cv
from py_tune.tune import fit_resamples
from py_yardstick.metrics import metric_set, rmse, mae, mape

# --- 1. Split data ---
split = initial_time_split(data, prop=0.8, date_column="date")
train = split.training()
test = split.testing()

# --- 2. Define models ---
models = {
    "arima": arima_reg(),
    "arima_boost": arima_boost(trees=200, learn_rate=0.1),
    "xgb": boost_tree(trees=200, learn_rate=0.1),
}

# --- 3. Time series CV ---
cv = time_series_cv(train, date_column="date", initial="2 years", assess="3 months")

# --- 4. Evaluate ---
wf_set = WorkflowSet.from_cross(formulas=["sales ~ temperature"], models=models)
results = wf_set.fit_resamples(cv, metrics=metric_set(rmse, mae, mape))
ranked = results.rank_results("rmse")
print(ranked)

# --- 5. Fit best model and forecast ---
best_wf = workflow().add_formula("sales ~ temperature").add_model(arima_boost(trees=200))
best_fit = best_wf.fit(train)

fcast = best_fit.forecast(horizon=12, conf_level=0.95)
print(fcast)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank                           wflow_id  metric   mean    std
0     1  sales ~ temperature_arima_boost    rmse   9.87   1.92
1     2            sales ~ temperature_xgb    rmse  11.23   2.45
2     3          sales ~ temperature_arima    rmse  12.56   2.81

         date    .pred  .pred_lower  .pred_upper
0  2024-01-01   245.30       218.42       272.18
1  2024-02-01   251.87       221.15       282.59
2  2024-03-01   268.45       234.02       302.88
3  2024-04-01   282.19       244.38       320.00
4  2024-05-01   295.63       254.12       337.14
5  2024-06-01   310.41       265.03       355.79
6  2024-07-01   318.72       269.58       367.86
7  2024-08-01   312.05       259.23       364.87
8  2024-09-01   298.67       242.34       355.00
9  2024-10-01   279.34       219.68       339.00
10 2024-11-01   262.18       199.45       324.91
11 2024-12-01   255.91       190.12       321.70</div>

> **py-tidymodels Extra:** The dual-path architecture is unique to py-tidymodels. R's modeltime package handles time series models differently, using a separate calibration step. py-tidymodels integrates time series models into the same workflow interface used by tabular models, with automatic path dispatch.

## Forecast operations: anomalies, nowcast, multi-horizon

`WorkflowFit.forecast(horizon=)` is the recursive h-step path taught above. Three **library / MCP** helpers sit beside it for operations work. Spatial Hub's Forecast station still calls `forecast(horizon=)` only --- there is no Studio button for these.

![Three library-only forecast ops: detect_anomalies(fit) flags residual MAD-z outliers; predict_nowcast(fit, new, as_of=) stamps FoldContext for the incomplete current period; fit_direct_multi_horizon + compose_direct_multi_horizon_forecast fit one model per lead.](../images/ch21_forecast_ops.png)

### Flag residual outliers --- `detect_anomalies`

`detect_anomalies(fit, n_sigmas=3.0, residual_col="residuals")` takes a **fitted** workflow or model that implements `extract_outputs()`; a raw Series will not do. It looks up `residual_col`; if that column is missing it falls back to `actuals - fitted`. Scale is MAD: `residual_z = (resid - median) / (1.4826 * MAD)`, and `anomaly` is `|z| > n_sigmas`. Recipe-level despiking remains `step_hampel`.

```python title="MAD-z anomalies from a fitted workflow"
from py_workflows import workflow, detect_anomalies
from py_parsnip.models.linear_reg import linear_reg

wf = workflow().add_formula("sales ~ temperature").add_model(linear_reg())
fit = wf.fit(train)

flagged = detect_anomalies(fit, n_sigmas=3.0)
print(flagged.loc[flagged["anomaly"], ["actuals", "fitted", "residuals", "residual_z", "anomaly"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    actuals  fitted  residuals  residual_z  anomaly
5     21.0     1.0       20.0        20.0     True</div>

The library has no in-process scheduler; run residual checks from your own cron (Chapter 48).

### Nowcast the incomplete current period --- `predict_nowcast`

A forecast starts *after* the last complete observation. A **nowcast** fills the period that is still open (this week, this month) using whatever features you already have for "today".

`predict_nowcast(fit, new_data, as_of=None)` calls `fit.predict(new_data)`. When `as_of=` is given it builds `FoldContext(as_of_date=...)` so fold-aware recipe steps see the as-of instant. If the fit does not accept `_fold_context`, it falls back to `fit.predict(new_data)`.

```python title="Nowcast the open period, then forecast ahead"
from py_workflows import predict_nowcast

current = pd.DataFrame({
    "date": [pd.Timestamp("2024-06-15")],
    "temperature": [22.4],
})
now = predict_nowcast(fit, current, as_of="2024-06-15")
print(now)

ahead = fit.forecast(horizon=8)
print(ahead.head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date  temperature  .pred
0 2024-06-15         22.4  268.1

        date    .pred
0 2024-07-01   271.4
1 2024-08-01   274.8
2 2024-09-01   278.0</div>

![Left: detect_anomalies marks residual spikes beyond ±3 MAD-z. Right: predict_nowcast fills the open period (as_of); forecast(horizon=) continues beyond the last complete observation.](../images/ch21_anomaly_nowcast.png)

### Direct multi-horizon --- one model per lead

`forecast(horizon=12)` is **recursive**: one fit, each step feeds the next. `fit_direct_multi_horizon` is the other contract --- a separate workflow per lead `h`, using `step_lead([outcome], leads=[h])` (parameter is `leads`, not `lags`) plus `step_naomit` so rows that cannot form the lead are dropped. Default model is `linear_reg()`; pass `model_spec=` to change it. Predictors default to every numeric column except `outcome` and `date_col`.

```python title="Fit one model per horizon, then stitch predictions"
from py_workflows import (
    fit_direct_multi_horizon,
    compose_direct_multi_horizon_forecast,
)
from py_parsnip.models.linear_reg import linear_reg

fits = fit_direct_multi_horizon(
    train,
    outcome="sales",
    horizons=[1, 3, 7],
    predictors=["temperature"],
    model_spec=linear_reg(),
    date_col="date",
)
print(sorted(fits))  # {1: WorkflowFit, 3: WorkflowFit, 7: WorkflowFit}

new = train.tail(2)[["date", "temperature"]]
direct = compose_direct_multi_horizon_forecast(fits, new, date_col="date")
print(direct)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">[1, 3, 7]
        date  .pred  horizon
0 2024-05-30  264.2        1
1 2024-05-31  265.1        1
2 2024-05-30  266.8        3
3 2024-05-31  267.4        3
4 2024-05-30  270.0        7
5 2024-05-31  271.2        7</div>

`compose_direct_multi_horizon_forecast` returns a long frame with `horizon`, `.pred`, and `date` when `date_col` is on `new_data`. Interval columns (`.pred_lower` / `.pred_upper`) are kept when the engine emits them.

![Recursive forecast(horizon=h) is one fit that iterates. Direct multi-horizon fits one workflow per lead via step_lead([y], leads=[h]) and stitches horizon + .pred.](../images/ch21_multi_horizon.png)

| Path | Helper | When |
|------|--------|------|
| Recursive | `WorkflowFit.forecast(horizon=h)` | One model, iterate own predictions |
| Direct | `fit_direct_multi_horizon` + `compose_direct_multi_horizon_forecast` | Separate model per lead; compare h=1 vs h=7 error |
| Nowcast | `predict_nowcast(fit, new, as_of=...)` | Incomplete *current* period |
| Anomalies | `detect_anomalies(fit, n_sigmas=3)` | Residual MAD-z on a **fit** |

Panel profiling and frequency changes sit next to these: `profile_panel(panel, date_col=, target_col=, group_col=)` from `py_visualize`; `detect_event_columns(data)` guesses boolean / 0-1 overlay columns (a constant `1.0` column can match --- check the list); `intermittent_recipe(outcome, date_col=, group_by=, hampel_window=7)` bundles `step_cumcount_sign` + `step_hampel(strategy="flag")` and is meant to pair with `croston_reg()`. `step_temporal_resample(date_column=, rule="W", agg="mean", group_by=)` aggregates onto a coarser pandas offset (Studio recipe palette: **Temporal Resample**).

## A forecast table

`forecast_table` holds several fitted models. `calibrate(new_data)` predicts that holdout and stores actuals, predictions, and residuals. The holdout needs a date column. `accuracy` scores the calibration. The default metrics are mae, mape, mase, smape, rmse, and rsq. `weighted_interval_score` is not one of them; that metric is [Chapter 9](09-judging-model-effectiveness.md#weighted-interval-score). See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import forecast_table, workflow

frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=8, freq="D"),
    "x": list(range(8)),
    "y": [2 * i + 1 for i in range(8)],
})
train, hold = frame.iloc[:6].copy(), frame.iloc[6:].copy()
line = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
table = forecast_table(line, line, descriptions=["line", "both"]).calibrate(hold)
scores = table.accuracy(metric_set=["mae", "rmse"])
print(scores.assign(mae=scores["mae"].round(6), rmse=scores["rmse"].round(6)).to_string(index=False))
```

Both rows report mae 0.0 and rmse 0.0 (the unrounded error is numerical noise on a noiseless line). The columns include `.model_id`, `.model_desc`, `.type`, `mae`, and `rmse`.

## Chronos-2, optional extra

`chronos_reg` is a raw-path Chronos-2 spec. The pip extra is `chronos` (`chronos-forecasting`). It is not part of `[all]`, and it is not in the dashboard catalog. `allow_download` defaults to `False`: a fit uses cached weights and raises `FileNotFoundError` when they are missing. Set `allow_download=True` only when a download is intended. Importing and constructing the spec does not import `chronos-forecasting` and does not download weights. This example stops before `fit`. The catalog note is [Chapter 36](36-the-model-catalog-in-depth.md#chronos-2-is-not-in-the-catalog).

<!-- wave-e-example -->
```python
from py_parsnip import chronos_reg

spec = chronos_reg(prediction_length=4)
print(spec.model_type, spec.engine, spec.args["allow_download"], spec.args["model_id"])
```

That prints `chronos_reg brulee_chronos False amazon/chronos-2`. Fitting this spec needs the `chronos` extra and cached weights (or `allow_download=True`). This page does not download them. In-sample `augment` on a fitted Chronos model leaves the training window missing when the fit stored no finite reconstruction; see [Chapter 6](06-fitting-models-with-parsnip.md#glance-and-augment).

## Testing for a break at an unknown date --- `sup_f_test`

A model fitted across a regime change averages two regimes and fits neither. `chow_test(y, X=None, break_index=)` tests a break at a date you name in advance. `py_recipes.sup_f_test(y, X=None, trim=0.15, n_boot=199, seed=0)` is the Quandt-Andrews test for one break at a date you do *not* know. It computes the Chow F at every candidate date in the central `1 - 2*trim` of the sample and keeps the largest. With `X=None` it regresses `y` on a constant, so it looks for a shift in the mean; pass `X` to test whether the coefficients of `y ~ X` change. Only numpy, scipy and statsmodels are needed, not `ruptures`.

The example uses the monthly NW Europe Brent cracking margin in `_md/__data/refinery_margins.csv` (one row per country and month, with the same margin on every row, so one row per date is kept).

```python
import pandas as pd
from py_recipes import sup_f_test

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
margins = rm.drop_duplicates("date").set_index("date").sort_index()
crack = margins["brent_cracking_nw_europe"]  # USD/bbl, one value per month

y = crack["2015":"2021"]
res = sup_f_test(y.to_numpy(), n_boot=199, seed=0)
print(len(y), {k: round(v, 3) for k, v in res.items()})
k = res["break_index"]
print("first month of regime 2:", y.index[k].date())
print("mean before:", round(y.iloc[:k].mean(), 2), "after:", round(y.iloc[k:].mean(), 2))
```

```text
84 {'statistic': 52.8, 'break_index': 59, 'trim': 0.15, 'p_value': 0.005}
first month of regime 2: 2019-12-01
mean before: 5.44 after: 2.13
```

The result is a dict. `statistic` is the largest F, `break_index` is the first row of the second regime, and `p_value` comes from a seeded residual bootstrap: `n_boot` series are rebuilt from the fitted values plus resampled residuals, and the p-value is (exceedances + 1) / (n_boot + 1). None of the 199 bootstrap maxima reached 52.8, so 0.005 is the smallest p-value 199 draws can give. The mean margin falls from 5.44 to 2.13 USD/bbl from December 2019.

The largest F needs this special p-value. Choosing the date with the largest F and then reading the ordinary Chow p-value at that date overstates the evidence, as a quieter stretch shows:

```python
from py_recipes import chow_test

quiet = crack["2016-01":"2019-11"]
sup = sup_f_test(quiet.to_numpy(), n_boot=199, seed=0)
naive = chow_test(quiet.to_numpy(), break_index=sup["break_index"])
print(len(quiet), "candidate:", quiet.index[sup["break_index"]].date())
print("sup-F:", round(sup["statistic"], 2), " Chow F at that date:", round(naive["statistic"], 2))
print("sup-F bootstrap p:", sup["p_value"], " Chow p at the same date:", round(naive["p_value"], 3))
```

```text
47 candidate: 2016-10-01
sup-F: 5.19  Chow F at that date: 5.19
sup-F bootstrap p: 0.16  Chow p at the same date: 0.028
```

Both tests use the same F of 5.19. The Chow p-value of 0.028 treats October 2016 as fixed in advance. The sup-F p-value of 0.16 allows for having searched 32 candidate dates (rows 8 to 39), and does not reject a stable mean.

```python
brent = margins.loc[y.index, "brent"].to_numpy()
reg = sup_f_test(y.to_numpy(), brent, n_boot=199, seed=0)
print("y ~ brent:", round(reg["statistic"], 2), reg["p_value"], y.index[reg["break_index"]].date())

fast = sup_f_test(y.to_numpy(), n_boot=0)
print("n_boot=0:", round(fast["statistic"], 2), fast["p_value"])

try:
    sup_f_test(y.to_numpy()[:5], brent[:5])
except ValueError as err:
    print("ValueError:", err)
```

```text
y ~ brent: 37.58 0.005 2020-05-01
n_boot=0: 52.8 nan
ValueError: series too short for this trim
```

Conditioning on the Brent price moves the estimated break to May 2020, still with the floor p-value. `n_boot=0` skips the bootstrap and returns `p_value` as NaN; `step_breakpoint_dummies(method="supf")` uses it this way, only to place a break. The series must leave at least one candidate date after trimming, with more rows than coefficients on each side, or `ValueError` is raised. The bootstrap resamples residuals independently, so strong autocorrelation in the residuals can make the p-value too small. `cusum_test(y, X)` is a stability test that does not assume one break.

> **Note:** Chapter 103 fits one `recursive_reg` model across many series with the `skforecast_multiseries` engine, and explains the causal one-step variance that `stoch_vol_reg` reports in-sample.

## Summary

Time series forecasting in py-tidymodels uses the same workflow interface as tabular modeling:

1. The **dual-path architecture** automatically dispatches to the correct fitting method
2. **25+ time series models** include ARIMA, Prophet, exponential smoothing, TBATS, Theta, Croston, and hybrid models
3. **`time_series_cv()`** creates temporally ordered cross-validation splits
4. **`forecast()`** generates multi-step ahead predictions with optional confidence intervals
5. **Recipes** create lag features, rolling statistics, and calendar features with built-in leakage prevention
6. **`fit_nested()`** handles panel time series with per-group models
7. **Forecast ops** (`detect_anomalies` on a *fit*, `predict_nowcast`, `fit_direct_multi_horizon` / `compose_direct_multi_horizon_forecast`) sit beside recursive `forecast(horizon=)` --- library / MCP only, not Studio buttons

## Exercises

1. **ARIMA vs. Prophet**: Fit both `arima_reg()` and `prophet_reg()` on a monthly time series with trend and seasonality. Compare RMSE on a held-out test period. Which handles the seasonal pattern better?

2. **Hybrid Models**: Fit `arima_reg()`, `boost_tree()`, and `arima_boost()` on the same data. Does the hybrid model outperform both individual components? Then try one non-ARIMA hybrid from Chapter 43 (`ets_boost` or `lm_gam`).

3. **Feature Engineering**: Create a recipe with `step_lag()`, `step_rolling()`, and `step_fourier()`. Pair it with `boost_tree()`. Compare against a raw `arima_reg()` on time series CV. Does feature engineering help the tree model compete with ARIMA?

4. **Forecast Horizons**: Generate forecasts at horizons of 1, 3, 6, and 12 months. Plot the MAPE against horizon. How does forecast accuracy degrade with longer horizons?

5. **Panel Forecasting**: Fit nested ARIMA models on a panel dataset with 5 groups. Compare per-group RMSE. Which groups are hardest to forecast? Do the per-group coefficient patterns explain the difficulty?

6. **Anomaly walkthrough**: Fit a workflow, call `detect_anomalies(fit, n_sigmas=3)`. Inject one residual spike (or use a known outlier day). Does the row's `residual_z` exceed 3? What happens if you pass a Series instead of a fit?

7. **Nowcast vs forecast**: Hold out the last incomplete week. Produce a nowcast with `predict_nowcast(fit, current, as_of=...)` and an 8-step `forecast(horizon=8)`. Which timestamp does each helper occupy?

8. **Direct vs recursive horizon**: Fit `fit_direct_multi_horizon(..., horizons=[1, 7])` and compare h=1 vs h=7 RMSE on a holdout against `forecast(horizon=7)`. Remember `step_lead` takes `leads=`, not `lags=`.
