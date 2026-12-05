# Chapter 37: The Forecasting Workflow: `predict`, `forecast`, Intervals, Exogenous Inputs and Rolling Origins

Chapter 35 introduced `forecast()`. This chapter runs the whole workflow on real series and records what the library does at each step, including where a feature is not available. The snippets are independent: each loads its own data and can be run alone from the repository root.

## Learning Objectives

- Separate `predict(new_data)` (score rows you already have) from `forecast(horizon=)` (generate future dates)
- Request intervals three ways and know which of them a raw-path model supports
- Forecast with exogenous regressors and read the error when their future values are missing
- Check interval coverage instead of trusting the nominal level
- Score a spec across several forecast origins with `time_series_cv` and `fit_resamples`
- Use the dashboard Forecast tab and know its limits

## `predict` and `forecast` are different questions

`predict(new_data)` returns one row per row you pass, indexed by date. `forecast(horizon=n)` builds the future dates itself from the training frequency. Both return `.pred`; `forecast` also carries a `date` column.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train, test = ap.iloc[:-12], ap.iloc[-12:]

spec = pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                    seasonal_differences=1, seasonal_ma=1, seasonal_period=12)
fit = workflow().add_formula("passengers ~ date").add_model(spec).fit(train)

print("predict  :", fit.predict(test).columns.tolist(), "rows", len(fit.predict(test)))
fc = fit.forecast(horizon=6)
print("forecast :", fc.columns.tolist())
print(fc.round(1).to_string(index=False))
```

```text
predict  : ['.pred'] rows 12
forecast : ['date', '.pred']
      date  .pred
1960-01-01  470.9
1960-02-01  491.1
1960-03-01  510.8
1960-04-01  528.8
1960-05-01  522.3
1960-06-01  518.7
```

The same series fitted through `ModelSpec.fit(data, formula)` returns a `ModelFit`. `forecast(horizon=)` is a `WorkflowFit` method, so build a workflow when you want it (Chapter 43 makes the same point).

## Horizon, coverage and the reference rows

`h` is an alias of `horizon`; `conf_level` and `conf_interval` are coverages in (0, 1); `alpha` is the two-sided tail. `actual_data` stacks reference rows ahead of the forecast and adds a `.key` column.

```python
import inspect
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train = ap.iloc[:-12]
spec = pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                    seasonal_differences=1, seasonal_ma=1, seasonal_period=12)
fit = workflow().add_formula("passengers ~ date").add_model(spec).fit(train)

print(inspect.signature(fit.forecast))
a = fit.forecast(h=3, conf_interval=0.9)
b = fit.forecast(horizon=3, alpha=0.1)
print("conf_interval=0.9 equals alpha=0.1:", a.equals(b))
print(fit.forecast(horizon=3, conf_level=0.9, actual_data=train.tail(2)).round(1).to_string(index=False))
```

```text
(horizon: int = None, new_data: pandas.core.frame.DataFrame = None, conf_level: float = None, actual_data: pandas.core.frame.DataFrame = None, conf_interval: float = None, alpha: float = None, h: int = None, conf_method: str = None, keep_data: bool = False, arrange_index: bool = False, conf_by_id: str = None) -> pandas.core.frame.DataFrame
conf_interval=0.9 equals alpha=0.1: True
      .key       date  passengers  .pred  .pred_lower  .pred_upper
    actual 1959-11-01       397.0  397.0          NaN          NaN
    actual 1959-12-01       442.0  442.0          NaN          NaN
prediction 1960-01-01         NaN  470.9        442.2        499.7
prediction 1960-02-01         NaN  491.1        462.4        519.8
prediction 1960-03-01         NaN  510.8        482.1        539.5
```

## Which interval does a model give you?

There are three routes, and they are not equally available.

1. **Native**: `forecast(..., conf_level=)` or `predict(type="conf_int")`. ARIMA and the other statsmodels state space engines supply their own.
2. **Conformal on a forecast**: `conf_method="conformal_split"`.
3. **`conformal_predict(new_data, alpha=)`** on a workflow fit.

```mermaid
flowchart TD
    A["Which model is fitted?"] -->|"raw path: arima_reg, exp_smoothing, ..."| B["forecast(conf_level=)<br/>native interval"]
    A -->|"recursive_reg"| C["point forecast only,<br/>no interval columns"]
    A -->|"standard path: tabular model"| D["conformal_predict(new_data, alpha=)"]
    B -->|"conformal_split or conformal_predict"| E["refused: NotImplementedError"]
```

For models on the raw path, routes 2 and 3 are refused.For models on the raw path, routes 2 and 3 are refused. The next block shows the refusals verbatim, and then shows `recursive_reg`, which returns a point forecast and no interval columns even when a coverage is requested.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train, test = ap.iloc[:-12], ap.iloc[-12:]
spec = pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                    seasonal_differences=1, seasonal_ma=1, seasonal_period=12)
fit = workflow().add_formula("passengers ~ date").add_model(spec).fit(train)

for label, call in [
    ("forecast conformal_split", lambda: fit.forecast(horizon=3, conf_level=0.9, conf_method="conformal_split")),
    ("conformal_predict       ", lambda: fit.conformal_predict(test, alpha=0.1)),
]:
    try:
        call()
    except NotImplementedError as exc:
        print(label, "->", str(exc))

print(fit.forecast(horizon=3, conf_level=0.9, conf_method="conformal_default").round(1).to_string(index=False))

rec = workflow().add_formula("passengers ~ date").add_model(
    pp.recursive_reg(pp.linear_reg(), lags=12)).fit(train)
print("recursive_reg columns with conf_level=0.9:", rec.forecast(horizon=3, conf_level=0.9).columns.tolist())
```

```text
forecast conformal_split -> Conformal prediction is not supported for time series models that use the raw prediction path (model_type='arima_reg'). Use predict(type='conf_int') for native prediction intervals instead.
conformal_predict        -> Conformal prediction is not supported for time series models that use the raw prediction path (model_type='arima_reg'). Use predict(type='conf_int') for native prediction intervals instead.
      date  .pred  .pred_lower  .pred_upper
1960-01-01  470.9        442.2        499.7
1960-02-01  491.1        462.4        519.8
1960-03-01  510.8        482.1        539.5
recursive_reg columns with conf_level=0.9: ['date', '.pred']
```

Chapter 35 says intervals "use conformal prediction when coverage is set". On the raw path that is not what this checkout does: the native interval is used, and the forced conformal route raises. Conformal is available for standard-path models. The block below fits a linear model of log passengers on a time index and month dummies (calendar features only, so no lagged value is needed for future rows), asks `conformal_predict` for a 90% interval, and then counts how many of the 12 holdout points fall inside it with `py_yardstick.interval_coverage`.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
from py_yardstick import interval_coverage

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
ap["t"] = np.arange(len(ap))
ap["log_pass"] = np.log(ap["passengers"])
for m in range(1, 12):
    ap[f"m{m}"] = (ap["date"].dt.month == m).astype(float)
train, test = ap.iloc[:-12], ap.iloc[-12:]

formula = "log_pass ~ t + " + " + ".join(f"m{m}" for m in range(1, 12))
fit = workflow().add_formula(formula).add_model(pp.linear_reg()).fit(train)
cp = fit.conformal_predict(test, alpha=0.1)
print(cp.columns.tolist())
print(cp[".conf_method"].iloc[0])
cov = interval_coverage(test["log_pass"].reset_index(drop=True),
                        cp[".pred_lower"].reset_index(drop=True),
                        cp[".pred_upper"].reset_index(drop=True))
print(cov)
```

```text
['date', '.pred', '.conf_method', '.pred_lower', '.pred_upper', '.conf_alpha', '.conf_coverage']
jackknife+
              metric  value
0  interval_coverage    0.5
```

A nominal 90% interval that covers the holdout at the rate shown above is not a calibrated one for this series and split. Twelve points cannot estimate coverage precisely, but a gap that large is a reason to check `interval_coverage` before you publish a band. Chapters 29 and 17 treat calibration properly.

The native interval is drawn below for the same SARIMA fit, at two coverage levels, against the 12 months that were held out.

![SARIMA forecast of the airline series for the last 12 months with a 50% and a 90% native interval; the actual series stays inside the 90% band for most of the horizon.](../images/ch133_forecast_interval_bands.png)

*Air passengers (monthly), SARIMA fitted on the first 132 months. The 90% band covers 11 of the 12 held-out points (92%), which one 12-point window cannot distinguish from 90%.*

## Exogenous regressors need future values

`arima_reg` accepts predictors on the right-hand side (ARIMAX). The forecast then needs those predictors for every future date. The data here is the `preem` file (monthly, 57 rows, April 2020 to December 2024).

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
train, test = pr.iloc[:-6], pr.iloc[-6:]
spec = pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0)
fit = workflow().add_formula("target ~ new_sweet_sr_margin + date").add_model(spec).fit(train)

try:
    fit.forecast(horizon=3)
except ValueError as exc:
    print("ValueError:", exc)

future = test[["date", "new_sweet_sr_margin"]]
print(fit.forecast(new_data=future, conf_level=0.9).round(1).to_string(index=False))
_, coefs, _ = fit.extract_outputs()
print(coefs[["variable", "coefficient", "p_value"]].round(3).to_string(index=False))
```

```text
ValueError: Exogenous variables ['new_sweet_sr_margin'] not found in new_data. Required: ['new_sweet_sr_margin']
      date  .pred  .pred_lower  .pred_upper
2024-07-01  128.8         65.7        191.8
2024-08-01  111.5         45.1        178.0
2024-09-01  100.0         33.2        166.8
2024-10-01   95.4         28.5        162.2
2024-11-01   98.2         31.3        165.0
2024-12-01  102.5         35.6        169.3
           variable  coefficient  p_value
          intercept       70.387    0.000
new_sweet_sr_margin        2.455    0.014
              ar.L1        0.333    0.052
             sigma2     1033.886    0.000
```

When `new_data` is given and no horizon is, the horizon is the row count of `new_data`. In production those future predictor values are themselves forecasts or scenarios; the interval above does not include their uncertainty. The dashboard handles this with an explicit scenario (see below).

## The three-frame output for time series

`evaluate(test_data)` adds test-split rows and metrics, and `extract_outputs()` returns the usual `(outputs, coefficients, stats)`.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train, test = ap.iloc[:-12], ap.iloc[-12:]
spec = pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                    seasonal_differences=1, seasonal_ma=1, seasonal_period=12)
fit = workflow().add_formula("passengers ~ date").add_model(spec).fit(train).evaluate(test)
outputs, coefs, stats = fit.extract_outputs()
print(outputs.columns.tolist())
print(outputs["split"].value_counts().to_dict())
print(stats[stats["metric"].isin(["rmse", "mae", "mape"])][["split", "metric", "value"]].round(2).to_string(index=False))
print(coefs[["variable", "coefficient", "std_error"]].round(3).to_string(index=False))
```

```text
['date', 'actuals', 'fitted', 'forecast', 'residuals', 'split', 'model', 'model_group_name', 'group']
{'train': 132, 'test': 12}
split metric      value
train   rmse  19.786158
train    mae  14.279462
train   mape   7.060442
 test   rmse  16.949782
 test    mae  14.731659
 test   mape   3.104644
 variable  coefficient  std_error
intercept        0.004      0.023
    ar.L1       -0.056      0.127
    ma.L1       -1.000    483.497
 ma.S.L12       -1.000   1683.055
   sigma2      191.499 341823.142
```

Read the coefficient table with care. The moving-average terms sit at the boundary (-1.0) with enormous standard errors, which is the usual sign of an over-differenced or non-invertible model rather than a precise estimate. The point forecasts are still usable; the standard errors are not. Chapter 38 returns to this.

## Rolling origins: `time_series_cv` and `fit_resamples`

One holdout is one draw. `time_series_cv` makes several origins; `fit_resamples` fits the workflow on each analysis set and scores the assessment set. With `initial=84` months, `assess=12` and no skip, the 144-month series gives the folds printed below.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
from py_rsample import time_series_cv
from py_tune import fit_resamples
from py_yardstick import metric_set, rmse, mae

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
cv = time_series_cv(ap, date_column="date", initial=84, assess=12, skip=0, cumulative=True)
print("folds:", len(cv))

specs = {
    "seasonal naive": pp.naive_reg(strategy="seasonal_naive", seasonal_period=12),
    "SARIMA": pp.arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
                           seasonal_differences=1, seasonal_ma=1, seasonal_period=12),
    "ETS (A, M)": pp.exp_smoothing(trend="additive", season="multiplicative", seasonal_period=12),
}
frames = []
for name, spec in specs.items():
    wf = workflow().add_formula("passengers ~ date").add_model(spec)
    res = fit_resamples(wf, cv, metrics=metric_set(rmse, mae)).collect_metrics()
    res["model"] = name
    frames.append(res)
allm = pd.concat(frames)
print(allm.pivot_table(index="model", columns="metric", values="value", aggfunc="mean").round(2))
print(allm[allm["metric"] == "rmse"].pivot_table(index="model", columns=".resample", values="value").round(1))
```

```text
folds: 5
metric            mae   rmse
model                       
ETS (A, M)      21.09  26.21
SARIMA          12.37  15.17
seasonal naive  33.92  39.96
.resample       Fold01  Fold02  Fold03  Fold04  Fold05
model                                                 
ETS (A, M)        19.0    24.9    31.0    32.1    24.1
SARIMA            14.8    12.3    13.0    18.7    16.9
seasonal naive    41.1    39.6    40.5    37.0    41.5
```

The pivot above averages over folds; the second table is the per-fold RMSE so you can see whether one origin drives the mean. On a growing series, later origins have larger levels and so larger absolute errors; compare MASE or WAPE across folds if the scale matters.

## When to use which entry point

| Need | Use | Limit |
|---|---|---|
| Score rows you already hold | `predict(new_data)` | You supply the dates and any predictors |
| Future dates from the training frequency | `forecast(horizon=)` | Exogenous models also need `new_data` |
| Interval on a raw-path model | `forecast(conf_level=)` / `predict(type="conf_int")` | Native interval only; `recursive_reg` returns none |
| Interval on a tabular model | `conformal_predict(...)` | Needs predictors known at the forecast dates |
| A trustworthy ranking | `time_series_cv` + `fit_resamples` | More fits; fold count depends on `initial`, `assess`, `skip` |

## Dashboard

The Forecast tab (`/dashboard/forecast`, `features/dashboard/ForecastTab.tsx`) projects a fitted run forward. It shares model and group pickers with What-If and Optimise and defaults to the run's best model. The panel offers a horizon (an integer 1 to 365 or a phrase such as "1 year"), an interval coverage of None, 80%, 90% or 95%, and an interval method (Auto, Split conformal, Conformal default), which map to the `/api/forecast/generate` request fields `horizon`, `conf_level` and `conf_method`. A model that needs future predictors shows a notice and a template CSV; the panel can also hold each predictor at its last value, labelled as a scenario. Results show a values table with Download CSV and Copy.

![Forecast tab: 12-month arima_reg forecast of the airline series with a values table.](../images/dash/dash_forecast_airpassengers_ets.png)

Limits seen while capturing this page, on this install and not tested further: a `dynamic_reg` run could not be forecast (the PyMC workflow could not be pickled, so the panel reports that no real forecast is available), and a time series run submitted with conformal intervals on failed to store its fitted object, so the capture above comes from a run with conformal off. The route reports `is_real` and `method` in its response so a naive fallback is never presented as a model forecast.

## Exercises

1. Hold the preem predictor at its last training value instead of using the true future values. How far do the six point forecasts move?
2. Repeat the rolling-origin comparison with `assess=6`. Does the ranking of the three models change?
3. Add `exp_smoothing` with `damping=True` and report its RMSE per fold next to the undamped one.
