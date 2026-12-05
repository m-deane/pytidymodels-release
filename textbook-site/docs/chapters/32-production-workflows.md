# Chapter 81: Production Workflows

![Part VIII opener: a night-shift owl at a control console as model packages ride a conveyor to a shipping dock.](../images/art/art-part08-operating-the-stack.jpg)

## Learning Objectives

- Run one forecast through a full operating loop: retrain on a rolling origin, gate the retrain, compare champion and challenger, fall back, reconcile and diff
- Gate a retrain on a backtest against a seasonal-naive benchmark
- Judge a champion and a challenger on realised errors with `bias`, `tracking_signal` and `dm_test`
- Switch to seasonal naive when interval coverage fails, and compare split conformal with adaptive conformal (`method='aci'`)
- Reconcile forecasts to actuals as they land and diff successive forecasts with `WorkflowFit.forecast`

## Introduction

Picture the operations desk at a German gas utility. Every morning it nominates tomorrow's volume to the network operator. The nomination is a number the desk has to stand behind, so the model behind it is never "done": it is retrained, checked, challenged, and sometimes switched off in favour of something simpler.

This chapter runs that desk for one year, 2022, on the Germany series from the gas-demand panel (`european_gas_demand_weather_data.csv`) that Chapters 2, 3, 4, 5, 6, 8 and 9 introduced. One loop, five decisions:

1. Retrain on a rolling origin, on the last four years of daily history.
2. Gate each retrain on a backtest against a seasonal-naive benchmark (same weekday last week).
3. Compare the champion (a frozen model) with the challenger (the retrained one) on the errors that were actually realised.
4. Fall back to seasonal naive when the prediction interval stops covering.
5. Reconcile each forecast to the actual as it lands, and diff the forecast against the one issued the day before.

```mermaid
flowchart TD
    A["Month origin"] --> B["Retrain on the last 1,460 days"]
    B --> C{"Backtest gate: MAE at most 0.90 x seasonal naive?"}
    C -->|"pass"| D["Promote the retrain"]
    C -->|"fail"| E["Stay on the previous fit"]
    D --> F{"Last month's interval coverage at least 0.80?"}
    E --> F
    F -->|"yes"| G["Serve the model forecast"]
    F -->|"no"| H["Serve seasonal naive"]
    G --> I["Issue, reconcile to the actual, diff"]
    H --> I
```

The model is deliberately plain: a linear regression on temperature, heating degrees, wind, a weekend flag and demand one week earlier. The decisions around it, not its sophistication, are the subject. Every block below runs top to bottom in one session, and every printed number comes from that run.

> **What the data shows.** Germany's daily demand drifts upward across the sample (annual means in the table below rise from about 32,000 in 2013 to about 39,200 in 2023). There is no drop in 2022 in this series, so nothing in this chapter is a story about demand falling. The difficulties you will see are ordinary ones: a model that under-forecasts a rising level, and intervals that are too narrow in some seasons and too wide in others.

A note on weather: the desk would use a weather forecast for tomorrow. This panel holds observed temperature and wind, so we use those as a stand-in for a perfect forecast. Real weather error would widen every error figure below.

## 32.1 The desk's data and the benchmark

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

from py_workflows import workflow
from py_parsnip import linear_reg
from py_yardstick import bias, tracking_signal, dm_test, mae

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[(gas["country"] == "Germany") & (gas["date"] < "2024-01-01")].sort_values("date").reset_index(drop=True)

# Day-ahead features: weather, a heating-degree term, a weekend flag, and the
# demand one week earlier (the seasonal-naive forecast itself).
de["hdd"] = (15 - de["temperature"]).clip(lower=0)
de["weekend"] = (de["date"].dt.dayofweek >= 5).astype(int)
de["snaive"] = de["gas_demand"].shift(7)
de = de.dropna().reset_index(drop=True)

print(de["date"].min().date(), "to", de["date"].max().date(), "-", len(de), "days")
print(de.groupby(de["date"].dt.year)["gas_demand"].mean().round(0).to_string())
```

```text
2013-01-08 to 2023-12-31 - 4010 days
date
2013    32017.0
2014    32517.0
2015    33155.0
2016    34470.0
2017    34768.0
2018    34699.0
2019    36564.0
2020    36989.0
2021    37698.0
2022    38785.0
2023    39182.0
```

Seasonal naive here means "tomorrow looks like the same weekday last week" (`snaive`, the value seven days earlier). It is the number the desk could nominate with no model at all, and it sets the bar: a model that cannot beat it does not earn a place in production.

## 32.2 Retrain on a rolling origin

A rolling origin means each refit sees only the history that existed on that day. `retrain(origin)` takes the 1,460 days before `origin` and fits the workflow; nothing at or after the origin leaks in (Chapter 9 covers leakage in features, Chapter 18 the resampling schemes).

```python
FORMULA = "gas_demand ~ temperature + hdd + wind_speed + weekend + snaive"
PREDICTORS = ["date", "temperature", "hdd", "wind_speed", "weekend", "snaive"]
WINDOW = 1460  # four years of daily history

def retrain(origin):
    """Fit on the four years that end the day before `origin`."""
    train = de[de["date"] < origin].tail(WINDOW)
    return workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train), train

origins = pd.date_range("2022-01-01", periods=12, freq="MS")
fit, train = retrain(origins[0])
print("first training window:", train["date"].min().date(), "to", train["date"].max().date(), "-", len(train), "days")
```

```text
first training window: 2018-01-02 to 2021-12-31 - 1460 days
```

## 32.3 Gate the retrain with a backtest

A scheduled retrain is not automatically an improvement. Before a new fit can replace what is in service, it has to pass a backtest: refit without the most recent 90 days, score those 90 days, and compare with seasonal naive on the same days. The rule below demands the model's MAE be at most 90 percent of the benchmark's.

```python
def mae_of(truth, est):
    return float(np.mean(np.abs(np.asarray(est) - np.asarray(truth))))

def gate(origin, lookback=90, margin=0.90):
    """Backtest gate: refit without the last `lookback` days, score those days,
    and demand a clear win over the seasonal-naive benchmark."""
    train = de[de["date"] < origin].tail(WINDOW)
    early, recent = train.iloc[:-lookback], train.iloc[-lookback:]
    f = workflow().add_formula(FORMULA).add_model(linear_reg()).fit(early)
    pred = f.predict(recent)[".pred"].to_numpy()
    m, s = mae_of(recent["gas_demand"], pred), mae_of(recent["gas_demand"], recent["snaive"])
    return {"origin": origin.date(), "model_mae": round(m), "snaive_mae": round(s),
            "ratio": round(m / s, 3), "passes": m <= margin * s}

gate_table = pd.DataFrame([gate(o) for o in origins])
print(gate_table.to_string(index=False))
```

```text
    origin  model_mae  snaive_mae  ratio  passes
2022-01-01       6164        7518  0.820    True
2022-02-01       6581        8296  0.793    True
2022-03-01       7710        9705  0.794    True
2022-04-01       9588       11509  0.833    True
2022-05-01      12401       14768  0.840    True
2022-06-01      12144       14424  0.842    True
2022-07-01      10897       12756  0.854    True
2022-08-01       7269        8288  0.877    True
2022-09-01       4763        6107  0.780    True
2022-10-01       4285        4927  0.870    True
2022-11-01       4991        5111  0.977   False
2022-12-01       5988        6328  0.946   False
```

Ten of the twelve monthly retrains clear the bar comfortably, with ratios between 0.78 and 0.88. The November and December retrains do not (0.977 and 0.946): by autumn the model's edge over last week's number has all but gone. The gate holds both back, so the desk stays on the October fit instead of promoting a retrain that the evidence does not support.

## 32.4 Champion and challenger on realised errors

Now run the loop. The champion is the model frozen at 1 January 2022. The challenger is retrained every month when the gate passes, and otherwise stays at its last accepted fit. Each day's forecasts are logged next to the actual.

```python
# The loop: champion is frozen at the 1 January fit. The challenger is retrained
# every month, but only when the backtest gate passes; otherwise last month's
# challenger stays in service. Each month's forecasts are logged against actuals.
champ_fit, _ = retrain(origins[0])
chall_fit = champ_fit
log = []
for o, g in zip(origins, gate_table.to_dict("records")):
    if g["passes"]:
        chall_fit, _ = retrain(o)
    month = de[(de["date"] >= o) & (de["date"] < o + pd.offsets.MonthBegin(1))]
    log.append(pd.DataFrame({
        "date": month["date"].to_numpy(), "origin": o, "actual": month["gas_demand"].to_numpy(),
        "snaive": month["snaive"].to_numpy(),
        "champion": champ_fit.predict(month)[".pred"].to_numpy(),
        "challenger": chall_fit.predict(month)[".pred"].to_numpy(),
        "retrained": g["passes"]}))
log = pd.concat(log, ignore_index=True)
print(len(log), "days logged;", int(log.groupby("origin")["retrained"].first().sum()), "of 12 monthly retrains passed the gate")
```

```text
365 days logged; 10 of 12 monthly retrains passed the gate
```

With the actuals in, three yardstick functions do the judging. `bias` is the mean error (positive means over-forecasting). `tracking_signal` is the cumulative error measured in mean absolute deviations; values that stay beyond about plus or minus 4 mean the forecast is biased, which is more than noise. `dm_test` is the Diebold-Mariano test of whether one set of errors is reliably smaller than another.

```python
rows = []
for name in ["snaive", "champion", "challenger"]:
    e = log[name] - log["actual"]
    rows.append({"forecast": name, "mae": round(e.abs().mean()),
                 "bias": round(bias(log["actual"], log[name])["value"].iloc[0]),
                 "tracking_signal": round(tracking_signal(log["actual"], log[name])["value"].iloc[0], 1)})
print(pd.DataFrame(rows).to_string(index=False))

e_chall = (log["challenger"] - log["actual"]).to_numpy()
e_champ = (log["champion"] - log["actual"]).to_numpy()
print(dm_test(e_chall, e_champ, h=1, loss="squared").to_string(index=False))
```

```text
  forecast  mae  bias  tracking_signal
    snaive 9435   -11             -0.4
  champion 7931 -1263            -58.1
challenger 7965 -1112            -50.9
        metric         value
  dm_statistic      1.050393
       p_value      0.294234
             n    365.000000
             h      1.000000
mean_loss_diff 374472.429096
```

Read the table in two steps. Both models beat seasonal naive on MAE (about 7,900 against 9,400). But both under-forecast, and the tracking signals of -58 and -51 are far past the plus or minus 4 alarm line: the series climbs and a model fitted to the past runs low. Seasonal naive is nearly unbiased here (-11), which is why it is an uncomfortable benchmark to keep around. The Diebold-Mariano statistic of 1.05 (p = 0.29; positive means the first set of errors, the challenger's, is the larger) says the monthly retrains did not buy a reliably better forecast than the frozen champion; the challenger's MAE is a little higher. The sensible decision is therefore to keep the champion in service, and to treat the large bias as the thing to fix (a level or trend term, or a shorter window); another round of retraining will not fix it.

## 32.5 Fall back when interval coverage fails

The nomination also needs a range. `conformal_predict` wraps the fitted workflow with distribution-free intervals; here each month gets a 90 percent split-conformal interval calibrated on the 90 days before the origin, and is scored on the days that followed. Chapter 30 compares conformal with quantile models.

```python
# 90 percent split-conformal intervals for the challenger, calibrated each month
# on the 90 days before the origin, then scored against what actually happened.
cov_rows = []
chall_by_origin = {}
cur = champ_fit
for o, g in zip(origins, gate_table.to_dict("records")):
    if g["passes"]:
        cur = retrain(o)[0]
    chall_by_origin[o] = cur
for o in origins:
    month = de[(de["date"] >= o) & (de["date"] < o + pd.offsets.MonthBegin(1))]
    calib = de[de["date"] < o].tail(90)
    ci = chall_by_origin[o].conformal_predict(month, alpha=0.10, method="split",
                                              calibration_data=calib, n_jobs=1)
    inside = (month["gas_demand"].to_numpy() >= ci[".pred_lower"].to_numpy()) & \
             (month["gas_demand"].to_numpy() <= ci[".pred_upper"].to_numpy())
    cov_rows.append({"origin": o.date(), "coverage": round(inside.mean(), 3),
                     "mean_width": round((ci[".pred_upper"] - ci[".pred_lower"]).mean())})
cov = pd.DataFrame(cov_rows)
print(cov.to_string(index=False))
```

```text
    origin  coverage  mean_width
2022-01-01     0.903       29611
2022-02-01     0.750       29688
2022-03-01     0.677       31482
2022-04-01     0.733       37278
2022-05-01     0.968       54838
2022-06-01     1.000       50697
2022-07-01     1.000       50586
2022-08-01     1.000       34655
2022-09-01     0.833       18166
2022-10-01     0.677       17924
2022-11-01     0.767       20026
2022-12-01     0.645       22305
```

Nominal coverage is 90 percent and the monthly results swing from 0.645 to 1.000. Several months fall short (March 0.677, October 0.677, December 0.645), partly because a 90-day calibration window describes the previous season. The summer months reach 1.000 only because the intervals are about 50,000 wide, nearly twice the winter width: a desk would not call that good coverage either.

The fallback rule turns this into an action. If last month's realised coverage fell below 80 percent, serve seasonal naive for the coming month.

```python
# Fallback rule: if the previous month's realised coverage of the nominal 90 percent
# interval fell below 80 percent, serve seasonal naive for the coming month.
cov["prev_coverage"] = cov["coverage"].shift(1)
cov["serve"] = np.where(cov["prev_coverage"] < 0.80, "snaive", "challenger")
month_key = log["origin"].dt.date
served = np.where(month_key.map(dict(zip(cov["origin"], cov["serve"]))) == "snaive", log["snaive"], log["challenger"])
print(cov[["origin", "coverage", "prev_coverage", "serve"]].to_string(index=False))
print("MAE challenger only:", round(mae_of(log["actual"], log["challenger"])),
      "| with fallback:", round(mae_of(log["actual"], served)),
      "| seasonal naive:", round(mae_of(log["actual"], log["snaive"])))
```

```text
    origin  coverage  prev_coverage      serve
2022-01-01     0.903            NaN challenger
2022-02-01     0.750          0.903 challenger
2022-03-01     0.677          0.750     snaive
2022-04-01     0.733          0.677     snaive
2022-05-01     0.968          0.733     snaive
2022-06-01     1.000          0.968 challenger
2022-07-01     1.000          1.000 challenger
2022-08-01     1.000          1.000 challenger
2022-09-01     0.833          1.000 challenger
2022-10-01     0.677          0.833 challenger
2022-11-01     0.767          0.677     snaive
2022-12-01     0.645          0.767     snaive
MAE challenger only: 7965 | with fallback: 8886 | seasonal naive: 9435
```

The rule switches to seasonal naive in March, April, May, November and December. It costs accuracy over the year (MAE 8,886 against 7,965 for the challenger alone) while remaining better than seasonal naive on its own (9,435). That is the price of the rule, and whether it is worth paying depends on what a bad interval costs the desk. The rule is a circuit-breaker and searches for nothing; you set the threshold from the cost of a missed nomination.

![Left: bars of the model-to-seasonal-naive MAE ratio at each 2022 monthly origin, green for the ten origins that pass the 0.90 gate and red for November and December. Right: line of realised monthly coverage of the 90 percent conformal interval, falling below the 0.80 fallback line in several months.](../images/ch32_gate_and_coverage.png)

*Retrain-gate ratio and realised interval coverage by month, Germany daily gas demand, 2022 (the gate_table and cov frames printed above).*

### Adaptive conformal intervals

Fixed calibration windows lag the season. Adaptive conformal inference (ACI, `method='aci'`) instead nudges the miscoverage level after every observed outcome, so the intervals widen when recent days were missed and tighten when they were not. `gamma` is the step size, and `new_data` must contain the outcome in time order. Here it is run against the same frozen champion for the whole year, with two step sizes, next to the fixed split interval.

```python
# Does adaptive conformal inference (ACI) hold coverage better than a fixed split
# interval? Same frozen champion, same year; ACI sees each day's outcome after the fact.
year = de[de["date"].dt.year == 2022].reset_index(drop=True)
calib0 = de[de["date"] < "2022-01-01"].tail(90)
split_ci = champ_fit.conformal_predict(year, alpha=0.10, method="split", calibration_data=calib0, n_jobs=1)
aci_ci = champ_fit.conformal_predict(year, alpha=0.10, method="aci", gamma=0.01, n_jobs=1)
aci_slow = champ_fit.conformal_predict(year, alpha=0.10, method="aci", gamma=0.002, n_jobs=1)

def quarterly_coverage(ci):
    hit = (year["gas_demand"].to_numpy() >= ci[".pred_lower"].to_numpy()) & (year["gas_demand"].to_numpy() <= ci[".pred_upper"].to_numpy())
    return pd.Series(hit).groupby(year["date"].dt.quarter.to_numpy()).mean().round(3)

def width(ci):
    w = (ci[".pred_upper"] - ci[".pred_lower"]).replace([np.inf], np.nan)
    return w.groupby(year["date"].dt.quarter.to_numpy()).median().round(0)

cols = {"split": split_ci, "aci_g0.01": aci_ci, "aci_g0.002": aci_slow}
q = pd.DataFrame({k: quarterly_coverage(v) for k, v in cols.items()})
q.index = ["Q1", "Q2", "Q3", "Q4"]
print("coverage of the nominal 90 percent interval")
print(q.to_string())
print("median interval width")
print(pd.DataFrame({k: width(v) for k, v in cols.items()}).set_axis(q.index).to_string())
print("infinite intervals:", {k: int(np.isinf(v[".pred_upper"] - v[".pred_lower"]).sum()) for k, v in cols.items()})
```

```text
coverage of the nominal 90 percent interval
    split  aci_g0.01  aci_g0.002
Q1  0.767      0.856       0.844
Q2  0.747      0.901       0.824
Q3  1.000      1.000       1.000
Q4  0.902      0.880       0.935
median interval width
      split  aci_g0.01  aci_g0.002
Q1  29611.0    36774.0     34401.0
Q2  29611.0    49001.0     37280.0
Q3  29611.0    34192.0     36256.0
Q4  29611.0    28907.0     34942.0
infinite intervals: {'split': 0, 'aci_g0.01': 0, 'aci_g0.002': 0}
```

This is the table from our own run, and it tells a mixed story. ACI repairs the first half of the year, where the split interval gives 0.767 in Q1 and 0.747 in Q2: with `gamma=0.01` coverage rises to 0.856 and 0.901. The repair is bought with width in the quarter that needs it most (Q2: median width 49,001 against the split interval's 29,611). In Q3 the split interval already covers everything, and in Q4 the faster step size slips to 0.880 while the split interval holds 0.902. The smaller step size (`gamma=0.002`) adapts more slowly, so it lags in the first half (0.844 and 0.824) and then overshoots in Q4 (0.935). No interval became infinite in this run. The `gamma=0.01` run stays below the nominal 0.90 in Q1 and Q4, so treat ACI as a trade you test against your own history before you adopt it, since it is no assured upgrade.

## 32.6 Issue, reconcile, diff

`WorkflowFit.forecast(horizon=7, new_data=...)` produces the week-ahead path from a fitted workflow; `new_data` carries the predictors for the future days (here weather, taken as known). The desk issues a forecast every morning. The block below issues the 7-day forecast on 1 June, issues it again on 2 June from a model refit with one more day of actuals, and then reconciles both against what actually happened.

```python
# Reconciling and diffing: the 7-day forecast issued on 1 June, then reissued on
# 2 June after one more actual landed. Weather is taken as perfectly forecast.
def issue(day):
    f, _ = retrain(pd.Timestamp(day))
    ahead = de[de["date"] >= day].head(7)
    return f.forecast(horizon=7, new_data=ahead[PREDICTORS]).set_index("date")[".pred"]

v1, v2 = issue("2022-06-01"), issue("2022-06-02")
actual = de.set_index("date")["gas_demand"]
recon = pd.DataFrame({"v1_1jun": v1, "v2_2jun": v2}).dropna()
recon["revision"] = recon["v2_2jun"] - recon["v1_1jun"]
recon["actual"] = actual.reindex(recon.index)
recon["err_v1"] = recon["v1_1jun"] - recon["actual"]
recon["err_v2"] = recon["v2_2jun"] - recon["actual"]
print(recon.round(0).astype(int).to_string())
print("mean |revision|:", round(recon["revision"].abs().mean()), "| MAE v1:", round(recon["err_v1"].abs().mean()), "| MAE v2:", round(recon["err_v2"].abs().mean()))
```

```text
            v1_1jun  v2_2jun  revision  actual  err_v1  err_v2
date                                                          
2022-06-02    37564    37595        31   47001   -9437   -9406
2022-06-03    38931    38959        28   44061   -5130   -5102
2022-06-04    31102    31114        12   32196   -1093   -1082
2022-06-05    31877    31889        13   34175   -2298   -2285
2022-06-06    34444    34466        22   36043   -1599   -1577
2022-06-07    33532    33556        24   44138  -10606  -10582
mean |revision|: 22 | MAE v1: 5027 | MAE v2: 5006
```

Two different checks sit side by side. The revision column (v2 minus v1) is the diff between successive forecasts: it is tiny here (about 22 on a base near 37,000), so a one-day refit does not move the nomination, which is what you want from a stable pipeline. A large revision with no new information would be a warning sign about the training data or the code. The error columns are the reconciliation against actuals: both versions miss badly on 2 June, 3 June and 7 June (errors of -9,400, -5,100 and -10,600). The revision is too small to matter against an error that large, so the refit cannot be the thing to fix. Run the same reconciliation every day as actuals land, accumulate it, and feed the running `bias` and `tracking_signal` from Section 32.4 into an alert.

## 32.7 Recording the loop (not executed here)

`py_mlflow` is an optional extra and is not installed in the environment that built this chapter, so nothing below was run. Chapter 84 covers the registry. In the loop above, the natural places to log are: the gate result at each origin, the monthly coverage, and the running tracking signal. The monitoring helpers read those metrics back by window:

```python
# NOT EXECUTED: requires the optional py_mlflow package and a tracking server.
from py_mlflow.monitoring import monitor_model_performance

history = monitor_model_performance("gas-day-ahead", window="30d", metrics=["mae"])
```

## 32.8 Where the earlier production material went

This chapter used to be a tour of individual library features. They are unchanged, and they now live where the chapters teach them:

- Parallel fitting with `n_jobs`, including the worker cap on large nested fits: Chapters 18, 24 and 44.
- NaN targets and `drop_na_target`: Chapters 5 and 18.
- Generating formula and recipe grids for model search: Chapter 24.
- Leakage-safe lag and rolling features: Chapter 9.
- Conformal intervals, and how they compare with quantile regression: Chapters 8 and 30.
- Blueprints and saving fitted pipelines: Chapters 6, 8 and 84.

![n_jobs=-1 is fine below about 120 groups; fit_nested caps workers (default 4) with a UserWarning when the panel is huge.](../images/style-a/sa_ch32_njobs_cap.png)

## 32.9 Scoring the linear desk model in SQL

The nomination model in this chapter is a linear regression. Once it is fitted, `to_sql` writes one `SELECT` that applies the training centre and scale and the fitted coefficients. The same exporter also scores a poisson log GLM and a sklearn decision tree, and it can emit log, square-root, raw polynomial, interaction, mode-impute, pooled-level, and arithmetic mutate steps. `workflow_to_script` writes the Python that rebuilds the same workflow from the in-memory spec. Neither path serialises the recipe to JSON. There is no Spark backend.

```python
from py_workflows.export import to_sql, workflow_to_script

# wf_fit: the same linear model as in Section 32.10, fitted on the German 2021-2022 rows
sql = to_sql(wf_fit, table="scoring", dialect="sqlite")
script = workflow_to_script(wf_fit)
print(sql)
```

```text
SELECT (48667.324711167894 + -1399.7269431454342 * ("temperature") + 318.84718894371429 * ("wind_speed")) AS ".pred" FROM "scoring"
```

`dialect` is `ansi`, `sqlite`, `postgres`, or `duckdb`. Supported models are `linear_reg`, and `glm` with a gaussian identity link or a binomial logit link (the logit score wraps the linear predictor in the logistic function). Supported prepared steps are `step_normalize`, `step_center`, `step_scale`, `step_impute_mean`, `step_impute_median`, and `step_dummy`. Another step or model raises `NotImplementedError` and names that piece. The script does not embed the training rows. `build_workflow().fit(train)` refits those steps on `train`.

Run `sql` in SQLite, Postgres, or DuckDB against a table that has the same columns as the model frame. A step the translator cannot represent, such as `step_pca`, raises `NotImplementedError` and names that step.

## 32.10 Saving the three output frames with `save_result_bundle()`

Section 32.7 points to MLflow (Chapter 84) for recording the loop, which stores fitted models and their runs. Sometimes the reviewer needs only the numbers: the observation table, the coefficients and the metrics that `extract_outputs()` returns. `py_parsnip.save_result_bundle(outputs, coefficients, stats, path, processed_data=None)` writes those frames as CSV files into the directory `path`, plus a `bundle_meta.json` sidecar. The sidecar lists the datetime columns and, under `schema`, one entry per column in column order: its name, the type of the label, and its dtype. For text (`object` or `string`) columns an entry also records which cells were missing and the type of the cells (`date`, `datetime` and `Timestamp` cells included), one letter per row when a column mixes types. For `category` columns it records the categories, their order and the missing rows. Because the entries go by position, duplicate column names and non-string names such as `0` come back as they were. `load_result_bundle(path)` reads the frames back as `(outputs, coefficients, stats, processed_data)` and uses the sidecar to restore them. `processed_data` is `None` when it was not saved, and every frame comes back with a fresh `RangeIndex` because the index is not written. Unlike `py_mlflow.load_bundle`, nothing here can predict: it is a portable copy of the results.

The example reuses the German gas-demand fit from Chapter 29 (`_md/__data/european_gas_demand_weather_data.csv`, train 2021-2022, test 2023):

```python
import json, tempfile, warnings
from pathlib import Path
import pandas as pd
from py_parsnip import linear_reg, save_result_bundle, load_result_bundle
from py_workflows import workflow
warnings.filterwarnings("ignore", category=UserWarning)

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[(gas["country"] == "Germany") & (gas["date"] >= "2021-01-01")].reset_index(drop=True)
train, test = de[de["date"] < "2023-01-01"], de[de["date"] >= "2023-01-01"]
wf_fit = (workflow().add_formula("gas_demand ~ temperature + wind_speed")
          .add_model(linear_reg()).fit(train).evaluate(test, inplace=False))
outputs, coefs, stats = wf_fit.extract_outputs()

with tempfile.TemporaryDirectory() as tmp:
    dest = save_result_bundle(outputs, coefs, stats, Path(tmp) / "de_gas_lm", processed_data=de)
    print(sorted(p.name for p in dest.iterdir()))
    meta = json.loads((dest / "bundle_meta.json").read_text())
    print(sorted(meta), meta["datetime_columns"])
    schema = {k: {c["name"]: c for c in v["columns"]} for k, v in meta["schema"].items()}
    print(schema["outputs"]["model_group_name"])
    print(schema["stats"]["value"])
    out2, coefs2, stats2, processed2 = load_result_bundle(dest)

print(out2["date"].dtype, processed2["date"].dtype)
print(out2.shape, coefs2.shape, stats2.shape, processed2.shape)
```

```text
['bundle_meta.json', 'coefficients.csv', 'outputs.csv', 'processed_data.csv', 'stats.csv']
['datetime_columns', 'format_version', 'schema'] {'outputs': ['date'], 'coefficients': [], 'stats': [], 'processed_data': ['date']}
{'dtype': 'object', 'text': True, 'cell': 's', 'name': 'model_group_name', 'label_kind': 's'}
{'dtype': 'object', 'text': True, 'kinds': 'bffffffffffffffffffffffffsssiss', 'name': 'value', 'label_kind': 's'}
datetime64[ns] datetime64[ns]
(1096, 12) (3, 11) (31, 6) (1096, 5)
```

The dates come back typed as `datetime64`. `model_group_name` is a text column whose cells are all strings (`'cell': 's'`) with no missing cells. The `stats` `value` column mixes a bool, floats, strings and an int, and the sidecar keeps one letter per row so each cell can be rebuilt with its own type.

CSV on its own cannot tell an empty string from a missing value, and it turns every cell of a mixed column into text. Check that the round trip lost nothing:

```python
for got, want in [(out2, outputs), (coefs2, coefs), (stats2, stats), (processed2, de)]:
    pd.testing.assert_frame_equal(got, want.reset_index(drop=True))
print("all four frames equal after the round trip")
print(repr(outputs["model_group_name"].iloc[0]), "->", repr(out2["model_group_name"].iloc[0]))
print(stats2["value"].dtype, sorted({type(v).__name__ for v in stats2["value"]}))
key = stats2[stats2["metric"].isin(["rmse", "r_squared"])]
print(key.pivot(index="metric", columns="split", values="value").astype(float).round(3).to_string())
```

```text
all four frames equal after the round trip
'' -> ''
object ['bool', 'float', 'int', 'str']
split           test      train
metric                         
r_squared      0.444      0.417
rmse       13300.874  12943.441
```

All four frames compare equal with `assert_frame_equal`, dtypes included. `model_group_name`, an empty string for an ungrouped fit, stays `''` and does not become `NaN`. The `stats` `value` column is still `object`, and its cells come back as `bool`, `float`, `int` and `str` rather than as text, so the RMSE and R² rows are numbers again. NumPy floats come back as Python floats, which compare equal. An `object` column of `Timestamp` cells in several time zones comes back with each cell's UTC offset rather than its zone name; the cells still compare equal.

> **Tip:** Bundles written before the sidecar had a `schema` entry still load, the old way: an empty `model_group_name` reads as `NaN`, and the mixed `value` cells read as text. Re-save such a bundle from the original frames to get the exact round trip. Keep the bundle for review and audit. To predict again, store the fit itself (Chapter 84).

> **Note:** Chapter 83 covers `create_model_card()`, `create_monitoring_dashboard_data()` and `validate_model_exists()` from `py_mlflow`.

## Chapter Summary

- A production forecast is a loop of decisions that goes beyond a single fit. Retrain on a rolling origin, gate the retrain, compare champion and challenger on realised errors, fall back when the interval fails, and reconcile every day.
- On the Germany gas series in 2022 the backtest gate passed ten of twelve retrains and held back November and December. Retraining did not beat the frozen champion (Diebold-Mariano p = 0.29), and both models carried a strong under-forecasting bias (tracking signals near -50).
- Split-conformal coverage ranged from 0.645 to 1.000 month to month; a coverage rule that falls back to seasonal naive costs some accuracy in exchange for a limit on bad ranges.
- ACI held 100 percent coverage in every quarter but with intervals three to four times wider, so it repaired the weak quarters at a real cost in width.

## Exercises

1. Change the gate margin from 0.90 to 0.95 and to 0.85. Which months change, and does the year's MAE?
2. Re-run `dm_test` with `loss="absolute"` instead of squared error. Does the conclusion change?
3. The tracking signal is far past 4. Add a level or trend feature to the formula and re-run Section 32.4. How far does the signal fall?
4. Move the fallback threshold from 0.80 to 0.70. How many months does the desk spend on seasonal naive, and what happens to the MAE?
