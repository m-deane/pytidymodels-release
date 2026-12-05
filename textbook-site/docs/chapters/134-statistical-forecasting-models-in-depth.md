# Chapter 38: Statistical Forecasting Models in Depth

Chapter 36 ranks the models on one series. This chapter opens each statistical family, shows its parameters and what its `extract_outputs()` tables hold, and flags the traps that were observed when running them. Data are the airline passengers series, the daily Austrian gas demand series, WTI crude returns, and (where a model needs sparse values) one clearly labelled seeded synthetic series.

## Learning Objectives

- Choose between the three `arima_reg` engines and read the orders each fit chose
- Read exponential smoothing parameters, notice a boundary solution, and compare damped and undamped fits by AIC
- Use several seasonal periods at once with `tbats_reg`
- Know what `stl_reg`, `seasonal_reg`, `theta_reg` and `auto_ces` report
- Fit `unobs_comp_reg`, `arfima_reg` and `markov_switch_reg` and read their tables

## Parameter names at a glance

Parameter names differ between specs (`seasonal_period`, `season_length`, `seasonal_period_1`, `season_period`), which is a common source of `TypeError`. The block prints each spec's parameters from `inspect.signature`.

```python
import inspect
import py_parsnip as pp

for name in ["arima_reg", "exp_smoothing", "seasonal_reg", "stl_reg", "theta_reg", "auto_theta",
             "auto_ces", "tbats_reg", "croston_reg", "unobs_comp_reg", "arfima_reg", "markov_switch_reg"]:
    params = [p for p in inspect.signature(getattr(pp, name)).parameters if p != "engine"]
    print(f"{name:18s} {', '.join(params)}")
```

```text
arima_reg          seasonal_period, non_seasonal_ar, non_seasonal_differences, non_seasonal_ma, seasonal_ar, seasonal_differences, seasonal_ma, with_intercept
exp_smoothing      seasonal_period, error, trend, season, damping
seasonal_reg       seasonal_period_1, seasonal_period_2, seasonal_period_3
stl_reg            seasonal_period, trend_deg, seasonal_deg, low_pass_deg, robust
theta_reg          seasonal_period, decomposition_type
auto_theta         season_length, decomposition_type
auto_ces           season_length, model
tbats_reg          seasonal_period, use_arma_errors, use_box_cox, use_trend, use_damped_trend
croston_reg        method, alpha
unobs_comp_reg     level, seasonal_period, stochastic_seasonal, autoregressive
arfima_reg         non_seasonal_ar, fractional_d, non_seasonal_ma, non_seasonal_differences, with_intercept, method
markov_switch_reg  k_regimes, order, switching_variance, switching_exog, search_reps
```

## ARIMA: three engines

`arima_reg` has four registered engines: `statsmodels` (default; you give the orders), `statsforecast` (you give the orders), `auto_arima` (pmdarima search) and `pymc` (Chapter 49). The orders are `non_seasonal_ar`/`_differences`/`_ma`, `seasonal_ar`/`_differences`/`_ma` and `seasonal_period`.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train = ap.iloc[:-12]
orders = dict(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
              seasonal_differences=1, seasonal_ma=1, seasonal_period=12)

fit_sm = pp.arima_reg(**orders).fit(train, "passengers ~ date")
fit_sf = pp.arima_reg(**orders).set_engine("statsforecast").fit(train, "passengers ~ date")
fit_auto = pp.arima_reg(seasonal_period=12).set_engine("auto_arima").fit(train, "passengers ~ date")

for label, f in [("statsmodels", fit_sm), ("statsforecast", fit_sf), ("auto_arima", fit_auto)]:
    _, coefs, stats = f.extract_outputs()
    print(label, "| order", f.fit_data.get("order"), "seasonal", f.fit_data.get("seasonal_order"))
    print(coefs.iloc[:, :3].round(3).to_string(index=False))
```

```text
statsmodels | order (1, 1, 1) seasonal (0, 1, 1, 12)
 variable  coefficient  std_error
intercept        0.004      0.023
    ar.L1       -0.056      0.127
    ma.L1       -1.000    483.497
 ma.S.L12       -1.000   1683.055
   sigma2      191.499 341823.142
statsforecast | order (0, 0, 0) seasonal (0, 0, 0, 12)
           variable  coefficient  std_error
           ar_order          0.0        NaN
         diff_order          0.0        NaN
           ma_order          0.0        NaN
  seasonal_ar_order          0.0        NaN
seasonal_diff_order          0.0        NaN
  seasonal_ma_order          0.0        NaN
    seasonal_period         12.0        NaN
auto_arima | order (0, 1, 2) seasonal (1, 0, 2, 12)
variable  coefficient  std_error
   ma.L1       -0.884      0.098
   ma.L2        0.012      0.088
ar.S.L12        0.999      0.003
ma.S.L12       -0.991      0.162
ma.S.L24        0.109      0.104
  sigma2      229.787     44.697
```

The statsmodels coefficient table shows MA terms at -1.0 with very large standard errors (Chapter 37). That is the airline model's well-known tendency to put the MA roots on the unit circle; treat the standard errors as unusable. Seasonal structure the search finds (`auto_arima` with the period given) differs from the textbook airline orders, and neither is "the" right answer.

## Exponential smoothing

`exp_smoothing(trend=, season=, damping=, error=, seasonal_period=)` takes `None`, `"additive"` or `"multiplicative"` for `trend` and `season` (never the string `"none"`, Chapter 35). The coefficient table lists the smoothing parameters and initial states.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train = ap.iloc[:-12]
for label, damping in [("undamped", False), ("damped", True)]:
    spec = pp.exp_smoothing(trend="additive", season="multiplicative", seasonal_period=12, damping=damping)
    fit = spec.fit(train, "passengers ~ date")
    _, coefs, stats = fit.extract_outputs()
    print("==", label)
    print(coefs[["variable", "coefficient"]].round(4).to_string(index=False))
    print(stats[stats["metric"].isin(["rmse", "aic", "bic"])][["metric", "value"]].round(1).to_string(index=False))
```

```text
== undamped
                  variable  coefficient
   alpha (smoothing_level)       0.0000
    beta (smoothing_trend)       0.0000
gamma (smoothing_seasonal)       0.0000
       phi (damping_trend)          NaN
        l0 (initial_level)     118.2989
        b0 (initial_trend)       3.2557
metric       value
  rmse   17.553826
   aic  788.431793
   bic  834.556624
== damped
                  variable  coefficient
   alpha (smoothing_level)       0.3758
    beta (smoothing_trend)       0.0000
gamma (smoothing_seasonal)       0.0000
       phi (damping_trend)       0.9950
        l0 (initial_level)     118.2965
        b0 (initial_trend)       4.1402
metric       value
  rmse   17.939214
   aic  796.165106
   bic  845.172739
```

Look at `alpha`, `beta` and `gamma` in the undamped fit. When a smoothing parameter sits at 0 (or at the optimiser's lower bound of about 1e-8) the component is effectively frozen: a level that never updates is a deterministic line plus fixed seasonals, not an adaptive smoother. The model is still a valid forecaster here, but a reader should know it. The damped fit moves `alpha` off the bound, with `phi` at 0.995 (close to its upper bound), and has a higher AIC. AIC compares the two fits on the same data and likelihood, so it favours the undamped one; the holdout ranking in Chapter 36 is a separate matter.

## Several seasonal periods: `tbats_reg`, `seasonal_reg`, `stl_reg`

Daily gas demand has a weekly cycle and a yearly cycle. The holdout is the last 28 days of the Austrian series from 2016.

```python
import time
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_yardstick import rmse

g = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
a = g[g["country"] == "Austria"][["date", "gas_demand"]].sort_values("date")
a = a[a["date"] >= "2016-01-01"].reset_index(drop=True)
train, test = a.iloc[:-28], a.iloc[-28:]
print("rows:", len(a), "| train:", len(train), "| test:", len(test))

specs = {
    "seasonal naive (7)": pp.naive_reg(strategy="seasonal_naive", seasonal_period=7),
    "stl_reg (7)": pp.stl_reg(seasonal_period=7),
    "seasonal_reg (7)": pp.seasonal_reg(seasonal_period_1=7),
    "seasonal_reg (7, 365)": pp.seasonal_reg(seasonal_period_1=7, seasonal_period_2=365),
    "tbats_reg ([7])": pp.tbats_reg(seasonal_period=[7], use_arma_errors=False, use_box_cox=False),
    "tbats_reg ([7, 365])": pp.tbats_reg(seasonal_period=[7, 365], use_arma_errors=False, use_box_cox=False),
}
for name, spec in specs.items():
    t0 = time.time()
    pred = spec.fit(train, "gas_demand ~ date").predict(test)[".pred"].reset_index(drop=True)
    err = rmse(test["gas_demand"].reset_index(drop=True), pred).iloc[0]["value"]
    print(f"{name:24s} rmse={err:8.0f}   fit+predict {time.time() - t0:.1f}s")
```

```text
rows: 2923 | train: 2895 | test: 28
seasonal naive (7)       rmse=    5172   fit+predict 0.0s
stl_reg (7)              rmse=    5295   fit+predict 0.1s
seasonal_reg (7)         rmse=    7002   fit+predict 0.0s
seasonal_reg (7, 365)    rmse=    7130   fit+predict 0.2s
tbats_reg ([7])          rmse=    5779   fit+predict 0.4s
tbats_reg ([7, 365])     rmse=    4561   fit+predict 0.4s
```

On this 28-day window `tbats_reg` with both periods has the lowest RMSE of the six; `seasonal_reg` with a yearly second period is worse than with the weekly period alone. That ordering is one origin and four weeks; do not generalise it. The structural point holds: `tbats_reg(seasonal_period=[7, 365])` is the one spec here that carries both cycles in the same state space model.

![Austria daily gas demand over the 28-day holdout: actual against seasonal naive (7), seasonal_reg with periods 7 and 365, and tbats_reg with periods 7 and 365.](../images/ch134_two_seasons_holdout.png)

*Daily gas demand for Austria from `european_gas_demand_weather_data.csv`, last 28 days held out. The RMSE values are the ones in the table above.*

## Decomposition and benchmark models

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train = ap.iloc[:-12]
for label, spec in {
    "stl_reg": pp.stl_reg(seasonal_period=12),
    "seasonal_reg": pp.seasonal_reg(seasonal_period_1=12),
    "theta_reg (additive)": pp.theta_reg(seasonal_period=12, decomposition_type="additive"),
    "auto_ces": pp.auto_ces(season_length=12),
    "tbats_reg": pp.tbats_reg(seasonal_period=[12], use_arma_errors=False, use_box_cox=False),
}.items():
    _, coefs, _ = spec.fit(train, "passengers ~ date").extract_outputs()
    print("==", label)
    print(coefs[["variable", "coefficient"]].head(6).to_string(index=False))
```

```text
== stl_reg
variable  coefficient
   ar.L1    -0.456033
  sigma2   209.906565
== seasonal_reg
               variable  coefficient
alpha (smoothing_level) 1.490116e-08
 beta (smoothing_trend) 0.000000e+00
   strength_seasonality 9.881862e-01
== theta_reg (additive)
          variable coefficient
   seasonal_period          12
decomposition_type    additive
== auto_ces
     variable coefficient
season_length          12
        model           Z
== tbats_reg
        variable coefficient
seasonal_periods        [12]
```

These models report settings rather than estimated coefficients: the coefficient table of `auto_ces`, `theta_reg` and `tbats_reg` lists the configuration (period, model, decomposition type), not parameter estimates with standard errors. `stl_reg` reports the AR term and variance of the residual model. Do not read those rows as inference.

## Intermittent demand: `croston_reg`

No real intermittent series ships with the repository's data files, so this block uses a seeded synthetic series of 60 months in which each value is drawn from `{0, 0, 0, 4, 7, 12}` (the same generator Chapter 43 uses). Its mean is 23/6, about 3.83. The three methods collapse the series into one flat level.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp

rng = np.random.default_rng(2)
n = 60
d = pd.DataFrame({"date": pd.date_range("2021-01-01", periods=n, freq="MS"),
                  "demand": rng.choice([0.0, 0.0, 0.0, 4.0, 7.0, 12.0], size=n)})
print("share of zeros:", round(float((d["demand"] == 0).mean()), 2), "| sample mean:", round(float(d["demand"].mean()), 2))
for method in ["classic", "optimized", "sba"]:
    fit = pp.croston_reg(method=method).fit(d, "demand ~ date")
    print(f"{method:10s} level forecast:", fit.predict(d.tail(3))[".pred"].round(2).tolist())
```

```text
share of zeros: 0.48 | sample mean: 4.22
classic    level forecast: [5.44, 5.44, 5.44]
optimized  level forecast: [5.14, 5.14, 5.14]
sba        level forecast: [5.17, 5.17, 5.17]
```

Croston forecasts are flat by construction: one number for every horizon. `sba` is the bias-corrected variant. The forecast is a rate of demand per period, not a prediction of which periods will be non-zero.

## Structural time series: `unobs_comp_reg`

`unobs_comp_reg(level=, seasonal_period=, stochastic_seasonal=, autoregressive=)` wraps the statsmodels unobserved components model. Its coefficient table is the estimated variance of each component.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train = ap.iloc[:-12]
fit = pp.unobs_comp_reg(level="local linear trend", seasonal_period=12).fit(train, "passengers ~ date")
_, coefs, stats = fit.extract_outputs()
print(coefs[["variable", "coefficient", "std_error"]].to_string(index=False))
```

```text
        variable  coefficient  std_error
sigma2.irregular 1.965235e+02  27.712253
    sigma2.level 7.181071e-09   1.133552
    sigma2.trend 2.359744e-11   0.000868
 sigma2.seasonal 2.978368e-09   3.439870
```

Three of the four variances are numerically zero, so the fit says the level, trend and seasonal are deterministic and all the variation is irregular noise. That is a statement about the raw (not log) series, whose seasonal swing grows with the level: an additive structure cannot represent that, and the irregular variance absorbs it. Model `log(passengers)` or use a multiplicative method if that matters to you.

## Long memory and regimes

`arfima_reg` estimates a fractional differencing parameter `d`. `markov_switch_reg(k_regimes=, order=)` fits hidden regimes with their own mean and variance. Both use WTI crude daily log returns (percent) from the commodity futures file, 2022 onward.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp

raw = pd.read_csv("_md/__data/all_commodities_futures_collection.csv", parse_dates=["date"])
w = (raw[raw["ticker"] == "CL=F"][["date", "close"]].sort_values("date")
     .query("date >= '2022-01-01'").reset_index(drop=True))
w["ret"] = 100 * np.log(w["close"]).diff()
w = w.dropna().reset_index(drop=True)
print("returns:", len(w))

ms = pp.markov_switch_reg(k_regimes=2, order=0).fit(w, "ret ~ date")
_, coefs, stats = ms.extract_outputs()
print(coefs[["variable", "coefficient", "std_error", "p_value"]].round(4).to_string(index=False))
print(stats[stats["metric"].str.startswith("expected_duration")][["metric", "value"]].round(1).to_string(index=False))

af = pp.arfima_reg().fit(w, "ret ~ date")
print(af.extract_outputs()[1][["variable", "coefficient"]].round(4).to_string(index=False))
```

```text
returns: 621
 variable  coefficient  std_error  p_value
  p[0->0]       0.9943     0.0053   0.0000
  p[1->0]       0.0205     0.0170   0.2286
 const[0]       0.0509     0.0959   0.5953
 const[1]      -0.1112     0.2989   0.7099
sigma2[0]       3.8845     0.3311   0.0000
sigma2[1]      12.6545     2.0811   0.0000
                    metric       value
expected_duration_regime_0  173.945522
expected_duration_regime_1   48.867753
 variable  coefficient
        d      -0.0173
intercept       0.0113
   sigma2       6.0368
```

Read the Markov switching table as two regimes with the same (insignificant) mean and different variances: regime 0 has `sigma2` about 3.9 and persists (the `p[0->0]` transition probability is close to 1), regime 1 has `sigma2` about 12.7 and is shorter lived. That is a volatility regime model, and the printed expected durations are in days. The fitted `d` from `arfima_reg` is small and negative, which is what returns without long memory look like.

## Pros and cons

| Family | Pro | Con |
|---|---|---|
| ARIMA | Explicit orders, native intervals, exogenous regressors | Orders must be chosen; MA terms can hit the unit boundary |
| Exponential smoothing | Few parameters, fast | One seasonal period; parameters at bounds should be inspected |
| TBATS | Multiple and non-integer seasonal periods | Coefficient table lists settings; fit time grows with periods |
| STL / seasonal_reg / Theta / CES | Cheap, robust benchmarks | Little parameter output |
| Croston | Built for zeros | Flat forecast; no seasonality |
| Unobserved components | Interpretable variance components | Additive structure; variances can collapse to zero |
| Markov switching | Regimes with their own means and variances | Needs data in every regime; is not a trend model |

## Dashboard

Every model in this chapter except `chronos_reg` is in the dashboard's model builder under Time Series: `arima_reg`, `sarimax_reg`, `exp_smoothing`, `seasonal_reg`, `stl_reg`, `theta_reg`, `auto_theta`, `auto_ces`, `tbats_reg`, `croston_reg`, `unobs_comp_reg`, `arfima_reg`, `markov_switch_reg` (`frontend/src/data/modelDefinitions.ts`). Engine choices for a model are listed on its catalogue entry (the entry for `arima_reg` is the one that offers `pymc` among its engines in this checkout; I did not verify the other engine names in the UI). After a run, Model Details shows the coefficient table, residual diagnostics and Forecast vs Actuals. The capture below is the `arima_reg`, `exp_smoothing`, `naive_reg` run on airline passengers; no capture of the TBATS or Markov switching entries exists.

![Model Details for a time series run: metric tiles, residual diagnostics, forecast vs actuals.](../images/dash/dash_details_forecast_vs_actuals.png)

The image is the Model Details page of the refinery global run from the catalogue (a regression run), shown for the page layout; there is no Model Details capture of a time series run in the catalogue.

## Exercises

1. Refit `exp_smoothing` on `np.log(passengers)` with an additive season. Do the smoothing parameters leave the bounds?
2. Add `tbats_reg(seasonal_period=[7, 365.25])` to the gas demand comparison.
3. Fit `markov_switch_reg(k_regimes=3)` to the WTI returns and compare AIC with two regimes.
