# Chapter 36: Every Time Series Model in py_parsnip, and How to Choose

Chapter 35 teaches the dual-path architecture and a handful of models. This chapter is the catalogue: which time series model types the registry actually holds on a default import, which of them run on this install, and what each one costs when it is the wrong choice. Everything below was run against the library checkout this book is built from. Counts are printed by the code, not typed in.

## Learning Objectives

- List the raw-path (time series) model types and engines straight from the engine registry
- Tell which engines need an optional package that this install may not have
- Benchmark many model types on one holdout against a seasonal-naive baseline
- Pick a model family from the shape of the series, and read the cost of a wrong pick

## What is registered

The registry is a dict keyed by `(model_type, engine)`. A model type is on the raw path (it takes the date column and does its own feature handling) when its engine class defines `fit_raw`. `list_engines()` returns the keys as a frame.

```python
import py_parsnip  # registers the default engines
from py_parsnip.engine_registry import ENGINE_REGISTRY, list_engines

table = list_engines()
print("registered (model_type, engine) pairs:", len(table))

raw = {}
for (model_type, engine), cls in sorted(ENGINE_REGISTRY.items()):
    if hasattr(cls, "fit_raw"):
        raw.setdefault(model_type, []).append(engine)
print("raw-path model types:", len(raw))
for model_type, engines in raw.items():
    print(f"{model_type:24s} {', '.join(engines)}")
```

```text
registered (model_type, engine) pairs: 99
raw-path model types: 34
adam_reg                 smooth
arfima_reg               mle
arima_boost              hybrid_arima_catboost, hybrid_arima_lightgbm, hybrid_arima_xgboost, hybrid_auto_arima_catboost, hybrid_auto_arima_lightgbm, hybrid_auto_arima_xgboost
arima_reg                auto_arima, pymc, statsforecast, statsmodels
auto_ces                 statsforecast
auto_theta               statsforecast
chronos_reg              brulee_chronos
croston_reg              statsforecast
dynamic_factor_reg       statsmodels
dynamic_reg              pymc
ets_boost                hybrid_ets_xgboost
exp_smoothing            pymc, statsmodels
garch_multivariate_reg   mgarch
garch_reg                arch, pymc
markov_switch_reg        statsmodels
neural_forecast_reg      nhits
neural_prophet_reg       neuralprophet
nnetar_reg               sklearn
prophet_boost            hybrid_prophet_catboost, hybrid_prophet_lightgbm, hybrid_prophet_xgboost
prophet_reg              prophet
recursive_reg            skforecast, skforecast_direct, skforecast_multiseries
sarimax_reg              statsmodels
seasonal_reg             statsmodels
stl_boost                hybrid_stl_xgboost
stl_reg                  statsmodels
stoch_vol_reg            pymc
survival_reg             lifelines
tbats_reg                statsforecast
temporal_hierarchy       parsnip
theta_reg                statsforecast
unobs_comp_reg           statsmodels
varmax_reg               statsmodels
vecm_reg                 statsmodels
window_reg               parsnip
```

### `chronos_reg` and its `brulee_chronos` engine

`chronos_reg` has a single engine, `brulee_chronos`, which wraps the pretrained Chronos-2 foundation model: it forecasts from the weights alone and fits no parameters to your series. It needs the `chronos` extra plus the checkpoint weights. Its signature is `chronos_reg(prediction_length=None, quantile_levels=None, model_id='amazon/chronos-2', revision=None, device=None, cache_dir=None, id_column=None, allow_download=False, engine='brulee_chronos')`. `allow_download=False` means a fit uses cached weights and fails if they are missing; `id_column` names the series key on panel data. [Chapter 21](21-time-series-forecasting.md#chronos-2-optional-extra) covers the extra and the download rule. Selecting the engine explicitly works like any other model:

```python
import py_parsnip as pp

c = pp.chronos_reg(prediction_length=12, quantile_levels=[0.1, 0.5, 0.9]).set_engine("brulee_chronos")
print(c.model_type, c.engine, c.args["prediction_length"], c.args["quantile_levels"], c.args["allow_download"])
```

```text
chronos_reg brulee_chronos 12 [0.1, 0.5, 0.9] False
```

The `chronos-forecasting` package is not installed in this environment, so the spec is built but not fitted.


`survival_reg` appears in the list because its engine also has `fit_raw`; it is a survival model, not a forecaster, so it is outside this book's time series chapters. The raw-path list is therefore the registry's superset of time series models.

Two things to keep straight. First, `import py_bayes` adds four engines (Chapter 49 lists them), so the number depends on what you imported. Second, a registered engine is not an installed engine: the engine class imports its third-party package when you `fit`, so a missing package surfaces as an `ImportError` at fit time, not at spec time. The next block checks which of the optional packages are present here.

```python
import importlib.util

packages = {
    "statsmodels": "arima_reg, exp_smoothing, seasonal_reg, stl_reg, varmax_reg, vecm_reg, dynamic_factor_reg, markov_switch_reg, unobs_comp_reg",
    "statsforecast": "theta_reg, auto_theta, auto_ces, croston_reg, tbats_reg, arima_reg(statsforecast)",
    "pmdarima": "arima_reg(auto_arima)",
    "skforecast": "recursive_reg (three engines)",
    "arch": "garch_reg(arch)",
    "pymc": "dynamic_reg, stoch_vol_reg, pymc engines (Chapters 49 and 51)",
    "prophet": "prophet_reg, prophet_boost",
    "neuralprophet": "neural_prophet_reg",
    "neuralforecast": "neural_forecast_reg",
    "torch": "neural_forecast_reg, neural_prophet_reg",
    "smooth": "adam_reg",
    "chronos": "chronos_reg",
}
for name, used_by in packages.items():
    present = importlib.util.find_spec(name) is not None
    print(f"{name:15s} {'installed' if present else 'MISSING  '}  {used_by}")
```

```text
statsmodels     installed  arima_reg, exp_smoothing, seasonal_reg, stl_reg, varmax_reg, vecm_reg, dynamic_factor_reg, markov_switch_reg, unobs_comp_reg
statsforecast   installed  theta_reg, auto_theta, auto_ces, croston_reg, tbats_reg, arima_reg(statsforecast)
pmdarima        installed  arima_reg(auto_arima)
skforecast      installed  recursive_reg (three engines)
arch            installed  garch_reg(arch)
pymc            installed  dynamic_reg, stoch_vol_reg, pymc engines (Chapters 49 and 51)
prophet         MISSING    prophet_reg, prophet_boost
neuralprophet   MISSING    neural_prophet_reg
neuralforecast  MISSING    neural_forecast_reg
torch           MISSING    neural_forecast_reg, neural_prophet_reg
smooth          MISSING    adam_reg
chronos         MISSING    chronos_reg
```

A model whose package is missing is simply not runnable on this machine. The rest of the book does not run such a model; where a section needs one, it says so and the block is marked as not executed.

## One holdout, many models

The data is the airline passengers series (`airpassengers.csv`, 144 monthly rows, 1949-1960). The holdout is the last 12 months. Every spec is fitted with the same formula, `passengers ~ date`, and scored on RMSE and on MASE (`mase(truth, estimate, train=, m=)`), which divides the model's MAE by the MAE of an in-sample naive forecast of period `m`. A MASE below 1.0 beats that in-sample naive benchmark.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import py_parsnip as pp
from py_yardstick import mase, rmse

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train, test = ap.iloc[:-12], ap.iloc[-12:]

specs = {
    "naive_reg (seasonal)": pp.naive_reg(strategy="seasonal_naive", seasonal_period=12),
    "naive_reg (drift)": pp.naive_reg(strategy="drift"),
    "window_reg (12, mean)": pp.window_reg(window_size=12),
    "arima_reg (statsmodels, SARIMA)": pp.arima_reg(
        non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
        seasonal_differences=1, seasonal_ma=1, seasonal_period=12),
    "arima_reg (statsforecast, same orders)": pp.arima_reg(
        non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
        seasonal_differences=1, seasonal_ma=1, seasonal_period=12).set_engine("statsforecast"),
    "arima_reg (auto_arima, no period)": pp.arima_reg().set_engine("auto_arima"),
    "arima_reg (auto_arima, period 12)": pp.arima_reg(seasonal_period=12).set_engine("auto_arima"),
    "exp_smoothing (A trend, M season)": pp.exp_smoothing(trend="additive", season="multiplicative", seasonal_period=12),
    "seasonal_reg (12)": pp.seasonal_reg(seasonal_period_1=12),
    "stl_reg (12)": pp.stl_reg(seasonal_period=12),
    "theta_reg (12)": pp.theta_reg(seasonal_period=12),
    "auto_theta (12)": pp.auto_theta(season_length=12),
    "auto_ces (12)": pp.auto_ces(season_length=12),
    "tbats_reg ([12])": pp.tbats_reg(seasonal_period=[12], use_arma_errors=False, use_box_cox=False),
    "unobs_comp_reg (12)": pp.unobs_comp_reg(seasonal_period=12),
    "arfima_reg": pp.arfima_reg(),
    "croston_reg": pp.croston_reg(),
    "nnetar_reg (defaults)": pp.nnetar_reg(seasonal_period=12),
    "recursive_reg (linear, 12 lags)": pp.recursive_reg(pp.linear_reg(), lags=12),
}

rows = []
for name, spec in specs.items():
    try:
        pred = spec.fit(train, "passengers ~ date").predict(test)[".pred"].to_numpy()
        rows.append({
            "model": name,
            "rmse": rmse(test["passengers"], pd.Series(pred)).iloc[0]["value"],
            "mase": mase(test["passengers"], pd.Series(pred), train=train["passengers"], m=12).iloc[0]["value"],
        })
    except Exception as exc:  # report, never hide
        rows.append({"model": name, "rmse": np.nan, "mase": np.nan, "error": f"{type(exc).__name__}"})
out = pd.DataFrame(rows).sort_values("rmse")
print(out.round(2).to_string(index=False))
```

```text
                                 model   rmse  mase
       arima_reg (statsmodels, SARIMA)  16.95  0.44
     arima_reg (auto_arima, period 12)  16.97  0.43
       recursive_reg (linear, 12 lags)  17.31  0.46
arima_reg (statsforecast, same orders)  18.12  0.48
                      tbats_reg ([12])  19.27  0.46
                         auto_ces (12)  19.53  0.49
                     seasonal_reg (12)  19.64  0.51
     exp_smoothing (A trend, M season)  24.09  0.59
                   unobs_comp_reg (12)  34.03  0.86
                          stl_reg (12)  37.83  0.93
                  naive_reg (seasonal)  41.50  1.01
                     naive_reg (drift)  45.40  1.09
                 window_reg (12, mean)  46.90  1.11
                       auto_theta (12)  47.44  1.24
                        theta_reg (12)  47.44  1.24
     arima_reg (auto_arima, no period)  52.49  1.27
                           croston_reg  62.59  1.59
                            arfima_reg  95.17  2.69
                 nnetar_reg (defaults) 482.47 14.41
```

Read the table as a single-holdout ranking, not a verdict: twelve test points, one split, default settings for everything not named. Two readings are safe. A model that cannot represent the series (`croston_reg` is for intermittent demand; `window_reg` returns one repeated aggregate) lands far below the seasonal specs. And a flexible default (`nnetar_reg` with a 2-unit network and no scaling) can be much worse than the naive benchmark; I did not tune it, so the number says "defaults", not "neural nets fail". For a ranking you would trust, run `time_series_cv` with several origins (Chapter 37).

The two `auto_arima` rows are the same engine with one argument different. Without `seasonal_period` the search is not told the data are seasonal; the next block prints what each fit selected (`fit_data["order"]` and `["seasonal_order"]`).

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp

ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
train = ap.iloc[:-12]
for period in (None, 12):
    fit = pp.arima_reg(seasonal_period=period).set_engine("auto_arima").fit(train, "passengers ~ date")
    print(f"seasonal_period={period}: order={fit.fit_data['order']} seasonal_order={fit.fit_data['seasonal_order']}")
```

```text
seasonal_period=None: order=(0, 1, 0) seasonal_order=(0, 0, 0, 0)
seasonal_period=12: order=(0, 1, 2) seasonal_order=(1, 0, 2, 12)
```

Automatic does not mean seasonality-aware: give the search the period.

![Left: test RMSE of twelve specs fitted to the same airline training set and scored on the last 12 months, on a log axis. Right: the three best forecasts and croston_reg against the actual series.](../images/ch132_model_family_holdout.png)

*Air passengers (monthly, 1949-1960), last 12 months held out. RMSE values are the ones in the table above.*

## Choosing a family

```mermaid
flowchart TD
    A["What does the series look like?"] --> B{"Several outcomes<br/>moving together?"}
    B -->|"yes"| C["varmax_reg, vecm_reg,<br/>dynamic_factor_reg"]
    B -->|"no"| D{"Many zeros?"}
    D -->|"yes"| E["croston_reg"]
    D -->|"no"| F{"More than one<br/>seasonal period?"}
    F -->|"yes"| G["tbats_reg, seasonal_reg"]
    F -->|"no"| H{"Returns with<br/>volatility clustering?"}
    H -->|"yes"| I["garch_reg, stoch_vol_reg"]
    H -->|"no"| J["exp_smoothing, arima_reg,<br/>stl_reg + a naive_reg benchmark"]
```

| Series looks like | Start with | Why | Cost of the wrong pick |
|---|---|---|---|
| One series, trend plus a stable season | `exp_smoothing`, `arima_reg` (seasonal orders), `stl_reg`, `auto_ces` | Few parameters, intervals included | Over-differencing in ARIMA produces wide intervals |
| One series, several seasons (daily plus weekly plus yearly) | `tbats_reg`, `seasonal_reg` (up to three periods), `prophet_reg` | Multiple seasonal periods in one spec | `exp_smoothing` takes one `seasonal_period` |
| Many zeros (intermittent demand) | `croston_reg` | Models size and inter-arrival separately | Dense models forecast a smooth non-zero level |
| Predictors drive the outcome | `arima_reg` with a formula (ARIMAX), `dynamic_reg`, `recursive_reg` | Exogenous columns on the right-hand side | Future predictor values become a required input |
| Several outcomes move together | `varmax_reg`, `vecm_reg`, `dynamic_factor_reg` | Cross-series dynamics | One univariate model per series ignores the link |
| Returns with volatility clustering | `garch_reg`, `stoch_vol_reg`, `garch_multivariate_reg` | Models the variance, not the mean | The mean forecast is nearly flat; the value is in `pred_variance` |
| Regime changes in mean or variance | `markov_switch_reg` | Hidden-state regimes | Needs enough data per regime; a trending series is not a regime series |
| Tabular ML wanted for a time series | `recursive_reg`, `arima_boost`, `ets_boost`, `stl_boost` | Trees on lags or on a statistical model's residuals | More tuning; recursive error compounds over the horizon |
| Long memory | `arfima_reg` | Fractional differencing | Rarely needed; check ACF first |
| A fast benchmark | `naive_reg`, `window_reg`, `theta_reg` | Cheap and hard to beat on noisy data | None; run them first |

Chapters 38 to 41 go through these families with parameters and outputs; Chapter 49 and 51 cover the Bayesian engines.

## Pros and cons of the raw path

| Pro | Con |
|---|---|
| The model sees the dates, so seasonal and calendar logic live inside it | No `mold`/`forge`, so recipe features that depend on a tabular design matrix do not apply the same way |
| One `fit`, then `predict` or `forecast(horizon=)` | `explain()` (SHAP) raises `NotImplementedError`; use `sensitivity(method="pfi")` |
| Intervals come from the model or from conformal prediction | Exogenous regressors require their future values at forecast time |

## Dashboard

The model builder lists time series models by category. In this checkout `frontend/src/data/modelDefinitions.ts` defines 26 `Time Series` entries, 8 `Hybrid`, 2 `Recursive` (`recursive_reg`, `window_reg`) and 2 `Bayesian` (`poisson_bayes`, `logistic_bayes`). `chronos_reg` is registered in the library but has no dashboard entry. You pick the model on the Build & Execute page, set its parameters, and the run goes through `POST /api/workflow/run`; the Forecast tab (Chapter 37) then projects the fitted model forward.

![Build & Execute page of the dashboard with the dataset, recipe, model, split and Start Workflow bar.](../images/dash/dash_build_overview.png)

The capture above is the Build & Execute page for the refinery dataset (the catalogue has no capture of the time-series model picker itself, so no picture of it is shown). The run that fitted `naive_reg`, `exp_smoothing` and `arima_reg` on `airpassengers` with the formula `passengers ~ 1` is the one the Forecast tab capture in Chapter 37 comes from.

## Exercises

1. Add `theta_reg(seasonal_period=12)` with `decomposition_type="additive"` to the table and compare it with the multiplicative default.
2. Re-score the three best rows on the first 12 months after 1958 instead of the last 12. Does the order hold?
3. Count the raw-path model types with exactly one engine and list them.
