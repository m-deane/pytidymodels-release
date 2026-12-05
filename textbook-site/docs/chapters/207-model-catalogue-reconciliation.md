# Chapter 183: Reconciling the Model Catalogue Against the Live Registry

## Learning Objectives

- Read the live engine registry and use it as the source of truth for which model types and engines exist
- Know which registered model types and engines were missing from Chapter 182 and the Complete Model Reference, and where they are covered now
- Run a verified example for each newly documented model: `C5_rules`, `cubist_rules`, `arfima_reg`, `garch_multivariate_reg`, `stoch_vol_reg`
- Run a verified example for each newly documented engine that can run on this install: `boost_tree(engine="hist_gradient")`, `arima_boost(engine="hybrid_arima_lightgbm")` and `hybrid_arima_catboost`, `recursive_reg(engine="skforecast_direct")`, `rule_fit(engine="xrf")`
- Know what is not executed here and why

This chapter is a reconciliation pass. [Chapter 182](36-the-model-catalog-in-depth.md) tells the story of each model; the [Complete Model Reference](../quickstart/COMPLETE_MODEL_REFERENCE.md) is the signature lookup. Both had drifted behind the registry. Here the registry is read directly, the gaps are listed, and each gap gets an example whose output was produced by running the code.

## How the counts were taken

Every `@register_engine("model_type", "engine")` call adds one entry to `py_parsnip.engine_registry.ENGINE_REGISTRY`, a dictionary keyed by `(model_type, engine)`. Counting its keys is the check that cannot drift.

```python
from py_parsnip.engine_registry import ENGINE_REGISTRY

by_model = {}
for model_type, engine in sorted(ENGINE_REGISTRY):
    by_model.setdefault(model_type, []).append(engine)

print("model types:", len(by_model), "| registered (model, engine) pairs:", len(ENGINE_REGISTRY))
multi = {m: e for m, e in by_model.items() if len(e) > 1}
for m, e in multi.items():
    print(f"{m:18s} {', '.join(e)}")
```

```text
model types: 76 | registered (model, engine) pairs: 99
arima_boost        hybrid_arima_catboost, hybrid_arima_lightgbm, hybrid_arima_xgboost, hybrid_auto_arima_catboost, hybrid_auto_arima_lightgbm, hybrid_auto_arima_xgboost
arima_reg          auto_arima, pymc, statsforecast, statsmodels
boost_tree         catboost, hist_gradient, lightgbm, xgboost
exp_smoothing      pymc, statsmodels
garch_reg          arch, pymc
gen_additive_mod   pygam, pymc
linear_reg         sklearn, statsmodels
lm_boost           hybrid_lm_catboost, hybrid_lm_lightgbm, hybrid_lm_xgboost
mars               pyearth, pymc
prophet_boost      hybrid_prophet_catboost, hybrid_prophet_lightgbm, hybrid_prophet_xgboost
recursive_reg      skforecast, skforecast_direct, skforecast_multiseries
rule_fit           imodels, xrf
```

![Horizontal bars of the number of registered engines for the twelve model types that have more than one engine, from arima_boost with six down to exp_smoothing with two](../images/ch207_engines_per_model.png)

*Engines per model type, read from `ENGINE_REGISTRY` on the default import (76 model types, 99 pairs). The 64 model types with one engine are not drawn.*

The two PyMC-backed specs `poisson_bayes` and `logistic_bayes` register only when `py_bayes` is imported, so the default-import count and the count after importing `py_bayes` differ:

```python
from py_parsnip.engine_registry import ENGINE_REGISTRY

before = (len({m for m, _ in ENGINE_REGISTRY}), len(ENGINE_REGISTRY))
import py_bayes  # registers the PyMC engines and the two *_bayes specs

after = (len({m for m, _ in ENGINE_REGISTRY}), len(ENGINE_REGISTRY))
print("default import  : model types, pairs =", before)
print("after py_bayes  : model types, pairs =", after)
print(sorted(k for k in ENGINE_REGISTRY if k[0] in ("poisson_bayes", "logistic_bayes")))
```

```text
default import  : model types, pairs = (76, 99)
after py_bayes  : model types, pairs = (78, 103)
[('logistic_bayes', 'pymc'), ('poisson_bayes', 'pymc')]
```

That agrees with the figures in the Complete Model Reference header (78 spec files, of which `sarimax_reg` is deprecated, and 99 engines on the default import). `ls py_parsnip/models/*.py` without `__init__.py` also gives 78 files.

The reconciliation is a loop with the registry on one side and the two documents on the other:

```mermaid
flowchart LR
    A["ENGINE_REGISTRY keys"] --> B["Search Chapter 182"]
    A --> C["Search Complete Model Reference"]
    B --> D{"Name found?"}
    C --> D
    D -- "yes" --> E["Covered"]
    D -- "no" --> F["Gap list"]
    F --> G["Run an example"]
    G --> H["Document in this chapter"]
```

### The full registry (default import)

| model type | registered engines |
|---|---|
| `C5_rules` | `c5` |
| `adam_reg` | `smooth` |
| `arfima_reg` | `mle` |
| `arima_boost` | `hybrid_arima_catboost`, `hybrid_arima_lightgbm`, `hybrid_arima_xgboost`, `hybrid_auto_arima_catboost`, `hybrid_auto_arima_lightgbm`, `hybrid_auto_arima_xgboost` |
| `arima_reg` | `auto_arima`, `pymc`, `statsforecast`, `statsmodels` |
| `auto_ces` | `statsforecast` |
| `auto_theta` | `statsforecast` |
| `bag_tree` | `sklearn` |
| `bayesian_ridge` | `sklearn` |
| `boost_tree` | `catboost`, `hist_gradient`, `lightgbm`, `xgboost` |
| `causal_forest` | `econml` |
| `chronos_reg` | `brulee_chronos` |
| `croston_reg` | `statsforecast` |
| `cubist_rules` | `cubist` |
| `decision_tree` | `sklearn` |
| `discrim_linear` | `sklearn` |
| `discrim_quad` | `sklearn` |
| `dynamic_factor_reg` | `statsmodels` |
| `dynamic_reg` | `pymc` |
| `ets_boost` | `hybrid_ets_xgboost` |
| `exp_smoothing` | `pymc`, `statsmodels` |
| `extra_trees` | `sklearn` |
| `gam_boost` | `hybrid_gam_xgboost` |
| `garch_multivariate_reg` | `mgarch` |
| `garch_reg` | `arch`, `pymc` |
| `gen_additive_mod` | `pygam`, `pymc` |
| `glm` | `statsmodels` |
| `huber_reg` | `sklearn` |
| `hurdle_reg` | `statsmodels` |
| `hybrid_model` | `generic_hybrid` |
| `linear_reg` | `sklearn`, `statsmodels` |
| `lm_boost` | `hybrid_lm_catboost`, `hybrid_lm_lightgbm`, `hybrid_lm_xgboost` |
| `lm_gam` | `hybrid_lm_gam` |
| `logistic_reg` | `sklearn` |
| `manual_reg` | `parsnip` |
| `markov_switch_reg` | `statsmodels` |
| `mars` | `pyearth`, `pymc` |
| `mlp` | `sklearn` |
| `naive_bayes` | `sklearn` |
| `naive_reg` | `parsnip` |
| `nearest_neighbor` | `sklearn` |
| `neural_forecast_reg` | `nhits` |
| `neural_prophet_reg` | `neuralprophet` |
| `nnetar_reg` | `sklearn` |
| `null_model` | `parsnip` |
| `panel_reg` | `statsmodels` |
| `pls` | `sklearn` |
| `poisson_reg` | `statsmodels` |
| `prophet_boost` | `hybrid_prophet_catboost`, `hybrid_prophet_lightgbm`, `hybrid_prophet_xgboost` |
| `prophet_reg` | `prophet` |
| `quantile_reg` | `sklearn` |
| `rand_forest` | `sklearn` |
| `recursive_reg` | `skforecast`, `skforecast_direct`, `skforecast_multiseries` |
| `rlearner_reg` | `py_causal` |
| `robust_reg` | `statsmodels` |
| `rule_fit` | `imodels`, `xrf` |
| `sarimax_reg` | `statsmodels` |
| `seasonal_reg` | `statsmodels` |
| `slearner_reg` | `py_causal` |
| `stl_boost` | `hybrid_stl_xgboost` |
| `stl_reg` | `statsmodels` |
| `stoch_vol_reg` | `pymc` |
| `survival_reg` | `lifelines` |
| `svm_linear` | `sklearn` |
| `svm_poly` | `sklearn` |
| `svm_rbf` | `sklearn` |
| `tbats_reg` | `statsforecast` |
| `temporal_hierarchy` | `parsnip` |
| `theta_reg` | `statsforecast` |
| `tlearner_reg` | `py_causal` |
| `unobs_comp_reg` | `statsmodels` |
| `varmax_reg` | `statsmodels` |
| `vecm_reg` | `statsmodels` |
| `window_reg` | `parsnip` |
| `xlearner_reg` | `py_causal` |
| `zero_inflated_reg` | `statsmodels` |

### What the two documents were missing

The gap list below comes from searching Chapter 182 and the Complete Model Reference for each registry name (word-boundary match on the model type, plain substring match on the engine name), run against the files as they stood before this pass.

| Registry item | Chapter 182 before | Complete Model Reference before | Now |
|---|---|---|---|
| `C5_rules` / `c5` | absent | absent | this chapter, reference addendum |
| `cubist_rules` / `cubist` | absent | absent | this chapter, reference addendum |
| `arfima_reg` / `mle` | absent | absent | this chapter, reference addendum |
| `garch_multivariate_reg` / `mgarch` | absent | absent | this chapter, reference addendum |
| `stoch_vol_reg` / `pymc` | absent | absent | this chapter, reference addendum |
| `boost_tree` / `hist_gradient` | engine absent | engine absent | this chapter, reference addendum |
| `rule_fit` / `xrf` | engine absent | engine absent | this chapter, reference addendum |
| `arima_boost` / `hybrid_arima_lightgbm`, `hybrid_arima_catboost`, `hybrid_auto_arima_lightgbm`, `hybrid_auto_arima_catboost` | engines absent | engines absent (and `hybrid_auto_arima_xgboost`) | this chapter, reference addendum |
| `prophet_boost` / `hybrid_prophet_lightgbm`, `hybrid_prophet_catboost` | engines absent | engines absent | this chapter, reference addendum |
| `recursive_reg` / `skforecast_direct`, `skforecast_multiseries` | covered | engines absent | reference addendum |
| `chronos_reg` / `brulee_chronos` | covered (one section) | absent | reference addendum |
| `logistic_reg`, `hurdle_reg`, `zero_inflated_reg`, `dynamic_factor_reg`, `nnetar_reg`, `temporal_hierarchy`, `vecm_reg` | covered | absent | reference addendum (signatures) |

Deprecated: `sarimax_reg` is still registered (engine `statsmodels`) and is still documented in Chapter 182 under "Deprecated"; use `arima_reg`.

## Newly documented models

Each example below is self-contained, uses seeded synthetic data and was run in this session. Outputs are pasted from that run.

### C5_rules()

Signature, read with `inspect.signature`: `C5_rules(trees: int = 1, min_n: int = 2, engine: str = 'c5')`. It is a C5-style rule classifier written in pure Python; it is not the C5.0 binary. It is classification only, so the mode is set explicitly.

```python
import numpy as np, pandas as pd
from py_parsnip import C5_rules

rng = np.random.default_rng(0)
n = 300
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
df["y"] = np.where(df.x1 + 0.5 * df.x2 > 0, "up", "down")

spec = C5_rules(trees=1, min_n=5).set_mode("classification")
fit = spec.fit(df, "y ~ x1 + x2")
pred = fit.predict(df.head(5), type="class")
print(pred)
print("train accuracy:", float((fit.predict(df, type="class")[".pred_class"].values == df["y"].values).mean()))
```

```text
  .pred_class
0          up
1          up
2          up
3        down
4        down
train accuracy: 0.9833333333333333
```

Accuracy here is on the training rows, so it says the rules fit the training data and nothing about new data.

**When to use it.** You want an interpretable rule-set classifier and have no wish to install R or the C5.0 binary. **Pros:** no extra install; the engine is in the standard registry. **Cons:** one engine; the example score is in-sample.

**Dashboard.** `C5_rules` has a `ModelDefinition` in `react-dashboard/backend/api/routes/models.py` (read in this session), so it is offered in the model picker on the Build & Execute page, and the executor builds it from the catalogue-derived `MODEL_FACTORIES`. The capture below shows the Build page's Model card; no capture of this specific model is available.

![Build & Execute overview with the Dataset, Recipe, Model and Split cards](../images/dash/dash_build_overview.png)

### cubist_rules()

Signature: `cubist_rules(committees: int = 1, neighbors: int = 0, max_rules: Optional[int] = None, engine: str = 'cubist')`. The engine needs the optional `cubist` package (`pip install cubist`, or the `cubist` extra). Without it, `fit` raises `ImportError` naming the extra. I installed `cubist 1.2.2` into the book's virtual environment to run this example.

```python
import numpy as np, pandas as pd
from py_parsnip import cubist_rules

rng = np.random.default_rng(1)
n = 300
df = pd.DataFrame({"x1": rng.uniform(0, 10, n), "x2": rng.normal(size=n)})
df["y"] = np.where(df.x1 < 5, 2 * df.x1, 20 - df.x1) + 0.5 * df.x2 + rng.normal(scale=0.3, size=n)

fit = cubist_rules(committees=1, neighbors=0).set_mode("regression").fit(df, "y ~ x1 + x2")
print(fit.predict(df.head(5)))
outputs, coefs, stats = fit.extract_outputs()
print(stats[stats["metric"].isin(["rmse", "r_squared"]) & (stats["split"] == "train")])
```

```text
       .pred
0  15.016963
1  10.040782
2   3.201287
3  11.291782
4   6.049089
   split     metric     value         model model_group_name   group
0  train       rmse  0.316838  cubist_rules                   global
4  train  r_squared  0.994981  cubist_rules                   global
```

Two pitfalls:

- With `neighbors > 0` the model warns at fit and sets `fit_data['in_sample_optimistic']`; in-sample values are then optimistic (stated in the project notes; I did not run a `neighbors > 0` fit here, so I have not verified the warning text).
- Do not name a scratch script `cubist.py`. Run from that directory, `from cubist import Cubist` imports your script instead of the package and the engine reports the extra as missing. I hit this while preparing the example.

**When to use it.** A piecewise-linear target (here, a kink at `x1 = 5`) with few features and a need for readable rules. **Pros:** rules with linear models in the leaves. **Cons:** optional dependency; GPL-licensed package (the `pip show` licence field reads GPL-3.0).

**Dashboard.** `cubist_rules` is defined in `api/routes/models.py` with category "Special" and engine `cubist`. No capture is available for it.

### arfima_reg()

Signature: `arfima_reg(non_seasonal_ar=0, fractional_d='estimate', non_seasonal_ma=0, non_seasonal_differences=0, with_intercept=True, method='whittle', engine='mle')`. ARFIMA models long memory: the differencing order `d` may be fractional and is estimated unless you fix it. It is a raw-path time series model, so the formula needs the date column.

```python
import numpy as np, pandas as pd
from py_parsnip import arfima_reg

rng = np.random.default_rng(2)
n = 200
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
y = np.cumsum(rng.normal(size=n)) * 0.2 + rng.normal(size=n)
df = pd.DataFrame({"date": dates, "y": y})

fit = arfima_reg(non_seasonal_ar=1, non_seasonal_ma=0, fractional_d="estimate").set_mode("regression").fit(df, "y ~ date")
print(fit.predict(pd.DataFrame({"date": pd.date_range(dates[-1] + pd.offsets.MonthBegin(), periods=3, freq="MS")})))
outputs, coefs, stats = fit.extract_outputs()
print(coefs[["variable", "coefficient", "std_error"]].round(4))
```

```text
               .pred
date                
2034-09-01  0.144299
2034-10-01  0.099680
2034-11-01  0.093991
    variable  coefficient  std_error
0          d       0.0588     0.1084
1      ar.L1       0.1021     0.1292
2  intercept       0.1250        NaN
3     sigma2       1.1698        NaN
```

The forecast dates run to 2034 because the synthetic series starts in 2018 and has 200 monthly rows. The coefficient table reports the fractional `d` estimate with its standard error (0.0588 and 0.1084 here, so `d` is not distinguishable from 0 on this series, which is a random walk plus noise rather than a long-memory process).

**When to use it.** Persistent series whose autocorrelation decays more slowly than any ARMA allows. **Cons:** estimating `d` from a few hundred points is noisy, as the standard error above shows.

**Dashboard.** `arfima_reg` has a `ModelDefinition` in `api/routes/models.py`. No capture is available.

### garch_multivariate_reg()

Signature: `garch_multivariate_reg(type='dcc', p=1, q=1, a_order=1, b_order=1, distribution='normal', engine='mgarch')`. It is a raw-path multivariate model with a two-sided formula (`r1 + r2 ~ date`). `type` is `ccc` (constant conditional correlation) or `dcc`. This example uses `ccc`, where the correlation is one constant; the data were simulated with a true correlation of 0.6.

```python
import numpy as np, pandas as pd
from py_parsnip import garch_multivariate_reg

rng = np.random.default_rng(3)
n = 400
dates = pd.date_range("2020-01-01", periods=n, freq="D")
z = rng.normal(size=(n, 2))
r1 = z[:, 0]; r2 = 0.6 * z[:, 0] + 0.8 * z[:, 1]
df = pd.DataFrame({"date": dates, "r1": r1, "r2": r2})

fit = garch_multivariate_reg(type="ccc").set_mode("regression").fit(df, "r1 + r2 ~ date")
fut = pd.DataFrame({"date": pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=3, freq="D")})
print(fit.predict(fut, type="correlation"))
```

```text
   .step series_1 series_2       date  .pred_correlation
0      1       r1       r2 2021-02-04           0.624837
1      2       r1       r2 2021-02-05           0.624837
2      3       r1       r2 2021-02-06           0.624837
```

`predict` accepts `type="correlation"`, `"covariance"`, `"numeric"` and `"conf_int"`. Future rows are placed by date. The CCC estimate (0.6248) is one number repeated at every step by construction.

**Dashboard.** `garch_multivariate_reg` has a `ModelDefinition` in `api/routes/models.py`. No capture is available.

### stoch_vol_reg()

Signature: `stoch_vol_reg(mean='constant', distribution='normal', return_type='none', engine='pymc')`. A stochastic volatility model: the log-variance follows its own AR(1) with its own shock, unlike GARCH. It needs the Bayesian extra (`pip install -e ".[bayes]"`); sampling is by NUTS, so the draws below are small to keep the run short.

```python
import numpy as np, pandas as pd
from py_parsnip import stoch_vol_reg

rng = np.random.default_rng(7)
n = 150
h = np.zeros(n)
for t in range(1, n):
    h[t] = 0.9 * h[t - 1] + 0.3 * rng.normal()
ret = np.exp(h / 2) * rng.normal(size=n)
df = pd.DataFrame({"date": pd.date_range("2021-01-01", periods=n, freq="D"), "ret": ret})

spec = stoch_vol_reg().set_engine("pymc", draws=200, tune=200, chains=2, random_seed=1, progressbar=False)
fit = spec.fit(df, "ret ~ date")
fut = pd.DataFrame({"date": pd.date_range(df.date.iloc[-1] + pd.Timedelta(days=1), periods=3, freq="D")})
print(fit.predict(fut, type="conf_int")[[".pred", ".pred_lower", ".pred_upper", ".pred_volatility"]].round(4))
```

```text
             .pred  .pred_lower  .pred_upper  .pred_volatility
2021-05-31 -0.0765      -1.2668       1.2859            0.5993
2021-06-01 -0.0386      -1.3151       1.2947            0.6314
2021-06-02 -0.0513      -1.2790       1.4297            0.6781
```

Sampling reported one divergence and an R-hat above 1.01 on some parameters, which is expected with 200 draws and 2 chains. Treat the numbers as an illustration of the call, not as an estimate. Use at least 4 chains and more draws for real work. The lower and upper columns are posterior predictive interval bounds.

**Dashboard.** `stoch_vol_reg` has a `ModelDefinition` in `api/routes/models.py`. No capture is available.

## Newly documented engines

### boost_tree(engine="hist_gradient")

sklearn's `HistGradientBoostingRegressor` (and classifier). The engine ignores arguments it does not support with a warning and supports `type="numeric"` prediction only.

```python
import numpy as np, pandas as pd
from py_parsnip import boost_tree
from py_yardstick import rmse, r_squared

rng = np.random.default_rng(4)
df = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200)})
df["y"] = 2 * df.x1 - df.x2 + rng.normal(scale=0.3, size=200)
train, test = df.iloc[:160], df.iloc[160:]

fit = boost_tree(trees=100, tree_depth=3, learn_rate=0.1, engine="hist_gradient").set_mode("regression").fit(train, "y ~ x1 + x2")
pred = fit.predict(test)[".pred"]
print(rmse(test["y"], pred))
print(r_squared(test["y"], pred))

# the stats frame of this engine carries no error metrics
_, coefs, stats = fit.evaluate(test).extract_outputs()
print(stats)
print("coefficient rows:", len(coefs))
```

```text
  metric     value
0   rmse  1.058284
      metric     value
0  r_squared  0.846149
  split       metric                          value
0         model_type                     boost_tree
1        model_class  HistGradientBoostingRegressor
coefficient rows: 0
```

**Observed limitation.** On this install the `stats` frame from `extract_outputs()` for this engine contains only `model_type` and `model_class` rows: no RMSE or R-squared, and the coefficient frame is empty. Compute error metrics from `predict()` with `py_yardstick` as above. I did not change the library.

### arima_boost(engine="hybrid_arima_lightgbm") and "hybrid_arima_catboost"

`arima_boost` has six registered engines: `hybrid_arima_{xgboost,lightgbm,catboost}` and `hybrid_auto_arima_{xgboost,lightgbm,catboost}`. The default is `hybrid_arima_xgboost`. The model docstring describes the strategy: fit ARIMA first, fit the booster on the ARIMA residuals, and add the two predictions. The LightGBM and CatBoost variants of the same spec were run on one seeded series:

```python
import numpy as np, pandas as pd
from py_parsnip import arima_boost

rng = np.random.default_rng(5)
n = 120
dates = pd.date_range("2015-01-01", periods=n, freq="MS")
x = rng.normal(size=n)
y = 10 + 0.05 * np.arange(n) + 2 * np.sin(np.arange(n) * 2 * np.pi / 12) + x + rng.normal(scale=0.3, size=n)
df = pd.DataFrame({"date": dates, "y": y, "x": x})

spec = arima_boost(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1, trees=50, engine="hybrid_arima_lightgbm").set_mode("regression")
fit = spec.fit(df, "y ~ date + x")
_, _, stats = fit.extract_outputs()
print(stats[(stats["split"] == "train") & stats["metric"].isin(["rmse", "mae"])])
```

```text
   split metric     value        model model_group_name   group
0  train   rmse  1.034666  arima_boost                   global
1  train    mae  0.634832  arima_boost                   global
```

```python
import numpy as np, pandas as pd
from py_parsnip import arima_boost

rng = np.random.default_rng(5)
n = 120
dates = pd.date_range("2015-01-01", periods=n, freq="MS")
x = rng.normal(size=n)
y = 10 + 0.05 * np.arange(n) + 2 * np.sin(np.arange(n) * 2 * np.pi / 12) + x + rng.normal(scale=0.3, size=n)
df = pd.DataFrame({"date": dates, "y": y, "x": x})
spec = arima_boost(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1, trees=50, engine="hybrid_arima_catboost").set_mode("regression")
fit = spec.fit(df, "y ~ date + x")
_, _, stats = fit.extract_outputs()
print(stats[(stats["split"] == "train") & stats["metric"].isin(["rmse", "mae"])][["split", "metric", "value"]])
```

```text
   split metric     value
0  train   rmse  1.101423
1  train    mae  0.658298
```

The two training errors differ (1.0347 and 1.1014 RMSE) because the boosters are different; this is one series and one seed, so it is not a ranking of the libraries. The `hybrid_prophet_lightgbm` and `hybrid_prophet_catboost` engines of `prophet_boost` need the `prophet` package, which is not installed in this environment. Those two engines are not executed here.

### recursive_reg(engine="skforecast_direct")

The direct strategy trains one model per horizon step; `steps=` is the trained horizon. The recursive engine is covered in Chapter 182.

```python
import numpy as np, pandas as pd
from py_parsnip import recursive_reg, linear_reg

rng = np.random.default_rng(8)
n = 120
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
y = 50 + 0.3 * np.arange(n) + 5 * np.sin(np.arange(n) * 2 * np.pi / 12) + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"date": dates, "y": y})

spec = recursive_reg(base_model=linear_reg(), lags=12, steps=3, engine="skforecast_direct").set_mode("regression")
fit = spec.fit(df, "y ~ date")
fut = pd.DataFrame({"date": pd.date_range(dates[-1] + pd.offsets.MonthBegin(), periods=3, freq="MS")})
print(fit.predict(fut))
```

```text
                .pred
date                 
2028-01-01  85.880814
2028-02-01  88.701809
2028-03-01  90.858123
```

`skforecast_multiseries` (one forecaster for several series, `series_col=` names the panel id) was not executed in this chapter.

### rule_fit(engine="xrf")

An xrf-style RuleFit: an XGBoost rule generator plus an L1 fit on the rules and the linear terms. The `xrf`-only arguments are `trees`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size` and `mtry`; passing them to the `imodels` engine raises an error.

```python
import numpy as np, pandas as pd
from py_parsnip import rule_fit

rng = np.random.default_rng(9)
df = pd.DataFrame({"x1": rng.normal(size=300), "x2": rng.normal(size=300)})
df["y"] = np.where(df.x1 > 0, 3.0, -1.0) + 0.5 * df.x2 + rng.normal(scale=0.3, size=300)

fit = rule_fit(trees=10, tree_depth=2, penalty=0.05, engine="xrf").set_mode("regression").fit(df, "y ~ x1 + x2")
print(fit.predict(df.head(3)))
_, coefs, _ = fit.extract_outputs()
print(coefs.head(6)[["variable", "coefficient"]])
```

```text
      .pred
0 -0.876888
1  2.531124
2 -0.947034
                                            variable  coefficient
0                                                 x1     0.000000
1                                                 x2     0.000000
2                         x1 < 0.0007678135298192501    -2.016349
3  x1 < 0.0007678135298192501 and x2 < 0.59656232...    -0.280199
4  x1 < 0.0007678135298192501 and x2 >= 0.5965623...    -0.000000
5                        x1 >= 0.0007678135298192501     0.012566
```

The first two rows are the linear terms (their lasso coefficients shrank to 0 here); the later rows are rules written as thresholds on `x1` and `x2`.

### chronos_reg(engine="brulee_chronos")

Signature: `chronos_reg(prediction_length=None, quantile_levels=None, model_id='amazon/chronos-2', revision=None, device=None, cache_dir=None, id_column=None, allow_download=False, engine='brulee_chronos')`. It needs the `chronos` extra and the checkpoint weights, and `allow_download` is `False` by default. It is not executed here. Chapter 182 explains why it is kept out of the catalogue and dashboard; the module docstring says it is library-only.

## Not executed in this chapter

| Item | Reason |
|---|---|
| `hybrid_prophet_lightgbm`, `hybrid_prophet_catboost` | `prophet` is not installed |
| `skforecast_multiseries` | not run in this pass |
| `chronos_reg` fit | needs the `chronos` extra and downloaded weights |
| `cubist_rules(neighbors>0)` warning | not run |
| `garch_multivariate_reg(type="dcc")` | only `ccc` was run |

## Related chapters

[Chapter 182](36-the-model-catalog-in-depth.md) (the catalogue in depth), [Chapter 184](208-refreshing-the-example-pages.md) (re-running the example pages), and the [Complete Model Reference](../quickstart/COMPLETE_MODEL_REFERENCE.md).
