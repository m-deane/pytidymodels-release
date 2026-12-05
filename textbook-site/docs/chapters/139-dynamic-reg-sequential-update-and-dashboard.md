# Chapter 51: `dynamic_reg`, Sequential Bayesian Updating, and the Dashboard

Chapter 50 introduced the time-varying regression `dynamic_reg` and `ModelFit.update()` on tiny synthetic data. This chapter repeats both on the real `preem` file, measures how far an update lands from a full refit, shows the failure modes, and ends with the dashboard run of `dynamic_reg`. `preem` is monthly (57 rows, April 2020 to December 2024) with the target `target` and several crack-spread predictors. Requires the `[bayes]` extra.

## Learning Objectives

- Fit `dynamic_reg` on real data and read `coef_trace` against the last-step coefficient table
- Judge convergence of a latent-state model before reading it
- Forecast with future predictor values
- Update a fitted Bayesian model with a new batch and compare it with a full refit
- Update a hierarchical model that gains a new group
- Know the documented refusals: `dynamic_reg.update()`, SHAP on raw-path models

## A model whose coefficients walk

`dynamic_reg()` gives the intercept and every coefficient an independent Gaussian random walk. The formula keeps the usual form; the date column is required. Beyond the factory arguments (`prior_coef_drift`, `prior_sigma`, `trend`, `damped_trend`, `seasonal`, `seasonal_period`, `prior_level_drift`, `prior_trend_drift`, `prior_seasonal_drift`, `engine`), sampler settings such as `chains`, `draws`, `tune`, `target_accept` go through `set_engine("pymc", ...)`.

The first fit below is deliberately small (2 chains, 300 draws), the size Chapter 50 uses and the size of the dashboard capture at the end. It shows what an unconverged latent-state model looks like.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import py_bayes  # noqa: F401  (registers the pymc engines)
import py_parsnip as pp
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
train = pr.iloc[:-6]
formula = "target ~ mean_med_diesel_crack_input1_trade_month_lag2 + new_sweet_sr_margin"

spec = pp.dynamic_reg().set_engine("pymc", chains=2, draws=300, tune=300, progressbar=False, random_seed=0)
fit = workflow().add_formula(formula).add_model(spec).fit(train)

trace = fit.fit.fit_data["coef_trace"]
for name, path in trace.items():
    path = np.asarray(path)
    print(f"{name[:48]:48s} steps={len(path)} first={path[0]:7.2f} last={path[-1]:7.2f}")
_, coefs, stats = fit.extract_outputs()
print(coefs[["term", "estimate", "std_error"]].round(2).to_string(index=False))
s = stats.set_index("metric")["value"]
print({k: round(float(s[k]), 2) for k in ["max_rhat", "min_ess_bulk", "min_ess_tail"]})
```

```text
Intercept                                        steps=51 first=  88.28 last=  88.80
beta_mean_med_diesel_crack_input1_trade_month_la steps=51 first=  -0.16 last=  -0.52
beta_new_sweet_sr_margin                         steps=51 first=   1.53 last=   2.09
                                         term  estimate  std_error
                                    Intercept     88.80       7.70
mean_med_diesel_crack_input1_trade_month_lag2     -0.52       0.25
                          new_sweet_sr_margin      2.09       1.38
{'max_rhat': 1.75, 'min_ess_bulk': 3.16, 'min_ess_tail': 15.08}
```

`coef_trace` holds one value per month for each parameter (the posterior mean path); the coefficient table reports only the last step. The diagnostics line is the important one: with `max_rhat` far above 1.01 and a bulk ESS in single digits the chains disagree about the random walks, so the paths above are not a result. A latent-state model with one random walk per coefficient and 51 observations needs far more sampling than a linear regression.

## Standardise, then sample more

The raw-scale fit fails for a reason visible in the engine source. `prior_coef_drift` defaults to `half_cauchy(0.1)` and the intercept and each coefficient are Gaussian random walks started near zero (`pymc_dynamic_reg.py`), so on `target` with a mean near 106 the intercept walk would have to climb 100 units with innovation sizes of order 0.1. A larger run on the raw scale during the preparation of this chapter (4 chains, 800 draws, 1,000 tuning steps, `target_accept=0.95`, 3 minutes 48 seconds) still ended with `max_rhat` 1.84 and a bulk ESS of 9.6; that run is not repeated by a block here. Putting the outcome and predictors on a unit scale is the first fix. The block below z-scores `target` and both predictors with the training mean and sd, fits with 4 chains of 500 draws, and forecasts the 6 held-out months, transforming the forecast back to the original scale.

```python
import logging
import time
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import py_bayes  # noqa: F401
import py_parsnip as pp
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
cols = ["target", "mean_med_diesel_crack_input1_trade_month_lag2", "new_sweet_sr_margin"]
train, test = pr.iloc[:-6][["date"] + cols].copy(), pr.iloc[-6:][["date"] + cols].copy()
mu, sd = train[cols].mean(), train[cols].std()
ztrain, ztest = train.copy(), test.copy()
ztrain[cols], ztest[cols] = (train[cols] - mu) / sd, (test[cols] - mu) / sd
formula = "target ~ mean_med_diesel_crack_input1_trade_month_lag2 + new_sweet_sr_margin"

t0 = time.time()
spec = pp.dynamic_reg().set_engine("pymc", chains=4, draws=500, tune=500, progressbar=False, random_seed=0)
fit = workflow().add_formula(formula).add_model(spec).fit(ztrain)
print("fit seconds:", round(time.time() - t0))

s = fit.extract_outputs()[2].set_index("metric")["value"]
print({k: round(float(s[k]), 2) for k in ["max_rhat", "min_ess_bulk", "min_ess_tail"]})
for name, path in fit.fit.fit_data["coef_trace"].items():
    path = np.asarray(path)
    print(f"{name[:48]:48s} first={path[0]:6.2f} last={path[-1]:6.2f}")

fc = fit.forecast(new_data=ztest[["date"] + cols[1:]], conf_level=0.9)
back = fc[[".pred", ".pred_lower", ".pred_upper"]] * sd["target"] + mu["target"]
print(pd.concat([fc[["date"]], back], axis=1).round(1).to_string(index=False))
print("holdout rmse:", round(float(np.sqrt(np.mean((back[".pred"].to_numpy() - test["target"].to_numpy()) ** 2))), 1))
```

```text
fit seconds: 63
{'max_rhat': 1.28, 'min_ess_bulk': 11.26, 'min_ess_tail': 21.04}
Intercept                                        first= -0.13 last=  0.55
beta_mean_med_diesel_crack_input1_trade_month_la first= -0.37 last= -0.36
beta_new_sweet_sr_margin                         first=  0.05 last=  0.01
      date  .pred  .pred_lower  .pred_upper
2024-07-01  131.0         72.7        189.2
2024-08-01  130.1         70.5        189.7
2024-09-01  130.7         67.4        193.9
2024-10-01  129.2         61.4        197.1
2024-11-01  128.0         61.9        194.2
2024-12-01  128.5         64.0        193.1
holdout rmse: 16.0
```

Unit scale helps (`max_rhat` falls from about 1.8 to the value printed above) but it does not make the model converge on 51 observations: three random walks plus a noise term are weakly identified. Treat the printed paths and forecast as a demonstration of the mechanics. Forecasting holds the last estimated coefficients constant; the interval widens with the step because random-walk variance accumulates. The forecast needs the future predictor values, supplied here from the held-out rows (in practice those are themselves forecasts or scenarios). Options when a `dynamic_reg` will not converge: fewer time-varying terms (a plain `linear_reg` for the stable coefficients), tighter `prior_coef_drift`, `trend=True` (a local level and slope with data-scaled priors), more data, or a longer run. I did not test the last three.

## Sequential updating

```mermaid
flowchart LR
    A["fit on batch 1"] --> B["posterior mean and sd"]
    B --> C["moment-match into new priors"]
    D["batch 2 rows"] --> E["MCMC on batch 2 only"]
    C --> E
    E --> F["new ModelFit (n_updates = 1)"]
    A -.->|"left as it was"| G["original fit"]
```

`ModelFit.update(new_data)` absorbs a batch by moment-matching the current posterior into priors and sampling on the new rows only. It is implemented for the four `py_bayes` engines. The check below fits on the first 40 months, updates with the remaining 17, and compares both with a full refit on all 57 rows (same priors and settings).

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes  # noqa: F401
import py_parsnip as pp

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
batch1, batch2 = pr.iloc[:40], pr.iloc[40:]
spec = pp.linear_reg(engine="pymc").set_args(
    prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)",
    chains=2, draws=400, tune=400, progressbar=False, random_seed=4)
formula = "target ~ new_sweet_sr_margin"

fit1 = spec.fit(batch1, formula)
fit2 = fit1.update(batch2)
full = spec.fit(pr, formula)

for label, f in [("first 40 rows", fit1), ("updated with 17 more", fit2), ("full refit, 57 rows", full)]:
    c = f.extract_outputs()[1].set_index("term")
    print(f"{label:22s} n_obs={f.fit_data['n_obs']} n_updates={f.fit_data['n_updates']}  "
          f"intercept={c.loc['Intercept', 'estimate']:.1f}  slope={c.loc['new_sweet_sr_margin', 'estimate']:.2f} "
          f"(sd {c.loc['new_sweet_sr_margin', 'std_error']:.2f})")
print("first fit unchanged by update:", fit1.fit_data["n_updates"] == 0)
```

```text
first 40 rows          n_obs=40 n_updates=0  intercept=102.3  slope=3.46 (sd 1.64)
updated with 17 more   n_obs=57 n_updates=1  intercept=108.7  slope=2.54 (sd 1.47)
full refit, 57 rows    n_obs=57 n_updates=0  intercept=107.9  slope=3.04 (sd 1.33)
first fit unchanged by update: True
```

![Three normal densities for the slope: the first 40 rows centred near 3.5 and wide, the updated fit near 2.5, and the full refit near 3.0 and narrowest.](../images/ch139_sequential_update_slope.png)

*Real `preem` rows; each curve is a normal built from the printed posterior mean and standard deviation of the slope.*

The updated posterior moves toward the full-data answer but does not equal it: the slope after the update differs from the full refit by more than a posterior standard deviation fraction in this run (compare the printed values). An update is an approximation built on a moment-matched (normal) summary of the previous posterior. Use it for streaming batches and cheap refreshes, and do a periodic full refit.

## An update that adds a group

For `pymc_hierarchical`, groups seen before get their own moment-matched posterior and a brand-new group draws from the moment-matched population hyperprior. This block fits Germany, Italy and Norway, then updates with a batch that also contains Denmark.

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes  # noqa: F401
import py_parsnip as pp
from py_workflows import workflow

r0 = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
d = r0[r0["date"] >= "2016-01-01"][["date", "country", "refinery_kbd", "brent"]]
first = d[d["country"].isin(["Germany", "Italy", "Norway"])]
second = d[d["country"].isin(["Germany", "Italy", "Norway", "Denmark"]) & (d["date"] >= "2020-01-01")]

spec = pp.linear_reg(engine="pymc_hierarchical").set_args(
    prior_group_intercept_mean="normal(1000, 1000)", prior_group_intercept_sd="half_cauchy(1000)",
    prior_fixed_coefs="normal(0, 50)", prior_sigma="half_cauchy(300)",
    chains=2, draws=300, tune=300, progressbar=False, random_seed=2)
fit1 = workflow().add_formula("refinery_kbd ~ brent").add_model(spec).fit_global(first, group_col="country")
fit2 = fit1.update(second)
for label, f in [("fit", fit1), ("updated", fit2)]:
    c = f.extract_outputs()[1]
    c = c[c["term"] == "Intercept"]
    print(label, dict(zip(c["group"], c["estimate"].round(0))))
```

```text
fit {'Germany': 1736.0, 'Italy': 1217.0, 'Norway': 213.0}
updated {'Germany': 1696.0, 'Italy': 1151.0, 'Norway': 223.0, 'Denmark': 107.0}
```

Two honest limits: the update uses 300 draws on 2 chains here, so read the numbers as a mechanism demonstration, not as converged estimates; and Denmark's intercept comes from the population hyperprior plus its 24 new rows.

## What is refused

```python
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pandas as pd
import py_bayes  # noqa: F401
import py_parsnip as pp
from py_workflows import workflow

pr = pd.read_csv("_md/__data/preem.csv", parse_dates=["date"])
train = pr.iloc[:-6]
formula = "target ~ new_sweet_sr_margin"
dyn = workflow().add_formula(formula).add_model(
    pp.dynamic_reg().set_engine("pymc", chains=1, draws=60, tune=60, progressbar=False, random_seed=0)).fit(train)

for label, call in [
    ("dynamic_reg.update", lambda: dyn.fit.update(pr.tail(8))),
    ("sklearn linear_reg.update", lambda: pp.linear_reg().fit(train, formula).update(pr.tail(8))),
    ("dynamic_reg explain (SHAP)", lambda: dyn.explain(train)),
]:
    try:
        call()
        print(label, "-> no error")
    except Exception as exc:
        print(f"{label} -> {type(exc).__name__}: {str(exc).splitlines()[0][:150]}")
```

```text
dynamic_reg.update -> NotImplementedError: Sequential updating is not supported by the 'pymc' engine for model type 'dynamic_reg'. Supported: linear_reg (pymc / pymc_hierarchical), poisson_baye
sklearn linear_reg.update -> NotImplementedError: Sequential updating is not supported by the 'sklearn' engine for model type 'linear_reg'. Supported: linear_reg (pymc / pymc_hierarchical), poisson_ba
dynamic_reg explain (SHAP) -> NotImplementedError: SHAP explanation is not supported for raw-path time-series engines (model_type='dynamic_reg'). The forge() preprocessing contract required by SHAP doe
```

The refusals are by design: a time-varying coefficient path has no cheap sequential update, and SHAP needs the `forge()` contract that raw-path models do not satisfy. Use `fit.sensitivity(method="pfi")` on raw-path time series fits.

## When to use `dynamic_reg`

| Use it when | Do not use it when |
|---|---|
| The relationship (elasticity, pass-through) drifts over time | The relationship is stable: `linear_reg` is cheaper and better identified |
| You want a posterior over the whole coefficient path | You need a fast refit or sequential updates |
| You can afford thousands of draws | You have few observations per coefficient: the paths are weakly identified |

## Dashboard

A `dynamic_reg` run is submitted from Build & Execute like any other model. The catalogue's `draws`, `chains`, `tune` and `target_accept` fields are sampler knobs, not `dynamic_reg()` arguments; the backend routes them through `ModelSpec.set_args()` (`ENGINE_EXTRA_ARGS["dynamic_reg"]` in `workflow_executor.py`). The catalogue's run used `preem` with 300 draws, 300 tune and 2 chains, which is the unconverged setting shown above; its Model Details coefficients page lists the last-step snapshot.

![Model Details for the dynamic_reg run on preem: diagnostics and the Model Coefficients table (last time step).](../images/dash/dash_details_dynamic_reg_coefficients.png)

That capture is real, but the settings behind it are small, so read its coefficient table as a demonstration of the page, not a finding. Two limits recorded while capturing: the Forecast tab answered "No real forecast available" for this run because the PyMC workflow could not be pickled (`'functools.partial' object has no attribute '__name__'` in the server log), and SHAP for PyMC models is refused by the interpret route with a 422. The dashboard has no control for `update()`: sequential updating is a library feature only.

## Exercises

1. Refit the sequential-update comparison with `draws=1000` and report whether the gap between the updated and full-refit slopes shrinks.
2. Add `trend=True` to `dynamic_reg` and print the keys of `coef_trace`.
3. Split `preem` into three batches and update twice. Assert `n_updates` goes 0, 1, 2.
