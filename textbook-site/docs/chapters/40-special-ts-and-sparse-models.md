# Chapter 40: Special Time Series and Sparse Models

Chapter 21 is the forecasting tour. Chapter 36 catalogs every spec. `examples/43_new_models_demo.ipynb` covers quantile / CES / theta. These five specs were registered and tested with **no teaching notebook** until `_md/47-special-ts-and-sparse-models.ipynb`.

![Style A: Croston for intermittent demand, TBATS for two seasons, VARMAX when several y move together.](../images/style-a/sa_ch40_when_special.png)

## Learning Objectives

- Pick `window_reg` as a rolling-aggregate baseline (not a fitted dynamical model)
- Forecast intermittent demand with `croston_reg`
- Handle multiple seasonalities with `tbats_reg`
- Model several outcomes together with `varmax_reg` (`y1 + y2 ~ date`)
- Fit a sparse rule+linear model with `rule_fit().set_mode("regression")`

`statsforecast` and `imodels` are core pins and need no extras. Still wrap fits in `try/except` on a stripped install.

## When to reach for which

| Spec | Engine | Use when | Do not use when |
|---|---|---|---|
| `window_reg` | parsnip | You want last-N mean/median/weighted mean as a baseline | You need the forecast to *evolve* over the horizon; the window aggregate is computed once and **repeated** (flat path) |
| `croston_reg` | statsforecast | Many zeros (intermittent demand) | The series is dense and seasonal, so use ETS / TBATS / Theta |
| `tbats_reg` | statsforecast | Two or more seasonal periods | You only have a short monthly series and a single season, where ETS is cheaper |
| `varmax_reg` | statsmodels | Several *outcomes* drive each other | You have one outcome, which is ARIMA / VARMAX-with-one-y, the wrong mental model |
| `rule_fit` | imodels | You want linear terms plus extracted rules | You forget `.set_mode("regression")`; the factory ships `mode="unknown"` |

![When to reach for the special TS and sparse specs: window_reg is a flat rolling baseline; croston_reg for intermittent zeros; tbats_reg for multiple seasonalities; varmax_reg for several outcomes (y1 + y2 ~ date); rule_fit needs .set_mode('regression').](../images/ch40_special_ts_models.png)

```python
import numpy as np
import pandas as pd
from py_parsnip import window_reg, croston_reg, tbats_reg, varmax_reg, rule_fit
from py_workflows import workflow

rng = np.random.default_rng(2)
n = 48
date = pd.date_range("2021-01-01", periods=n, freq="MS")
season = 8 * np.sin(2 * np.pi * np.arange(n) / 12)
sales = 40 + 0.3 * np.arange(n) + season + rng.normal(0, 1.2, n)
ts = pd.DataFrame({
    "date": date,
    "sales": sales,
    "demand": rng.choice([0.0, 0.0, 0.0, 4.0, 7.0, 12.0], size=n),
    "y1": sales,
    "y2": 0.6 * sales + rng.normal(0, 2, n),
    "x1": rng.normal(0, 1, n),
})
ts["y"] = 1.5 * ts["x1"] + rng.normal(0, 0.3, n)
```

## `window_reg`: sliding window, not recursive ML

`recursive_reg` builds lags and fits an ML model. `window_reg` only aggregates the last `window_size` observations (`method="mean"` / `"median"` / `"weighted_mean"`). `window_size=None` is resolved from the data frequency at fit time. For `weighted_mean`, pass an explicit `window_size` so `weights` can match.

```python
fit_w = window_reg(window_size=6, method="mean").fit(ts, "sales ~ date")
out_w, _, stats_w = fit_w.extract_outputs()
print(stats_w.head())
```

`forecast(horizon=)` lives on **WorkflowFit**, not `ModelFit`:

```python
fit_fc = workflow().add_formula("sales ~ date").add_model(
    window_reg(window_size=6, method="mean")
).fit(ts)
print(fit_fc.forecast(horizon=3))
```

## `croston_reg` and `tbats_reg`

Croston splits demand size and inter-arrival. `method` is `"classic"`, `"optimized"`, or `"sba"`. `alpha` is ignored (with a warning) for `"optimized"`.

![Intermittent demand: most months are zero. A global mean sits too high on the zeros; a Croston-style level (schematic) tracks size / inter-arrival. Dense seasonal series belong on ETS / TBATS / Theta, not Croston.](../images/ch40_intermittent.png)

TBATS takes `seasonal_period` as a **list**. Turn ARMA / Box-Cox off on a short demo series.

```python title="Croston on sparse demand; TBATS on a seasonal series"
fit_c = croston_reg(method="classic").fit(ts, "demand ~ date")
fit_t = tbats_reg(
    seasonal_period=[12], use_arma_errors=False, use_box_cox=False, use_trend=True
).fit(ts, "sales ~ date")
```

## `varmax_reg`: more than one left-hand side

```python
fit_v = varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0, trend="c").fit(
    ts, "y1 + y2 ~ date"
)
print(fit_v.fit_data["n_outcomes"], fit_v.fit_data["outcome_names"])
```

Univariate `y ~ date` is the wrong contract. Exogenous columns belong on the right-hand side (`y1 + y2 ~ date + x1`) and then `forecast(horizon=)` needs `new_data`.

## `rule_fit`: set the mode

```python
fit_r = rule_fit(max_rules=8, tree_depth=3).set_mode("regression").fit(ts, "y ~ x1")
_, coef_r, stats_r = fit_r.extract_outputs()
```

> **Observed hole.** `rule_fit()` returns `mode="unknown"` and `fit()` raises `ValueError: Unsupported mode 'unknown'`. Always `.set_mode("regression")` (or `"classification"`). The coefficient table mixes original features and extracted rule strings.

## Related models (already taught elsewhere)

`auto_ces` / `auto_theta` / `quantile_reg`: `examples/43`. `dynamic_reg`: Chapter 41. Causal metalearners: Chapter 26 and `_md/49-causal-learners.ipynb`.

## Exercises

1. Compare `window_reg(window_size=3)` vs `window_size=12` on the same monthly series. Which is smoother, and why is the horizon still flat?
2. Fit `varmax_reg` with `y1 + y2 ~ date` and print `n_outcomes`. Then try `sales ~ date` and record the error.
3. Fit `rule_fit()` *without* `set_mode` and confirm the `unknown` error; then fix it.
