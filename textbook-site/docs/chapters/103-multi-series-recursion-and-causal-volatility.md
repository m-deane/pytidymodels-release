# Chapter 42: One recursive forecaster for many series, and causal one-step volatility

Two features here appear in no earlier chapter. They are unrelated in subject and share one theme: each changes what a fitted object means, and reading the result the old way gives wrong conclusions.

The first is the `skforecast_multiseries` engine of `recursive_reg`. Chapter 182 fits `recursive_reg` to one series with the `skforecast` engine, and Chapter 44 fits one model per group with `fit_nested`. The multi-series engine fits a single lag model to every series of a stacked panel at once. Its output looks like a per-group forecast, and it is not one.

The second is the in-sample variance of `stoch_vol_reg`. Chapter 47 introduces the stochastic volatility model but does not fit it. Here it is fitted, and the chapter shows why its in-sample `conditional_variance` is a one-step-ahead forecast from a particle filter and not the smoothed latent state, and how much the smoothed state would flatter the model.

## Learning Objectives

- Name the three engines of `recursive_reg` and say what each one fits
- Fit one `skforecast_multiseries` model to a stacked panel and read its long prediction frame
- State what `new_data` does and does not control at predict time, and what the engine leaves empty in `extract_outputs()`
- Compare the pooled model with `fit_nested`, and explain why it does not replace per-series fits
- Explain why a smoothed volatility state looks ahead, and what `one_step_variance()` computes instead
- Fit `stoch_vol_reg` quickly and reproducibly, compare smoothed and one-step variance on the same series, and set `filter_draws` / `filter_particles`

## A small panel

The panel has four stores and 120 days. Every store has a weekly cycle and AR(1) noise. The levels differ a lot (20 to 80), which matters later. The last 14 days of each store are the test set.

```python
import inspect, logging, warnings
import numpy as np, pandas as pd
from py_parsnip import recursive_reg, linear_reg, rand_forest, stoch_vol_reg
from py_parsnip.engine_registry import list_engines
from py_workflows import workflow

warnings.simplefilter("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
SEED = 103
rng = np.random.default_rng(SEED)
n = 120
dates = pd.date_range("2024-01-01", periods=n, freq="D")
stores = {"north": (50, 0.6, 5), "south": (80, 0.8, 8), "east": (35, 0.5, 4), "west": (20, 0.3, 2)}
frames = []
for store, (level, phi, amp) in stores.items():
    e = rng.normal(0, 1, n)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = phi * ar[t - 1] + e[t]
    sales = level + amp * np.sin(2 * np.pi * np.arange(n) / 7) + ar
    promo = rng.integers(0, 2, n).astype(float)
    frames.append(pd.DataFrame({"date": dates, "store": store, "promo": promo, "sales": sales}))
panel = pd.concat(frames, ignore_index=True)
train = panel[panel["date"] < "2024-04-16"]
test = panel[panel["date"] >= "2024-04-16"]

def rmse_by_store(pred):   # pred: date index, 'store' and '.pred' columns
    m = pred.rename_axis("date").reset_index().merge(test, on=["date", "store"])
    return {k: round(float(np.sqrt(np.mean((g[".pred"] - g["sales"]) ** 2))), 2) for k, g in m.groupby("store")}

def show(label, call):     # run a call and print the first sentence of the error it raises
    try:
        call()
        print(f"{label}: no error")
    except Exception as e:
        print(f"{label}: {type(e).__name__}: {str(e).splitlines()[0].split('. ')[0]}")

print(train.shape, test.shape)
print(train.groupby("store", sort=False)["sales"].mean().round(1).to_dict())
```

```text
(424, 4) (56, 4)
{'north': 49.9, 'south': 80.4, 'east': 34.9, 'west': 20.0}
```

## Three engines, one model type

`recursive_reg` has one signature and three registered engines.

| Engine | skforecast class | What is fitted | Extra argument |
|---|---|---|---|
| `skforecast` (default) | `ForecasterRecursive` | One model on one series. It predicts one step, feeds the prediction back as a lag, and repeats | none |
| `skforecast_direct` | `ForecasterDirect` | One series, one separate model per step of the horizon. No prediction is fed back | `steps=`, the horizon trained |
| `skforecast_multiseries` | `ForecasterRecursiveMultiSeries` | One recursive model on every series of a panel | `series_col=`, the panel id column |

Chapter 182 lists `skforecast` as the only registered engine, which was true when it was written; the block below prints the current list from the registry. The two single-series engines take one series at a time. Here they forecast the `north` store:

```python
print(inspect.signature(recursive_reg))
eng = list_engines()
print(eng.loc[eng["model_type"] == "recursive_reg", "engine"].tolist())
north_train, north_test = train[train["store"] == "north"], test[test["store"] == "north"]
for engine, extra in [("skforecast", {}), ("skforecast_direct", {"steps": 14})]:
    pred = recursive_reg(linear_reg(), lags=7, engine=engine, **extra).fit(north_train, "sales ~ date").predict(north_test)
    err = float(np.sqrt(np.mean((pred[".pred"].to_numpy() - north_test["sales"].to_numpy()) ** 2)))
    print(f"{engine:18s} rows={len(pred)}  rmse={err:.2f}")
try:
    recursive_reg(linear_reg(), lags=7, steps=7, engine="skforecast_direct").fit(north_train, "sales ~ date").predict(north_test)
except ValueError as e:
    print("ValueError:", e)
```

```text
(base_model: py_parsnip.model_spec.ModelSpec, lags: Union[int, List[int], NoneType] = None, differentiation: Optional[int] = None, steps: Optional[int] = None, series_col: Optional[str] = None, engine: str = 'skforecast') -> py_parsnip.model_spec.ModelSpec
['skforecast', 'skforecast_direct', 'skforecast_multiseries']
skforecast         rows=14  rmse=1.73
skforecast_direct  rows=14  rmse=1.51
ValueError: ForecasterDirect was trained for 7 steps; requested 14. Refit with steps>= the forecast horizon.
```

The direct engine can only predict as far as it was trained: 14 steps from a 7-step forecaster raises. The recursive engines have no such limit, because each step reuses the same one-step model.

## One model for the whole panel

To use the multi-series engine, pass the stacked frame and name the id column with `series_col`. The formula is the same as for the single-series engine: outcome on the left, the date column on the right. `predict` takes a frame of future rows.

```python
ms_spec = recursive_reg(linear_reg(), lags=7, series_col="store", engine="skforecast_multiseries")
ms_fit = ms_spec.fit(train, "sales ~ date")
fc = ms_fit.fit_data["forecaster"]
print(type(fc).__name__, "| series:", ms_fit.fit_data["series_ids"])
print("features:", list(fc.X_train_features_names_out_))
ms_pred = ms_fit.predict(test)
print(ms_pred.shape, list(ms_pred.columns), type(ms_pred.index).__name__)
print(ms_pred.head(5).round(2))
print(rmse_by_store(ms_pred))
outputs, coefs, stats = ms_fit.extract_outputs()
print(outputs.shape, "| fitted values filled:", int(outputs["fitted"].notna().sum()), "| has a store column:", "store" in outputs.columns)
print(outputs[["date", "actuals", "fitted", "split"]].head(2).round(2).to_string(index=False))
print(stats[stats["metric"].isin(["rmse", "n_obs_train", "lags"])][["split", "metric", "value"]].to_string(index=False))
print("coefficient rows:", coefs["variable"].tolist())
print("sum of lag coefficients:", round(float(coefs.loc[coefs["variable"].str.startswith("lag_"), "coefficient"].sum()), 3))
print("estimator coefficient on _level_skforecast:", round(float(fc.estimator.coef_[-1]), 3))
```

```text
ForecasterRecursiveMultiSeries | series: ['north', 'south', 'east', 'west']
features: ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5', 'lag_6', 'lag_7', '_level_skforecast']
(56, 2) ['store', '.pred'] DatetimeIndex
            store  .pred
2024-04-16   east  38.77
2024-04-16  north  52.95
2024-04-16  south  89.44
2024-04-16   west  20.61
2024-04-17   east  39.11
{'east': 0.73, 'north': 2.04, 'south': 3.74, 'west': 1.28}
(424, 9) | fitted values filled: 396 | has a store column: False
 date  actuals  fitted split
    0    50.00     NaN train
    1    52.63     NaN train
split      metric     value
train        rmse  1.246269
train n_obs_train       424
             lags         7
coefficient rows: ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_5', 'lag_6', 'lag_7', '_level_skforecast', 'Intercept']
sum of lag coefficients: 1.002
estimator coefficient on _level_skforecast: 0.006
```

The first half of the output describes the model and its forecasts. There is one regression. Its training matrix stacks the lag rows of all four series and adds one column, `_level_skforecast`, which is the series id encoded as an integer (skforecast's default ordinal encoding). The lag coefficients are shared by every store. The only thing that differs between stores is that one integer. The prediction frame is long: one row per series per step. The index holds the forecast date and has no name, so name it before you merge or pivot (`rmse_by_store` does this with `rename_axis("date")`). `store` holds the series id as a string, and rows are ordered by date and then by series id. Only `type="numeric"` is supported, so this engine gives no intervals.

![Four panels, one per store, each with the last 28 training days in grey, the 14 test days in black and the recursive forecast in orange. The forecast follows the weekly cycle in every store. Test RMSE is 2.04 for north, 3.74 for south, 0.73 for east and 1.28 for west.](../images/ch103_multiseries_forecasts.png)

Figure: `ms_pred` from the single multi-series fit against the test rows of each store. One regression reproduces the weekly swing of all four stores at their own levels.

### What `new_data` controls

This is the first trap. For a model without exogenous regressors the engine reads two things from `new_data`. The largest number of rows any series has in it becomes the horizon. The series ids choose which series are forecast, and an id that was not trained on raises `ValueError`. The dates are not used: the forecast always starts on the step after the last training date.

```python
later = test[test["date"] >= "2024-04-25"]            # 5 days per store, starting 9 days after training ends
p_later = ms_fit.predict(later)
print("asked for dates from", later["date"].min().date(), "-> got", p_later.index.min().date(), "to", p_later.index.max().date())
p_one = ms_fit.predict(test[test["store"] == "north"])   # only one store asked for
print("asked for north only -> got", p_one["store"].unique().tolist(), p_one.shape)
try:
    ms_fit.predict(test[test["store"] == "north"].assign(store="central"))   # a store never seen in training
except ValueError as err:
    print("asked for 'central'  ->", type(err).__name__ + ":", str(err).split(". ")[0])
```

```text
asked for dates from 2024-04-25 -> got 2024-04-16 to 2024-04-20
asked for north only -> got ['north'] (14, 2)
asked for 'central'  -> ValueError: skforecast_multiseries cannot predict series ['central']: they were not in the training data
```

> **Warning:** A request for dates that leave a gap after training does not raise. You get the next `k` steps for the series named in `new_data`, where `k` is the largest per-series row count in it, so check the dates of the result against the dates you asked for. Without the `store` column in `new_data`, every trained series comes back. An unknown series id raises.

### What `extract_outputs()` holds

The second half of the output above comes from `extract_outputs()`. `outputs` has one row per training row of the stacked panel, with `actuals` filled. `fitted` holds the one-step-ahead in-sample values. The first 7 rows of each series are NaN because a row needs 7 lags before it can be fitted, which leaves 396 of 424 filled. The train `rmse`, `mae`, `mape` and `r_squared` rows are computed from those rows. They are one-step-ahead errors on data the model was fitted to, so they are smaller than a multi-step holdout error (train RMSE 1.25 here; the 14-step test RMSE per store is 0.73 to 3.74). Its `date` column is a row position, not a date, and there is no `store` column; the rows follow the series order in `fit_data["series_ids"]`. `coefs` has one row per column the estimator was fitted on, in the estimator's order, and then the intercept: the lags, `_level_skforecast` and any exogenous regressor. For a tree base model the same rows hold feature importances.

## Pooled or per series

A linear model with shared lag coefficients and one integer for the store has to explain series at levels 20, 35, 50 and 80 with the same equation. skforecast warns about this when it fits. The warning is silenced at the top of this chapter, so the block below records it first.

Per-series fitting of `recursive_reg` goes through `fit_nested` (Chapter 44). Its formula is different: `fit_nested` moves the date column into the index before it fits each group, so the right-hand side is `1`, not `date`.

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ms_spec.fit(train, "sales ~ date")
print([str(w.message).split(". ")[0] for w in caught if type(w.message).__name__ == "DataTransformationWarning"][0])

results = {"pooled linear": rmse_by_store(ms_pred)}
pooled = dict(lags=7, series_col="store", engine="skforecast_multiseries")
diff_spec = recursive_reg(linear_reg(), differentiation=1, **pooled)
results["pooled linear, differenced"] = rmse_by_store(diff_spec.fit(train, "sales ~ date").predict(test))
rf_spec = recursive_reg(rand_forest(trees=100).set_mode("regression"), **pooled)
results["pooled random forest"] = rmse_by_store(rf_spec.fit(train, "sales ~ date").predict(test))
nested = workflow().add_formula("sales ~ 1").add_model(recursive_reg(linear_reg(), lags=7)).fit_nested(train, group_col="store")
nested_pred = nested.predict(test)
print(type(nested).__name__, nested_pred.shape, list(nested_pred.columns))
nested_pred = nested_pred.assign(date=dates[-14:][nested_pred.groupby("store").cumcount()]).set_index("date")
results["fit_nested linear (4 models)"] = rmse_by_store(nested_pred)
table = pd.DataFrame(results).T[list(stores)]
table["mean"] = table.mean(axis=1).round(2)
print(table.to_string())
```

```text
When using a linear model, it is recommended to use a transformer_series to ensure all series are in the same scale
NestedWorkflowFit (56, 2) ['.pred', 'store']
                              north  south  east  west  mean
pooled linear                  2.04   3.74  0.73  1.28  1.95
pooled linear, differenced     2.03   3.48  0.77  1.24  1.88
pooled random forest           1.54   2.46  0.92  1.32  1.56
fit_nested linear (4 models)   1.73   1.80  0.67  1.31  1.38
```

Read the `south` column first. It is the highest-level series, and the pooled linear model misses it by about twice as much as the per-series model does (3.74 against 1.80). The shared lag coefficients sum to 1.002 and the store integer carries a coefficient of 0.006, so the pooled equation is close to "tomorrow is a weighted average of the last week" for every store. It cannot hold four different levels and four different seasonal amplitudes. Differencing helps a little. A random forest can split on the level and recovers much of the gap on `south`. On this panel, with 106 training days per store and clearly different dynamics, four separate models have the lowest mean error. The engine does not expose skforecast's `transformer_series`, so the warning's advice cannot be followed through `recursive_reg`. The choices are the ones in the table: difference, use a tree base model, or fit per series.

The engine therefore does not replace `fit_nested`, and its source file says the same in its first lines. The two answer different questions:

| | `skforecast_multiseries` | `fit_nested` |
|---|---|---|
| Models fitted | 1 | 1 per group |
| What is shared across series | Every coefficient | Nothing |
| Result object | `ModelFit` | `NestedWorkflowFit` (`NestedModelFit` from `spec.fit_nested`) |
| In-sample fitted values and train metrics | One-step-ahead, pooled over series | Per group |
| Exogenous regressors | Used, one coefficient shared by all series (`sales ~ promo + date`) | Used, one coefficient per group (`sales ~ promo`) |
| Formula for `recursive_reg` | `sales ~ date` | `sales ~ 1` |

The case for the multi-series engine is a panel of many short series with similar dynamics, where one series alone cannot support a lag model. The case for `fit_nested` is the one above: enough history per series, different dynamics, or a need for per-group outputs such as residuals and coefficients (Chapter 44).

`fit_global` (Chapter 44) is the pooled option for ordinary regression models. It does not work with `recursive_reg`: the single-series engine needs unique dates, and a stacked panel repeats each date once per store. The multi-series engine is the pooled route for this model type.

## Errors and silent defaults

```python
multi = dict(lags=7, engine="skforecast_multiseries")
show("no series_col", lambda: recursive_reg(linear_reg(), **multi).fit(train, "sales ~ date"))
show("series_col not in data", lambda: recursive_reg(linear_reg(), series_col="shop", **multi).fit(train, "sales ~ date"))
show("one series only", lambda: ms_spec.fit(north_train, "sales ~ date"))
show("rows not in date order", lambda: ms_spec.fit(train.sample(frac=1, random_state=0), "sales ~ date"))
show("type='conf_int'", lambda: ms_fit.predict(test, type="conf_int"))
show("unknown series at predict", lambda: ms_fit.predict(test.assign(store="central")))
show("unknown engine", lambda: recursive_reg(linear_reg(), engine="sklearn").fit(north_train, "sales ~ date"))
single = workflow().add_formula("sales ~ 1").add_model(recursive_reg(linear_reg(), lags=7))
show("fit_global", lambda: single.fit_global(train, group_col="store"))
show("fit_nested with 'sales ~ date'", lambda: workflow().add_formula("sales ~ date").add_model(
    recursive_reg(linear_reg(), lags=7)).fit_nested(train, group_col="store"))
with_promo = ms_spec.fit(train, "sales ~ promo + date")
print("exog_vars:", with_promo.fit_data["exog_vars"],
      "| same forecasts as without promo:", bool(np.allclose(with_promo.predict(test)[".pred"], ms_pred[".pred"])))
single_default = recursive_reg(linear_reg()).fit(north_train, "sales ~ date")
multi_default = recursive_reg(linear_reg(), series_col="store", engine="skforecast_multiseries").fit(train, "sales ~ date")
print("default lags: skforecast =", single_default.fit_data["lags"], "| skforecast_multiseries =", multi_default.fit_data["lags"])
```

```text
no series_col: ValueError: engine 'skforecast_multiseries' requires series_col (the panel id column)
series_col not in data: ValueError: skforecast_multiseries requires series_col 'shop' in the data
one series only: ValueError: skforecast_multiseries needs at least two series
rows not in date order: ValueError: If `series` is a dictionary, all series must have a Pandas RangeIndex or DatetimeIndex with the same step/frequency
type='conf_int': ValueError: skforecast_multiseries supports type='numeric' only, got 'conf_int'
unknown series at predict: ValueError: skforecast_multiseries cannot predict series ['central']: they were not in the training data
unknown engine: ValueError: No engine registered for model_type='recursive_reg', engine='sklearn'
fit_global: ValueError: cannot reindex on an axis with duplicate labels
fit_nested with 'sales ~ date': RuntimeError: fit_nested() failed: No groups were successfully fitted out of 4 total groups.
exog_vars: ['promo'] | same forecasts as without promo: False
default lags: skforecast = 7 | skforecast_multiseries = 1
```

The missing `series_col` is caught at fit time; the spec builds without it. Shuffled rows fail inside skforecast because the engine does not sort within a series, so sort by series and date first. The `fit_nested` failure lists each group with the reason `"None of [Index(['date'], dtype='str')] are in the [columns]"`: the date is already the index.

The last two lines raise nothing. Non-date columns on the right of the formula are exogenous regressors, for the multi-series engine as for the `skforecast` engine (Chapter 182). The fit records them in `fit_data["exog_vars"]`, and `predict` then needs those columns and the `store` column in `new_data`; leaving one out raises `ValueError: Missing columns in new_data`. And the `recursive_reg` docstring says `lags=None` resolves to about one seasonal cycle of the data frequency, which holds for `skforecast` only.

Always pass `lags=` to the multi-series engine. Its exogenous coefficient is shared by every series, so use `fit_nested` when the effect of a regressor differs between series.

## Stochastic volatility: which variance is in-sample?

Chapter 46 fits `garch_reg` and scores its variance with QLIKE. Chapter 47 writes down the stochastic volatility (SV) model: the return is `r_t = mu + exp(h_t / 2) * z_t`, and the log-variance follows `h_t = mu_h + phi * (h_{t-1} - mu_h) + sigma_h * eta_t`.

In a GARCH model the variance at `t` is a function of returns up to `t-1`. Once the parameters are fixed, the in-sample conditional variance is a one-step-ahead forecast by construction. An SV model is different. The log-variance `h_t` is a latent state with its own shock, and MCMC samples the whole path `h_1..h_n` given all the returns `r_1..r_n`. The posterior mean of `h_t` is therefore a **smoothed** estimate: it knows `r_t` itself and every later return. That is the right answer to "what was volatility on day `t`, looking back?". It is the wrong quantity to score as a forecast. If day `t` has a large return, the smoothed variance for day `t` is already high, because the sampler saw that return. A QLIKE or an interval computed from it looks better than anything you could have had on day `t-1`.

`stoch_vol_reg` therefore reports two different things:

| Where | Quantity | Returns used |
|---|---|---|
| `conditional_variance` and `conditional_volatility` in `outputs`, `fit_data["cond_var"]`, `fit_data["fitted_sd"]`, the train `qlike` row, in-sample `predict` | One-step-ahead mean of `exp(h_t)` given `r_1..r_{t-1}` | Before `t` only |
| `log_variance` in `outputs` (`fit_data["extra_outputs"]["log_variance"]`) | Smoothed posterior mean of `h_t` | All of them |

The one-step values come from `one_step_variance()` in `py_parsnip/engines/pymc_stoch_vol.py`. For each of a subsample of posterior parameter draws it runs a bootstrap particle filter. A cloud of particles for `h_{t-1}` is moved one step through the AR(1) equation and the expected `exp(h_t)` is recorded. Only then are the particles reweighted by the return at `t` and resampled. The result is averaged over the draws. Row 0 has no past, so it uses the stationary mean `exp(mu_h + sigma_h^2 / (2 (1 - phi^2)))`. The parameter draws themselves still come from the full sample, as a GARCH maximum-likelihood fit does.

### A small, seeded fit

The series is 150 simulated returns from an SV process, so the true variance is known. The engine arguments ride on the spec through `set_engine`. `random_seed` fixes both the sampler and the particle filter.

```python
rng = np.random.default_rng(SEED)
n_sv = 150
h_true = np.zeros(n_sv)
h_true[0] = -0.5
shock = rng.normal(0, 0.35, n_sv)
for t in range(1, n_sv):
    h_true[t] = -0.5 + 0.95 * (h_true[t - 1] + 0.5) + shock[t]
ret = np.exp(h_true / 2) * rng.standard_normal(n_sv)
returns = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=n_sv), "ret": ret})

print(inspect.signature(stoch_vol_reg))
sv_spec = stoch_vol_reg(mean="zero").set_engine("pymc", draws=200, tune=200, chains=2, random_seed=SEED)
sv_fit = sv_spec.fit(returns, "ret ~ date")

sv_out, sv_coefs, sv_stats = sv_fit.extract_outputs()
print(sv_coefs[["term", "estimate", "lower_ci", "upper_ci"]].round(2).to_string(index=False))
```

```text
(mean: str = 'constant', distribution: str = 'normal', return_type: str = 'none', engine: str = 'pymc') -> py_parsnip.model_spec.ModelSpec
   term  estimate  lower_ci  upper_ci
   mu_h     -0.41     -1.51      0.41
    phi      0.93      0.82      0.99
sigma_h      0.39      0.22      0.62
```

200 draws on 2 chains keeps this chapter fast. It is too few for real work: check the `max_rhat`, `min_ess_bulk` and `n_divergences` rows of `sv_stats` before you trust a posterior (Chapter 48). The first fit in a session also compiles the model, which takes most of the time. The simulation used `mu_h = -0.5`, `phi = 0.95` and `sigma_h = 0.35`; all three sit inside the intervals. The fit is seeded, but the second decimal of the posterior numbers still moves with the machine and library versions (an earlier run of this block printed `mu_h` -0.39 and a train QLIKE of 0.851); the conclusions below do not depend on it. `mean="zero"` drops the constant from the return equation, so the coefficient table has the three volatility parameters only. PyMC engines name the columns `term` / `estimate`, not `variable` / `coefficient`.

### Smoothed against one-step on the same series

Both quantities are in the outputs frame. `log_variance` is on the log scale, so exponentiate it to compare. The block prints the days around the largest return, then scores each variance series with QLIKE (`mean(log v + r^2 / v)`, lower is better), the loss used in Chapter 46.

```python
one_step = sv_out["conditional_variance"].to_numpy()
smoothed = np.exp(sv_out["log_variance"].to_numpy())

big = int(np.argmax(np.abs(ret[20:]))) + 20             # the largest return after the first 20 days
view = pd.DataFrame({"ret": ret, "true_var": np.exp(h_true), "one_step": one_step, "smoothed": smoothed})
print(view.iloc[big - 2: big + 3].round(2).to_string())
qlike = lambda v: round(float(np.mean(np.log(v) + ret ** 2 / v)), 3)
print("qlike: one-step", qlike(one_step), "| true variance", qlike(np.exp(h_true)), "| smoothed", qlike(smoothed))
print("train qlike row:", round(float(sv_stats.loc[sv_stats["metric"] == "qlike", "value"].iloc[0]), 3))
print("fitted_sd is the one-step sd:", bool(np.allclose(sv_fit.fit_data["fitted_sd"], np.sqrt(one_step))))
ins = sv_fit.predict(returns.iloc[:3], type="conf_int")
print("in-sample interval half-width / one-step sd:", ((ins[".pred_upper"] - ins[".pred"]) / np.sqrt(one_step[:3])).round(2).tolist())
```

```text
      ret  true_var  one_step  smoothed
121 -1.79      2.23      1.03      1.92
122  1.87      2.76      1.50      2.26
123  3.10      4.00      1.88      2.58
124 -1.00      3.01      3.06      2.28
125  0.69      3.79      2.66      2.16
qlike: one-step 0.848 | true variance 0.641 | smoothed 0.505
train qlike row: 0.848
fitted_sd is the one-step sd: True
in-sample interval half-width / one-step sd: [1.96, 1.96, 1.96]
```

Day 123 has the largest return in this stretch, 3.10. The one-step variance for that day is 2.04, about half the true variance: nothing before day 123 said that a move of this size was coming. It reacts on day 124, after the return has been seen. The smoothed column is already near 2 on day 121, when the one-step value is 1.10. It rose early because the sampler conditioned on the returns of days 122 and 123. No forecaster standing at day 120 had them.

The smoothed state scores 0.505, which is better than the true variance that generated the data (0.641). No forecast can beat the true conditional variance in expectation, so a score below it is the mark of look-ahead. The one-step value, 0.848, is what the model could have delivered in real time with these parameters, and it is the number in the train `qlike` row. When you compare an SV fit with a GARCH fit in-sample, this is the like-for-like number. In-sample `predict` uses the same one-step values, so its 95% intervals are 1.96 one-step standard deviations wide on each side.

![The true variance of the simulated returns with the smoothed SV state and the causal one-step variance; the smoothed line follows the true path more closely and the one-step line trails it.](../images/ch103_sv_smoothed_vs_one_step.png)

*150 simulated returns from the SV process above (seed 103), 200 draws on 2 chains. The one-step line reacts after each burst of volatility; the smoothed line has already seen it.*

### The filter is causal: a direct check

`one_step_variance` can be called without a fit. It takes mean-model residuals per draw (shape draws by time) and one value of each parameter per draw. The check below runs it twice with the same seed. The second run multiplies every residual from position 100 onward by 5. If the filter is causal, positions 0 to 100 must not change at all, because position `t` uses residuals before `t` only.

```python
from py_parsnip.engines.pymc_stoch_vol import one_step_variance

print(inspect.signature(one_step_variance))
D = 20
mu_d, phi_d, sig_d = np.full(D, -0.5), np.full(D, 0.95), np.full(D, 0.35)
resid = np.tile(ret, (D, 1))
base = one_step_variance(resid, mu_d, phi_d, sig_d, None, 200, 7)
shocked = resid.copy()
shocked[:, 100:] *= 5
alt = one_step_variance(shocked, mu_d, phi_d, sig_d, None, 200, 7)

print("positions 0..100 identical:", bool(np.array_equal(base[:101], alt[:101])))
print("positions 101.. identical:", bool(np.array_equal(base[101:], alt[101:])))
print("row 0:", round(float(base[0]), 4), "| stationary mean:", round(float(np.exp(-0.5 + 0.35 ** 2 / (2 * (1 - 0.95 ** 2)))), 4))
```

```text
(resid_z: numpy.ndarray, mu_h: numpy.ndarray, phi: numpy.ndarray, sigma_h: numpy.ndarray, nu: Optional[numpy.ndarray], n_particles: int, seed: Optional[int]) -> numpy.ndarray
positions 0..100 identical: True
positions 101.. identical: False
row 0: 1.1368 | stationary mean: 1.1368
```

The shock at position 100 first shows at position 101. Row 0 equals the stationary mean, since all 20 draws share the same parameters here. The inputs are on the engine's standardised scale; the engine multiplies the result by the squared scale of the returns.

### `filter_draws` and `filter_particles`

Two engine arguments size the filter, both defaulting to 200. `filter_draws` is how many posterior parameter draws the filter is run for (if the fit has fewer draws, all are used), and `filter_particles` is the number of particles per draw. They change only the one-step variance. With the same `random_seed` the sampler returns the same posterior, so the smoothed path is unchanged. Invalid values raise, but the check on `filter_draws` runs after sampling, so a bad value costs a full fit before the error appears.

```python
sv_small = sv_spec.set_args(filter_draws=50, filter_particles=50).fit(returns, "ret ~ date")
small_out, _, small_stats = sv_small.extract_outputs()
rel = np.abs(small_out["conditional_variance"].to_numpy() / one_step - 1)
print("smoothed path unchanged:", bool(np.allclose(small_out["log_variance"], sv_out["log_variance"])))
print("one-step variance, median relative change:", round(float(np.median(rel)), 2))
print("train qlike with the small filter:", round(float(small_stats.loc[small_stats["metric"] == "qlike", "value"].iloc[0]), 2))

show("filter_draws=0", lambda: sv_spec.set_args(filter_draws=0).fit(returns, "ret ~ date"))
show("n_particles=0", lambda: one_step_variance(resid, mu_d, phi_d, sig_d, None, 0, 7))
show("20 observations", lambda: sv_spec.fit(returns.iloc[:20], "ret ~ date"))
```

```text
smoothed path unchanged: True
one-step variance, median relative change: 0.03
train qlike with the small filter: 0.84
filter_draws=0: ValueError: stoch_vol_reg: filter_draws must be >= 1, got 0
n_particles=0: ValueError: stoch_vol_reg: filter_particles and filter_draws must be >= 1, got 0 and 20
20 observations: ValueError: stoch_vol_reg needs at least 30 usable observations
```

A quarter of the draws and a quarter of the particles move the typical one-step value by about 3% and the train QLIKE from 0.85 to 0.84. The filter is cheap next to the sampler, so there is rarely a reason to go below the defaults.

## Common mistakes

| Mistake | What happens | Do this instead |
|---|---|---|
| `engine="skforecast_multiseries"` without `series_col=` | `ValueError: engine 'skforecast_multiseries' requires series_col (the panel id column)`, at fit time | Pass `series_col="store"` |
| Passing `new_data` for later dates, and expecting those dates | No error. The next `k` steps after training come back for the stores named in `new_data` | Compare the result's dates with the dates you asked for |
| Reading train `rmse` from `extract_outputs()` of the multi-series fit as forecast accuracy | It is a one-step-ahead in-sample error, smaller than a multi-step holdout error | Score on held-out rows |
| `sales ~ promo + date` with the multi-series engine, then `predict` on rows without `promo` | `ValueError: Missing columns in new_data: ['promo']` | Put the future value of every regressor, and `store`, in `new_data` |
| Leaving `lags` unset on the multi-series engine | One lag is used, not a seasonal cycle | Always pass `lags=` |
| `fit_nested` with `recursive_reg` and `sales ~ date` | `RuntimeError`: no group is fitted, because the date is already the index | Use `sales ~ 1` |
| `fit_global` with `recursive_reg` | `ValueError: cannot reindex on an axis with duplicate labels` | Use the multi-series engine, or `fit_nested` |
| `predict(type="conf_int")` on the multi-series fit | `ValueError`: `type='numeric'` only | Take point forecasts only from this engine |
| Scoring `exp(log_variance)` as if it were a forecast | A QLIKE better than the true variance gives | Score `conditional_variance`, or a real out-of-sample forecast |
| `filter_draws=0` | `ValueError`, raised after the sampler has run | Keep both filter arguments at 1 or more; the default is 200 |

## Summary

- `recursive_reg` has three engines: `skforecast` (one series, recursive), `skforecast_direct` (one series, one model per step, `steps=` fixes the horizon) and `skforecast_multiseries` (one recursive model for a whole panel, `series_col=` names the id).
- The multi-series fit returns a long frame with the forecast date in the index, the series id and `.pred`. `new_data` sets the horizon (and supplies future regressors). Only the series named in `new_data` are forecast, and one that was not trained on raises `ValueError`. A gap in the dates does not raise: the forecast still starts on the step after training.
- The engine gives one-step-ahead in-sample fitted values and takes exogenous regressors with one shared coefficient. It gives no intervals, and its default is one lag.
- With a linear base model, pooled coefficients fit series at different levels poorly. Differencing or a tree base model helps. `fit_nested` with `y ~ 1` fits one recursive model per series and keeps the per-group outputs. `fit_global` does not work with `recursive_reg`.
- `stoch_vol_reg` reports the causal one-step variance in `conditional_variance`, `fitted_sd`, in-sample `predict` and the train `qlike`. The smoothed state stays in `log_variance`. It looks ahead, and in this chapter's simulation it scored better than the true variance.
- `filter_draws` and `filter_particles` (200 each) size the particle filter. They do not change the posterior or the smoothed path.

## Dashboard

`recursive_reg` is in the dashboard's Recursive group with three engines (`skforecast`, `skforecast_direct`, `skforecast_multiseries`) and the parameters `lags`, `differentiation`, `steps` and `series_col`; `window_reg` sits beside it. The dashboard's nested (per-group) run is `fit_nested`, so it is the per-series route of this chapter, not the single pooled multi-series fit. `stoch_vol_reg` is a library model here. The blocks in this chapter were not re-executed in this revision; Chapter 40 has executed `recursive_reg` comparisons.

## Exercises

1. Cut the training panel to the last 35 days of each store and repeat the pooled-against-nested comparison. Then cut it to 25 days and read what `fit_nested` reports (Chapter 44 explains `min_group_size`).
2. Rebuild the panel so that all four stores have the same level and amplitude and differ only in their noise. Does the pooled linear model now match or beat `fit_nested`?
3. Write a function `safe_predict(fit, new_data)` for the multi-series engine that returns only the rows whose date appears in `new_data`, and raises when `new_data` asks for a date the forecast does not reach.
4. Fit `garch_reg()` (Chapter 46) to the same 150 returns and compare its train `qlike` with the SV one-step value and with the smoothed value. Which of the two SV numbers is the fair comparison, and why?
