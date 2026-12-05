# Chapter 141: Comparing sensitivity across models, workflow sets and groups

So far in this Part every sensitivity result has come from one fit. A desk rarely has just one. It has a linear model the risk team trusts, a boosted model that scores better on the test weeks, a second formula someone proposed last month and a separate fit for each hub.

The question for the analyst is simple: do these models agree on what drives the crack? If they do, you can act on the ranking with some comfort. If they don't, the disagreement is the finding, and you want to know which model is responsible.

Here's the short version if you only need the answer. On the held-out weeks, every model in this chapter puts gasoil demand and distillate stocks at the top. They disagree about the order of those 2, and they disagree a lot about temperature, which matters at one hub and in one formula and hardly anywhere else.

If you build the models, the rest of the chapter shows the 3 entry points that produce a comparison (`compare_sensitivity`, `WorkflowSet.sensitivity` and `NestedWorkflowFit.sensitivity`), what the `__aggregate__` rows contain, where the comparison drops or skips something without much noise, and what happens to importance when a correlated input leaves the formula.

## Learning Objectives

- Run `compare_sensitivity` on a dict of fits and read the `model_id` and `__aggregate__` rows of `scores`
- Control `aggregate`, `include_aggregate` and `allow_partial_aggregate`, and read `metadata` (`failed_fits`, `aggregate_partial_coverage_dropped`)
- Know which methods get an aggregate row (pfi, pdp, ice, ale) and which never do (elasticity, morris)
- Run `WorkflowSet.sensitivity` in refit mode (`train_data`, `eval_data`) and in cached mode (`fits=`, `eval_data=`)
- Run `NestedWorkflowFit.sensitivity` per hub, read the `group` rows and say what `by_group=False` changes
- Explain why dropping temperature from the formula moves its importance onto demand while the test r_squared barely moves

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below reruns exactly. Nothing here describes a real hub or a real market.

A gasoil crack spread ($/bbl) is modelled weekly at 3 hubs (nwe, med, usgc) over 120 weeks, from air temperature (deg C), gasoil demand (kb/d), distillate stocks (days of cover), tanker freight ($/t) and Brent ($/bbl).

Temp and demand move almost in lockstep (r = -0.974). The generator gives temp no term of its own; it reaches the crack only through a premium that appears when stocks are tight and the weather is cold at the same time. The last 36 weeks of each hub are held out as `test`.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, boost_tree
from py_workflows import workflow

rng = np.random.default_rng(3412)
n_weeks = 120
hub = np.repeat(["nwe", "med", "usgc"], n_weeks)
week = np.tile(pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON"), 3)
season = np.tile(np.cos(2 * np.pi * np.arange(n_weeks) / 52.0), 3)   # 1 in early January
temp = 11.0 - 8.0 * season + rng.normal(0, 2.0, 3 * n_weeks)          # air temperature, deg C
demand = 640.0 - 18.0 * temp + rng.normal(0, 25.0, 3 * n_weeks)       # gasoil demand, kb/d
stocks = 34.0 - 0.012 * (demand - 440.0) + rng.normal(0, 4.0, 3 * n_weeks)  # days of cover
freight = rng.uniform(18.0, 42.0, 3 * n_weeks)                        # tanker freight, $/t
brent = np.tile(82.0 + 8.0 * np.sin(np.arange(n_weeks) / 9.0) + rng.normal(0, 2.0, n_weeks), 3)  # Brent, $/bbl
hub_gap = pd.Series(hub).map({"nwe": 0.0, "med": -1.5, "usgc": 1.0}).to_numpy()
crack = (4.0 + 0.025 * demand - 0.20 * (stocks - 34.0) + 0.06 * freight + 0.08 * brent
         + 0.08 * np.clip(34.0 - stocks, 0, None) * np.clip(12.0 - temp, 0, None)
         + hub_gap + rng.normal(0, 1.0, 3 * n_weeks))                   # gasoil crack, $/bbl
gasoil = pd.DataFrame({"hub": hub, "week": week, "crack": crack, "temp": temp,
                       "demand": demand, "stocks": stocks, "freight": freight, "brent": brent})

cutoff = pd.Timestamp("2024-08-12")                  # last 36 weeks of each hub held out
train, test = gasoil[gasoil["week"] < cutoff], gasoil[gasoil["week"] >= cutoff]
formula = "crack ~ temp + demand + stocks + freight + brent"
lin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
gbm_fit = (workflow().add_formula(formula)
           .add_model(boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1)
                      .set_mode("regression")).fit(train))
print(gasoil.shape, len(train), len(test))
print(round(gasoil["temp"].corr(gasoil["demand"]), 3))
```

```text
(360, 8) 252 108
-0.974
```

## Two fits side by side

`compare_sensitivity(fits, data, method="pfi")` takes a dict of fitted workflows, runs the same sensitivity method on each one against the same rows and stacks the results into one `SensitivityResult`. The dict keys become the `model_id` column. It adds a cross-model summary row per feature and a record of any fit that failed.

### Worked example 1: PFI on the linear and boosted fits

```python
import warnings
from py_sensitivity import compare_sensitivity

pd.set_option("display.width", 120)
fits = {"linear": lin_fit, "boosted": gbm_fit}
cmp = compare_sensitivity(fits, test, method="pfi")
print(cmp)
cols = ["model_id", "feature", "importance", "importance_std", "rank", "model"]
print(cmp.scores[cols].round(3).to_string(index=False))
```

```text
SensitivityResult(method='pfi', perturb='baked', features=15, curve_rows=0)
     model_id feature  importance  importance_std  rank              model
       linear  demand       0.432           0.032     1 linear_reg_sklearn
       linear  stocks       0.389           0.067     2 linear_reg_sklearn
       linear    temp       0.091           0.014     3 linear_reg_sklearn
       linear freight       0.010           0.008     4 linear_reg_sklearn
       linear   brent       0.006           0.005     5 linear_reg_sklearn
      boosted  stocks       0.494           0.116     1 boost_tree_xgboost
      boosted  demand       0.422           0.048     2 boost_tree_xgboost
      boosted    temp       0.140           0.021     3 boost_tree_xgboost
      boosted freight       0.021           0.012     4 boost_tree_xgboost
      boosted   brent       0.015           0.010     5 boost_tree_xgboost
__aggregate__  stocks       0.442           0.074     1     aggregate_mean
__aggregate__  demand       0.427           0.007     2     aggregate_mean
__aggregate__    temp       0.116           0.035     3     aggregate_mean
__aggregate__ freight       0.016           0.008     4     aggregate_mean
__aggregate__   brent       0.010           0.006     5     aggregate_mean
```

The first 10 rows are the 2 fits, each ranked within itself. They're exactly what `lin_fit.sensitivity(test, method="pfi")` and `gbm_fit.sensitivity(test, method="pfi")` return on their own, with a `model_id` added. Both use the default `n_repeats=10` and `random_state=42`.

Read them as a trader would. Shuffle demand across the 108 test weeks and the linear model loses 0.432 of its r_squared; the boosted model loses 0.422.

Shuffle stocks and the boosted model loses 0.494, more than it loses for demand. So the 2 models swap the top 2. Chapter 140 (How much to trust an importance ranking) showed that the boosted stocks and demand intervals overlap, so that swap is weak evidence on its own.

The last 5 rows carry `model_id == "__aggregate__"` and `model == "aggregate_mean"`. Each one is the plain mean of the per-fit importances for that feature, re-ranked among the aggregate rows. Stocks comes out at 0.442 and demand at 0.427: on average the 2 models think those inputs matter about equally.

`top_n(n)` respects the labels. It returns the top `n` rows inside each `model_id`, so you get the per-model leaders in one call:

```python
print(cmp.top_n(2)[["model_id", "feature", "importance", "rank"]].round(3).to_string(index=False))
print({k: v for k, v in cmp.metadata.items() if k != "per_fit_metadata"})
print(list(cmp.metadata["per_fit_metadata"]))
```

```text
     model_id feature  importance  rank
__aggregate__  stocks       0.442     1
__aggregate__  demand       0.427     2
      boosted  stocks       0.494     1
      boosted  demand       0.422     2
       linear  demand       0.432     1
       linear  stocks       0.389     2
{'label_column': 'model_id', 'n_fits': 2, 'n_fits_succeeded': 2, 'n_fits_failed': 0, 'failed_fits': {}, 'perturb_by_fit': {'linear': 'baked', 'boosted': 'baked'}, 'aggregate': 'mean', 'n_repeats': 10, 'aggregate_partial_coverage_dropped': [], 'aggregate_allow_partial': False}
['linear', 'boosted']
```

The `metadata` dict records how the comparison went. `n_fits_succeeded` and `n_fits_failed` count the outcome of each fit, `failed_fits` maps a label to its error, and `per_fit_metadata` holds each fit's own metadata dict (the PFI settings, row count and target that Chapter 134 described). The 2 `aggregate_*` keys come up in the next section.

![PFI importance with intervals on the linear fit (blue), the boosted fit (orange) and the mean of the two as the aggregate row (grey), on the same test rows. Stocks leads on the boosted fit and demand leads on the linear fit.](../images/ch68_pfi_two_fits.png)

## The aggregate row

The aggregate is a summary across models. It's useful when you want one ranking for a report, and dangerous when the models disagree, because a mean of 2 opposite opinions looks like a calm consensus.

Three arguments control it:

| Argument | Default | Effect |
|---|---|---|
| `aggregate` | `"mean"` | `"mean"`, `"median"` or `"max"` of the per-fit importances |
| `include_aggregate` | `True` | `False` drops the `__aggregate__` rows (and sets `metadata["aggregate"]` to `None`) |
| `allow_partial_aggregate` | `False` | `True` also averages features that only some fits have |

The `importance_std` on an aggregate row is the standard deviation of the per-fit importances across models (pandas `std`, with `n - 1` in the denominator). For demand that's the spread between 0.432 and 0.422, which prints as 0.007. It measures disagreement between models; it has nothing to do with shuffle noise.

### Worked example 2: mean, median, max and no aggregate

```python
for agg in ["median", "max"]:
    res = compare_sensitivity(fits, test, method="pfi", aggregate=agg)
    rows = res.scores[res.scores["model_id"] == "__aggregate__"]
    print(rows[["feature", "importance", "importance_std", "rank", "model"]].round(3).to_string(index=False))
plain = compare_sensitivity(fits, test, method="pfi", include_aggregate=False)
print(len(plain.scores), list(plain.scores["model_id"].unique()), plain.metadata["aggregate"])
```

```text
feature  importance  importance_std  rank            model
 stocks       0.442           0.074     1 aggregate_median
 demand       0.427           0.007     2 aggregate_median
   temp       0.116           0.035     3 aggregate_median
freight       0.016           0.008     4 aggregate_median
  brent       0.010           0.006     5 aggregate_median
feature  importance  importance_std  rank         model
 stocks       0.494           0.074     1 aggregate_max
 demand       0.432           0.007     2 aggregate_max
   temp       0.140           0.035     3 aggregate_max
freight       0.021           0.008     4 aggregate_max
  brent       0.015           0.006     5 aggregate_max
10 ['linear', 'boosted'] None
```

With 2 fits the median is the mean, so the first table repeats the earlier numbers. `"max"` takes the larger of the 2 for each feature, which gives stocks 0.494 (from the boosted fit) and demand 0.432 (from the linear fit) and puts stocks first.

That's a different headline from the mean, built from the same 10 numbers. Pick the rule before you look at the result, and say which one you used. `"max"` answers "could this input matter a lot in any of our models?", which is a fair screening question. The mean answers "how much does it matter in a typical model?".

![Grouped bars of PFI importance for each input: the linear fit, the boosted fit, and the mean and max aggregates of the two. The max aggregate copies the larger bar of the pair for each input.](../images/ch68_aggregate_rules.png)

The max bars match the taller of the two model bars; the mean bars sit between them.

> **Note:** `confidence_intervals()` on a comparison reads the `n_repeats` that every fit shared, which the merged `metadata` stores. Each model's rows get the same bounds as the single-fit result, and the aggregate rows get none (`NaN`), because their `importance_std` is the spread between models rather than the noise of a shuffle. Read that spread as a plain measure of how far the models disagree.

```python
ci = cmp.confidence_intervals()
print(ci[["model_id", "feature", "importance", "ci_lower", "ci_upper"]].head(2).round(3).to_string(index=False))
single = lin_fit.sensitivity(test, method="pfi").confidence_intervals()
print(single[["feature", "importance", "ci_lower", "ci_upper"]].head(2).round(3).to_string(index=False))
```

```text
model_id feature  importance  ci_lower  ci_upper
  linear  demand       0.432     0.408     0.456
  linear  stocks       0.389     0.339     0.439
feature  importance  ci_lower  ci_upper
 demand       0.432     0.408     0.456
 stocks       0.389     0.339     0.439
```

### Worked example 3: a picture of the comparison

`cmp.plot()` builds the importance bar chart from Chapter 134. On a comparison it drops the aggregate rows and draws one bar trace per model, named by `model_id`, with the features ordered by their mean importance across models:

```python
fig = cmp.plot()
print(fig.layout.title.text, [t.name for t in fig.data], fig.layout.barmode)
print(list(fig.data[1].y))
```

```text
Feature importance by model (pfi) ['linear', 'boosted'] group
['stocks', 'demand', 'temp', 'freight', 'brent']
```

The pivot of the scores is the most readable table of the comparison:

```python
wide = cmp.scores.pivot(index="feature", columns="model_id", values="importance")
wide = wide.sort_values("__aggregate__", ascending=False)
print(wide.round(3).to_string())
```

```text
model_id  __aggregate__  boosted  linear
feature
stocks            0.442    0.494   0.389
demand            0.427    0.422   0.432
temp              0.116    0.140   0.091
freight           0.016    0.021   0.010
brent             0.010    0.015   0.006
```

The pivot makes the temp row easy to see: the boosted fit leans on temperature half as much again as the linear fit (0.140 against 0.091). That's the boosted model picking up some of the cold-and-tight premium, which only appears when temp is low.

## Methods with no aggregate

The aggregate row exists only for `pfi`, `pdp`, `ice` and `ale`. For `elasticity` and `morris`, `compare_sensitivity` returns the per-fit rows and nothing else. The source gives the reason: Morris `mu_star` depends on each input's scale, and an elasticity is specific to the model it came from.

### Worked example 4: elasticities across the 2 fits

Elasticity (Chapter 137, Shocks, tornadoes and elasticities) is the percentage change in the mean predicted crack for a 1% move in one input. Passing `perturb="baked"` names the strategy that runs anyway on these formula fits (Chapter 134); extra keyword arguments go straight through to each fit's sensitivity call.

```python
el = compare_sensitivity(fits, test, method="elasticity", perturb="baked")
print(el.scores.pivot(index="feature", columns="model_id", values="sign_elasticity").round(3).to_string())
print((el.scores["model_id"] == "__aggregate__").sum(), el.metadata["aggregate"])
```

```text
model_id  boosted  linear
feature                  
brent       0.087   0.175
demand      0.372   0.385
freight     0.136   0.069
stocks     -0.555  -0.516
temp       -0.055  -0.049
0 None
```

No `__aggregate__` rows, and `metadata["aggregate"]` is `None` to match.

Both models agree on signs and come close on sizes: a 1% rise in stocks lowers the mean predicted crack by about 0.52% (linear) or 0.56% (boosted). They part ways on the 2 small inputs. The boosted fit's freight elasticity (0.136) is about twice the linear one (0.069), and for brent it's the other way round (0.087 against 0.175).

![Horizontal bars of signed elasticity for the linear and boosted fits. Both have the same signs; stocks is about -0.5, demand about +0.4, and freight and Brent differ between the fits.](../images/ch68_elasticity_two_fits.png)

The large bars nearly match. The small ones are where the fits part ways.

## When the fits don't share features

Comparisons get harder when the fits don't use the same inputs. A feature that only appears in some fits can't be averaged on the same footing as one that appears in all of them, so by default it's left out of the aggregate with a warning.

### Worked example 5: a fit without temperature

The second formula drops temp. The block catches the warnings so you can see them in the output; normally they go to stderr.

```python
formula_no_temp = "crack ~ demand + stocks + freight + brent"
lin_nt = workflow().add_formula(formula_no_temp).add_model(linear_reg()).fit(train)
pair = {"linear": lin_fit, "linear_no_temp": lin_nt}

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    part = compare_sensitivity(pair, test, method="pfi")
print([str(w.message) for w in caught if "compare_sensitivity" in str(w.message)])
print(part.scores.pivot(index="feature", columns="model_id", values="importance").round(3).to_string())
print(part.metadata["aggregate_partial_coverage_dropped"], part.metadata["aggregate_allow_partial"])
```

```text
["compare_sensitivity: 1 feature(s) did not appear in every fit and were dropped from the cross-fit aggregate (use allow_partial_aggregate=True to include them). Dropped: ['temp']"]
model_id  __aggregate__  linear  linear_no_temp
feature
brent             0.005   0.006           0.005
demand            0.617   0.432           0.802
freight           0.010   0.010           0.010
stocks            0.386   0.389           0.384
temp                NaN   0.091             NaN
['temp'] False
```

Temp has no aggregate value, and `aggregate_partial_coverage_dropped` lists it. That's the safe default.

Look at the demand column too. Without temp, demand's importance jumps from 0.432 to 0.802, and the aggregate (0.617) is an average of 2 quite different numbers. The last section of the chapter comes back to that jump.

With `allow_partial_aggregate=True`, temp gets an aggregate row built from the one fit that has it, and a `n_fits_included` column says how many fits each row averaged:

```python
loose = compare_sensitivity(pair, test, method="pfi", allow_partial_aggregate=True)
rows = loose.scores[loose.scores["model_id"] == "__aggregate__"]
print(rows[["feature", "importance", "importance_std", "n_fits_included", "rank"]].round(3).to_string(index=False))
```

```text
feature  importance  importance_std  n_fits_included  rank
 demand       0.617           0.262                2     1
 stocks       0.386           0.003                2     2
   temp       0.091             NaN                1     3
freight       0.010           0.000                2     4
  brent       0.005           0.001                2     5
```

Temp's aggregate is 0.091 from 1 fit, with no spread (`NaN`), and it's ranked third next to features averaged over 2 fits. If you turn this on, keep `n_fits_included` in every table you show anyone.

### Worked example 6: a fit that fails

A fit that raises an error doesn't stop the comparison. It's skipped with a warning, and its error lands in `metadata["failed_fits"]`. Asking for `variables=["temp", "stocks"]` makes the no-temp fit fail, because it has no temp to shuffle:

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    half = compare_sensitivity(pair, test, method="pfi", variables=["temp", "stocks"])
print(len([w for w in caught if "skipping fit" in str(w.message)]))
print(half.scores[["model_id", "feature", "importance", "rank"]].round(3).to_string(index=False))
print({k: half.metadata[k] for k in ["n_fits", "n_fits_succeeded", "n_fits_failed"]})
print(half.metadata["failed_fits"]["linear_no_temp"])
```

```text
1
     model_id feature  importance  rank
       linear  stocks       0.389     1
       linear    temp       0.091     2
__aggregate__  stocks       0.389     1
__aggregate__    temp       0.091     2
{'n_fits': 2, 'n_fits_succeeded': 1, 'n_fits_failed': 1}
UnresolvedVariableError: Cannot resolve variable 'temp' to any raw or baked column. Resolvable raw names: ['brent', 'demand', 'freight', 'stocks']
```

Read 2 things carefully here. The `__aggregate__` rows now summarise a single fit, and they're labelled exactly as they would be for 2. Always check `n_fits_succeeded` before you quote an aggregate.

And the linear stocks importance is 0.389 here, the same as the 0.389 earlier. Each variable draws its shuffles from its own random stream, keyed by its name, so scoring 2 variables instead of 5 doesn't change the stocks number.

## Workflow sets

A `WorkflowSet` (Chapter 24, Screening Many Models) crosses formulas with model specs. `WorkflowSet.sensitivity` runs one sensitivity method over every workflow in the set and passes the fits to `compare_sensitivity` with the workflow ids as `model_id`.

It has 2 modes:

| Mode | Call | What happens |
|---|---|---|
| refit | `wfs.sensitivity(train_data, eval_data, method=...)` | fits every workflow on `train_data`, scores on `eval_data` |
| cached | `wfs.sensitivity(eval_data=..., fits={id: WorkflowFit}, method=...)` | uses the fits you pass; `eval_data` is required |

`model_ids=` restricts either mode to some workflows. `aggregate`, `include_aggregate` and the other keyword arguments (including `allow_partial_aggregate`) are passed on to `compare_sensitivity`.

### Worked example 7: 2 formulas by 2 models, refit mode

```python
from py_workflowsets import WorkflowSet

wfs = WorkflowSet.from_cross(
    formulas=[formula, formula_no_temp],
    models=[linear_reg(),
            boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1).set_mode("regression")],
)
print(list(wfs.workflows))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ws = wfs.sensitivity(train, test, method="pfi")
print(len([w for w in caught if "did not appear in every fit" in str(w.message)]))
ws_wide = ws.scores.pivot(index="feature", columns="model_id", values="importance")
print(ws_wide.round(3).to_string())
print(ws.metadata["n_fits"], ws.metadata["aggregate_partial_coverage_dropped"])
```

```text
['formula_1_linear_reg', 'formula_1_boost_tree', 'formula_2_linear_reg', 'formula_2_boost_tree']
1
model_id  __aggregate__  formula_1_boost_tree  formula_1_linear_reg  formula_2_boost_tree  formula_2_linear_reg
feature
brent             0.009                 0.015                 0.006                 0.011                 0.005
demand            0.643                 0.422                 0.432                 0.916                 0.802
freight           0.016                 0.021                 0.010                 0.022                 0.010
stocks            0.446                 0.494                 0.389                 0.517                 0.384
temp                NaN                 0.140                 0.091                   NaN                   NaN
4 ['temp']
```

The ids follow `formula_<i>_<model>`. The `formula_1_*` columns match Worked example 1 exactly, because refitting the same spec on the same rows gives the same fit (the boosted model has `seed=1`).

The 2 `formula_2_*` columns are the no-temp models. Both put demand clearly first (0.802 linear, 0.916 boosted).

With temp in the formula, the boosted model put stocks first. So the "stocks or demand?" question from Worked example 1 depends on the formula as much as on the model type.

Temp is dropped from the aggregate with the same warning as before, because 2 of the 4 workflows don't have it.

### Worked example 8: cached fits

Refit mode fits every workflow each time you call it. That's fine for 4 small workflows; for a large set, or when you want several methods on the same fits, fit once and pass `fits=`:

```python
cached = {wid: wf.fit(train) for wid, wf in wfs.workflows.items()}
ws_cached = wfs.sensitivity(eval_data=test, fits=cached, method="pfi",
                            model_ids=["formula_1_boost_tree", "formula_2_boost_tree"],
                            include_aggregate=False)
print(ws_cached.scores[["model_id", "feature", "importance", "rank"]].round(3).to_string(index=False))
try:
    wfs.sensitivity(fits=cached, method="pfi")
except ValueError as err:
    print("ValueError:", err)
```

```text
            model_id feature  importance  rank
formula_1_boost_tree  stocks       0.494     1
formula_1_boost_tree  demand       0.422     2
formula_1_boost_tree    temp       0.140     3
formula_1_boost_tree freight       0.021     4
formula_1_boost_tree   brent       0.015     5
formula_2_boost_tree  demand       0.916     1
formula_2_boost_tree  stocks       0.517     2
formula_2_boost_tree freight       0.022     3
formula_2_boost_tree   brent       0.011     4
ValueError: sensitivity(fits=...) requires eval_data; there is no training frame to fall back to in cached mode.
```

The cached scores are the same numbers as the refit run, for the 2 boosted workflows selected with `model_ids`. Leaving out `eval_data` in cached mode is an error, since there's no training frame to fall back on.

> **Warning:** In refit mode, `eval_data` still defaults to `train_data`, but the call now emits a `FutureWarning` that `eval_data` will be required. `wfs.sensitivity(train, method="pfi")` scores every workflow on the rows it was fitted on. For the linear workflow with temp, demand then scores about 0.52 instead of 0.432. Always pass the held-out frame as the second argument.

## One fit per hub

A nested fit (Chapter 44, Panel Data and Nested Modeling) holds one fitted workflow per group. `NestedWorkflowFit.sensitivity(data, method=...)` runs the method on each group's fit using only that group's rows of `data`, drops the group column before scoring, and labels the result with a `group` column. Behind the scenes it's `compare_sensitivity` with `label="group"`.

The signature carries `by_group=True`, `aggregate="mean"` and `include_aggregate=True`. `data` must still contain the group column, or the call raises `ValueError`.

### Worked example 9: PFI per hub

```python
nfit = (workflow().add_formula(formula).add_model(linear_reg())
        .fit_nested(train, group_col="hub", per_group_prep=False))
hub_pfi = nfit.sensitivity(test, method="pfi")
print(hub_pfi.metadata["label_column"], list(nfit.group_fits))
print(hub_pfi.scores.pivot(index="feature", columns="group", values="importance").round(3).to_string())
print(hub_pfi.scores.groupby("group")["n_samples_used"].first().to_dict())
```

```text
group ['nwe', 'med', 'usgc']
group    __aggregate__    med    nwe   usgc
feature
brent            0.004  0.008  0.003  0.001
demand           0.867  1.078  0.940  0.585
freight          0.020  0.012  0.039  0.010
stocks           0.397  0.337  0.505  0.349
temp             0.024  0.003  0.002  0.066
{'__aggregate__': 36, 'med': 36, 'nwe': 36, 'usgc': 36}
```

Each hub is scored on its own 36 test weeks. Demand leads everywhere, stocks is second everywhere, and then the hubs part ways on temperature: 0.066 at usgc and almost nothing at nwe and med.

The generator applies the same cold-and-tight premium at every hub, so this difference comes from the fits. The per-hub coefficients show where:

```python
_, hub_coefs, _ = nfit.extract_outputs()
print(hub_coefs.pivot(index="variable", columns="group", values="coefficient").round(4).to_string())
```

```text
group          med      nwe     usgc
variable                            
Intercept  18.8753  14.4215  25.6843
brent       0.0420   0.0937   0.0398
demand      0.0278   0.0300   0.0215
freight     0.0474   0.0951   0.0475
stocks     -0.3967  -0.4109  -0.3931
temp       -0.0156  -0.0077  -0.1072
```

The usgc fit gives temp a slope of -0.107 $/bbl per deg C; the other 2 give it less than a fifth of that.

With temp and demand this correlated, each hub's 84 training weeks split the credit between them differently, and PFI reports the split it was given. If someone asks "does temperature matter more on the Gulf Coast?", the answer from this data is that the usgc fit leans on it more, and the generator behind all 3 hubs is the same.

![PFI importance from one linear fit per hub (nwe, med, usgc), each scored on its own 36 test weeks. Demand is largest at every hub, and its size varies by hub.](../images/ch68_pfi_per_hub.png)

### Worked example 10: per-hub elasticities and `by_group=False`

```python
hub_el = nfit.sensitivity(test, method="elasticity", perturb="baked")
print(hub_el.scores.pivot(index="feature", columns="group", values="sign_elasticity").round(3).to_string())
print((hub_el.scores["group"] == "__aggregate__").sum())

pooled_rows = nfit.sensitivity(test, method="pfi", by_group=False)
print(pooled_rows.scores.pivot(index="feature", columns="group", values="importance").round(3).to_string())
print(pooled_rows.scores.groupby("group")["n_samples_used"].first().to_dict())
```

```text
group      med    nwe   usgc
feature
brent    0.139  0.291  0.113
demand   0.575  0.578  0.394
freight  0.060  0.108  0.050
stocks  -0.569 -0.547 -0.460
temp    -0.005 -0.003 -0.029
0
group    __aggregate__    med    nwe   usgc
feature
brent            0.007  0.004  0.013  0.003
demand           0.708  0.763  0.854  0.507
freight          0.011  0.008  0.017  0.008
stocks           0.388  0.383  0.393  0.389
temp             0.019  0.003  0.001  0.052
{'__aggregate__': 108, 'med': 108, 'nwe': 108, 'usgc': 108}
```

The elasticities say the same thing in units a trader can quote. At nwe and med a 1% rise in demand lifts the mean predicted crack by about 0.58%; at usgc it's 0.39%, because temp takes part of the weather signal there. As with any elasticity, there's no aggregate row.

`by_group=False` changes the rows each fit is scored on: every hub's fit gets all 108 test weeks, from all 3 hubs. That answers a different question ("how does the nwe model behave on Gulf Coast weeks?"), which is mostly useful as a sanity check. The ranking holds, and usgc's fit still leans on temp the most (0.052).

![Heatmap of per-hub signed elasticities from the linear fit at nwe, med and usgc. Demand is 0.58 at nwe and med and 0.39 at usgc; temp is -0.029 at usgc and near zero elsewhere.](../images/ch68_elasticity_per_hub.png)

The usgc column is the one that differs, in both the demand and temp rows.

## What changes when a column leaves the formula

Worked examples 5 and 7 showed demand's importance nearly doubling when temp left the formula. A decision-maker reading those 2 tables side by side might conclude that demand became more important.

The data are identical in both runs. Only the model changed.

Temp and demand carry nearly the same information (r = -0.974). With both in the formula, shuffling demand still leaves temp to stand in for it, so PFI charges demand only for what temp can't cover. Remove temp and there's no stand-in, so shuffling demand costs the model everything the pair used to share.

### Worked example 11: same accuracy, different credit

```python
from py_yardstick.metrics import r_squared, rmse

rows = []
for name, fit in [("with temp", lin_fit), ("no temp", lin_nt)]:
    pred = fit.predict(test)[".pred"]
    rows.append({"formula": name,
                 "r_squared": r_squared(test["crack"], pred)["value"].iloc[0],
                 "rmse": rmse(test["crack"], pred)["value"].iloc[0]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
c_with = lin_fit.extract_outputs()[1].set_index("variable")["coefficient"]
c_without = lin_nt.extract_outputs()[1].set_index("variable")["coefficient"]
print(pd.DataFrame({"with_temp": c_with, "no_temp": c_without}).round(4).to_string())
```

```text
  formula  r_squared  rmse
with temp      0.792 2.003
  no temp      0.790 2.013
           with_temp  no_temp
variable                     
Intercept    23.8810  18.9183
brent         0.0572   0.0518
demand        0.0200   0.0283
freight       0.0607   0.0574
stocks       -0.3966  -0.3953
temp         -0.1588      NaN
```

Test r_squared drops from 0.792 to 0.790 and rmse rises by about 0.01 $/bbl. By accuracy the 2 models are the same model.

The coefficients show where the temp effect went. The demand slope rises from 0.0200 to 0.0283 $/bbl per kb/d, and the stocks, freight and brent slopes barely move. Demand absorbs temp's share, and PFI follows the slope.

So when 2 models in a comparison disagree about a correlated input, check their formulas before you check their algorithms. Score the pair together with `groups=` (Chapter 140) when you need a number that doesn't depend on which of the 2 a model happened to keep.

> **Coming from R?** In R you'd usually loop over models with `purrr::map()` and `vip::vi_permute()` (or `DALEX::model_parts()` per explainer, then plot the explainers together) and bind the rows yourself. `compare_sensitivity` is that loop with the labels, the aggregate row and the failure record built in. `WorkflowSet.sensitivity` plays the role you'd write by hand over `workflowsets::extract_workflow()`.

![PFI importance with and without temp in the formula, for the linear and boosted fits. Removing temp moves its credit onto demand, while stocks barely changes and test accuracy is almost the same.](../images/ch68_formula_changes_credit.png)

## Summary

- `compare_sensitivity(fits, data, method)` runs one method on every fit in a dict and stacks the results with a `model_id` column. Per-fit rows are identical to calling each fit on its own.
- The `__aggregate__` rows summarise across fits with `aggregate="mean"`, `"median"` or `"max"`, only for pfi, pdp, ice and ale. Their `importance_std` is the spread between models. Elasticity and Morris never get one, and `metadata["aggregate"]` is then `None`.
- Features missing from some fits are dropped from the aggregate with a warning (`aggregate_partial_coverage_dropped`) unless `allow_partial_aggregate=True`, which adds `n_fits_included`.
- A fit that errors is skipped, warned about and recorded in `failed_fits`. The aggregate then covers fewer fits under the same label, so check `n_fits_succeeded`.
- `confidence_intervals()` on a comparison uses the fits' shared `n_repeats` and leaves the aggregate rows without bounds. `plot()` draws one bar trace per model.
- `WorkflowSet.sensitivity` refits on `train_data` and scores on `eval_data` (omitting it falls back to the training rows with a `FutureWarning`), or reuses `fits=` with a required `eval_data`.
- `NestedWorkflowFit.sensitivity` scores each hub's fit on that hub's rows and tags them with `group`. Temp matters only in the usgc fit, because that fit gave it a larger slope.
- Dropping temp moves its share of importance onto demand (0.432 to 0.802 on the linear fit) while test r_squared moves by 0.002. Importance belongs to a model and its formula.

Chapter 142 (Recipes, time series and the limits of sensitivity) takes sensitivity onto lag recipes and an ARIMA fit, and says what a sensitivity result can't tell you. For using per-group results to make decisions, see Chapter 117 (Per-refinery decisions with nested fits).

## Exercises

1. Run `compare_sensitivity(fits, test, method="ale", n_bins=6)`. Does the aggregate ranking match the PFI aggregate, and which feature moves the most between the 2 methods?
2. Rerun Worked example 1 with `n_repeats=30` passed through `compare_sensitivity`. Does the mean aggregate still put demand ahead of stocks? Compare `cmp.confidence_intervals()` with the per-fit intervals from the single-fit results.
3. Add the 2 no-temp workflows from the workflow set to the `fits` dict of Worked example 1 and compare with `aggregate="median"`. How does the median treat the jump in demand importance?
4. Fit the nested model with `boost_tree` instead of `linear_reg` and rerun Worked example 9. Does any hub's boosted fit lean on temperature the way the usgc linear fit does?
5. Using `nfit`, run `method="morris"` per hub. Confirm there are no aggregate rows, then explain from the source comment in `py_sensitivity/compare.py` why averaging `mu_star` across hubs would mislead.
