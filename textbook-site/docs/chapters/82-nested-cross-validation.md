# Chapter 25: Nested cross-validation

You tune a model with 5-fold CV, pick the best penalty, and report that fold-averaged RMSE to the desk. The number is the best of several noisy scores, so it flatters the model. It tells you how well the best candidate did on the folds that chose it, not how well the whole "tune, then pick" recipe will do on data it hasn't seen.

Nested cross-validation scores the recipe, so the winner never grades itself. An inner loop tunes and picks on each outer analysis set. An outer loop then scores that pick on rows the tuning never touched. The outer mean is the number to report.

If you act on the result, here's the short version. On the synthetic data below, 3 outer folds each tuned over a 6-row grid and scored RMSE 0.530 (standard error 0.029). That is the estimate for the procedure. The deployable model is a separate fit, and it picked a different penalty from the one the outer folds chose, which is normal.

If you build the pipeline, the rest of the chapter covers `nested_resamples()`, the nested tuner family, selection rules, `nested_final_fit()`, comparing many workflows, per-series nesting for panels, and the two MCP tools that report these scores.

## Learning Objectives

- Explain why the best inner-CV score is optimistic, and what the outer mean estimates instead
- Build a nested design with `nested_resamples()` and read `describe()`
- Run `nested_tune_grid()` (or any of the seven tuners) and read `collect_metrics()`, `collect_selections()` and `agreement()`
- Choose a selection rule with `SelectionRule`, and see how `one_std_err` changes the pick
- Fit the deployable model with `nested_final_fit()`, including the `inside=` rule for custom inner constructors
- Compare several workflows on one design with `nested_workflow_map()`, and say why ranking them is still a selection
- Nest per series on a stacked panel with `nested_tune_per_group()`
- Read the held-out and nested lines that the MCP tuning tools report

```mermaid
flowchart LR
    A["All rows"] --> B["Outer fold: analysis rows"]
    B --> C["Inner CV tunes and picks a candidate"]
    C --> D["Refit the pick on the outer analysis rows"]
    D --> E["Score on the outer assessment rows"]
    E --> F["Outer mean and std_err estimate the whole procedure"]
    A --> G["nested_final_fit replays the tuning on all rows"]
    G --> H["Deployable model"]
```

## Two meanings of "nested"

In this library "nested" already meant something else. `fit_nested()` and `time_series_nested_cv()` fit or resample each group of a panel separately (Chapter 44). That is per-group modelling, and `time_series_nested_cv()` is single-level CV for each group. It is not nested cross-validation.

The functions in this chapter do the Varma and Simon (2006) thing: tune inside, evaluate outside. The names `nested_resamples`, `nested_tune_*` and `nested_final_fit` follow the R package `nestedtune`. `fit_nested()` is untouched.

## The scenario

The data are **synthetic**, generated from a seeded random number generator so every number below can be rerun. 160 rows, two predictors, and `y = 2*x1 - x2 + noise` with noise standard deviation 0.5. The model is an elastic-net `linear_reg()` with `penalty` and `mixture` marked `tune()`, over a 6-row grid.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_rsample import nested_resamples, vfold_cv
from py_tune import (nested_tune_grid, nested_final_fit, SelectionRule, tune)
from py_workflows import workflow
from py_yardstick import metric_set, rmse, mae

rng = np.random.default_rng(42)
n = 160
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.5, size=n)

wf = (workflow().add_formula("y ~ x1 + x2")
      .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")))
grid = pd.DataFrame({"penalty": [0.001, 0.001, 0.1, 0.1, 1.0, 1.0],
                     "mixture": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]})
```

## Build the design

`nested_resamples(data, outside, inside)` takes the outer resamples and a function that builds the inner resamples from each outer analysis set.

```python
inner = lambda d: vfold_cv(d, v=3, seed=2)
design = nested_resamples(df, vfold_cv(df, v=3, seed=1), inner)
print(design.describe())
```

```text
  outer_id inner_id  n_outer_analysis  n_outer_assess  n_analysis  n_assess
0   Fold01   Fold01               106              54          70        36
1   Fold01   Fold02               106              54          71        35
2   Fold01   Fold03               106              54          71        35
3   Fold02   Fold01               107              53          71        36
...
```

Nine rows: 3 outer folds times 3 inner folds each. Each outer fold holds out 53 or 54 rows. Its inner folds split only the other 106 or 107. Inner indices address rows of the parent `df`, and the function checks that they sit inside the outer analysis set before it returns. A leaky or unbuildable design raises `NestedDesignError`, with the problems in `.findings`. Pass `validate="warn"` or `"off"` to relax that.

![A grid of 12 colour strips over the 160 data rows. Each outer fold has one strip, with analysis rows in blue and assessment rows in orange, followed by three inner strips. The inner strips leave the outer assessment rows in grey and split only the rest.](../images/ch82_nested_design.png)

*The design printed above, drawn row by row. The grey cells in each inner strip are the 53 or 54 outer assessment rows, which the inner folds never see.*

## Run the nested tuner

```python
res = nested_tune_grid(wf, design, grid=grid, metrics=metric_set(rmse, mae), seed=7,
                       select=SelectionRule("best", metric="rmse", maximize=False))
print(res.collect_metrics())
```

```text
  metric      mean  n   std_err       std
0   rmse  0.530439  3  0.028689  0.049691
1    mae  0.427042  3  0.037021  0.064123
```

This is the estimate of the whole procedure: three outer scores averaged, with their standard error. The cost is the number of fits. Here 3 outer folds times 3 inner folds times 6 grid rows is 54 inner fits, plus 3 outer fits. A grid of 100 and 5 by 5 folds is 2,500 inner fits.

Two readers say what the folds chose:

```python
print(res.collect_selections())
print(res.agreement())
```

```text
  outer_id  penalty  mixture metric      mean
0   Fold01    0.001      0.0   rmse  0.498754
1   Fold02    0.001      0.0   rmse  0.516601
2   Fold03    0.001      0.0   rmse  0.533218

   penalty  mixture  n  prop
0    0.001      0.0  3   1.0
```

Every outer fold picked penalty 0.001 with mixture 0. `agreement()` counts how often each candidate won; a proportion of 1.0 means the procedure was stable here. If it were spread across the grid, the chosen penalty would be mostly noise and you'd want to say so.

![Left: inner 3-fold RMSE of the six grid candidates for each outer analysis set; right: per outer fold, the best inner score next to the outer score on untouched rows, with the outer mean as a dashed line](../images/ch82_inner_vs_outer.png)

*Left: five of the six candidates are within about 0.04 RMSE of each other in every fold, and only penalty 1 with mixture 1 is clearly worse (about 1.6). The grid is flat, which is why the winner can change between runs. Right: the best inner scores (0.499, 0.517, 0.533) average 0.516, and the outer scores (0.584, 0.486, 0.521) average 0.530. The outer score is higher in only one fold of three (Fold01, by 0.085) and lower in the other two, so the 0.014 mean gap is small against the outer standard error of 0.029. This run shows the direction of the optimism, not its size.*

> **Note:** `std_err` here comes from 3 outer folds. With so few, treat it as a rough size only. More outer folds give a steadier outer mean at a higher price.

The same call exists for all seven tuners: `nested_tune_random`, `_bayes`, `_race_anova`, `_race_win_loss`, `_sim_anneal` and `_genetic`, each keeping that tuner's own keyword arguments. `nested_tune(workflow, resamples, tuner=...)` is the general form, and `nested_fit_resamples()` gives the same result shape for a workflow with nothing to tune.

## Selection rules

`SelectionRule` says how each fold picks from its inner results. `"best"` takes the lowest RMSE. `"one_std_err"` takes the simplest candidate within one standard error of the best. `"pct_loss"` and `"desirability"` mirror `tune::select_by_pct_loss` and the `desirability2` package.

"Simplest" needs an ordering, because a penalty grid has no built-in notion of complexity. You supply it with `order_by` and `descending`, both as lists:

```python
rule = SelectionRule("one_std_err", metric="rmse", maximize=False,
                     order_by=["penalty"], descending=[True])
res_se = nested_tune_grid(wf, design, grid=grid, metrics=metric_set(rmse, mae),
                          seed=7, select=rule)
print(res_se.collect_selections()[["outer_id", "penalty"]].to_string(index=False))
```

```text
outer_id  penalty
  Fold01      1.0
  Fold02      1.0
  Fold03      1.0
```

`descending=[True]` says a higher penalty means a simpler model, so ties within one standard error go to the largest penalty. Here that took penalty 1.0 in every fold, where `"best"` took 0.001. Whether that is good depends on the data. The point is that the rule changes the pick, and the nested outer score tells you whether it changed the performance.

Here it didn't. Under `"best"` the outer RMSE was 0.5304 (standard error 0.0287). Under `"one_std_err"` it was 0.5304 (0.0263), with per-fold scores 0.577, 0.486 and 0.528 against 0.584, 0.486 and 0.521. On a flat grid the simpler penalty costs nothing measurable. The left panel of the figure at the end of the per-series section plots those two sets of folds.

> **Warning:** `order_by="penalty"` raises `ValueError: order_by must be a sequence of column names, not a string`, and `descending=True` raises a matching error. Pass lists.

## Fit the model you will deploy

The outer folds exist to score the procedure. They don't produce the model you ship. `nested_final_fit()` replays the recorded procedure on all rows: it rebuilds the inner design on the full data, tunes with the same tuner, arguments, metrics and rule, and fits the winner.

```python
final = nested_final_fit(res, wf, data=df)
```

With a lambda as the inner constructor this raises:

```text
ValueError: The design's inner constructor '<lambda>' is not a py_rsample function,
so it cannot be rebuilt by name. Pass it as inside=<the function>.
```

The record keeps the constructor's name, not its code, so it can only rebuild a `py_rsample` function by itself. Hand it your function:

```python
final = nested_final_fit(res, wf, data=df, inside=inner)
print(final.selected)
print(final.predict(df.head(3)))
```

```text
{'penalty': 0.1, 'mixture': 0.0}
      .pred
0  1.569614
1 -1.293849
2 -0.686077
```

Look at `selected`: penalty 0.1, while every outer fold chose 0.001. That is no bug. The final tuning runs on all 160 rows with its own inner folds, and with a flat grid a different candidate can win. The outer folds score the recipe "tune this grid and take the best"; they don't certify that any particular penalty is right. Report the nested `collect_metrics()` as the performance estimate; the full-data tuning metrics of the final fit are optimistic.

`nested_final_fit()` also refuses a workflow that differs from the one that was tuned (model type, engine, arguments, formula or recipe steps, case weights, postprocessor) and raises `NestedWorkflowMismatchError`, a `ValueError`. It ignores `model_name`.

## Compare many workflows on one design

`nested_workflow_map()` runs every workflow in a `WorkflowSet` on the same design with the same master seed, so per-fold seeds are identical across workflows. A workflow with nothing to tune goes through `nested_fit_resamples()`.

```python
from py_workflowsets import WorkflowSet
wf_x1 = (workflow().add_formula("y ~ x1")
         .add_model(linear_reg().set_engine("sklearn")))
ws = WorkflowSet.from_workflows([wf, wf_x1], ids=["tuned", "x1_only"])
nm = ws.nested_workflow_map(design, fn="nested_tune_grid",
                            tuner_args={"tuned": {"grid": grid}},
                            metrics=metric_set(rmse), seed=7)
print(nm.collect_metrics())
```

```text
  wflow_id metric      mean  n   std_err       std
0    tuned   rmse  0.530439  3  0.028689  0.049691
1  x1_only   rmse  1.133668  3  0.084120  0.145700
```

`tuner_args` is either shared by every workflow or keyed by `wflow_id`, as here. The result also has `collect_selections`, `collect_inner_metrics`, `collect_predictions`, `collect_notes` and `agreement`, each leading with `wflow_id`. `rank_results()` is there for convenience, but picking the top workflow from these numbers is itself a selection, so the winner's mean is optimistic. To get an unbiased number for "tune, then pick the best workflow", nest that choice inside another outer loop.

## One design per series

On a stacked panel, a single pooled design lets one series' rows tune another's model. `nested_tune_per_group()` builds a design inside each series. It takes the outer and inner constructors with their arguments separately, and tuner arguments in `tuner_args`:

```python
from py_workflowsets import nested_tune_per_group

def series(name, seed, slope, noise):
    r = np.random.default_rng(seed); m = 120
    d = pd.DataFrame({"x1": r.normal(size=m), "x2": r.normal(size=m), "series": name})
    d["y"] = slope * d.x1 - d.x2 + r.normal(scale=noise, size=m)
    return d

g = pd.concat([series("a", 10, 2.0, 0.3), series("b", 11, 0.5, 1.5)], ignore_index=True)
pg = nested_tune_per_group(wf, g, "series",
                           outside=vfold_cv, outside_args={"v": 3, "seed": 1},
                           inside=vfold_cv, inside_args={"v": 3, "seed": 2},
                           tuner_args={"grid": grid}, metrics=metric_set(rmse), seed=7)
print(pg.collect_metrics())
```

```text
  group metric      mean  n   std_err       std
0     a   rmse  0.296931  3  0.015538  0.026913
1     b   rmse  1.596276  3  0.143155  0.247951
```

Series `a` has a clean signal and series `b` is noisy, so `b` scores worse and has a wider standard error. That is the number each series' owner needs. Groups with fewer than `min_group_size` rows (default 30), and groups where every outer fold failed, go to `.skipped` rather than falling back to pooled data. Here `pg.skipped` was empty. `per_group_prep=False` is refused.

![Three panels of outer-fold RMSE dots with mean and standard error: best against one_std_err selection, the tuned and x1-only workflows, and series a against series b](../images/ch82_nested_comparisons.png)

*Each dot is one of the 3 outer folds. Left: the two selection rules land on the same mean. Middle: the tuned workflow (0.530) sits far under the x1-only one (1.134), and no fold overlaps. Right: series `a` scores 0.297 with a tight spread, series `b` scores 1.596 with a fold range of 1.32 to 1.80. With 3 folds each standard error is a rough size, not an interval.*

## The other tuners, and a second rule

Each wrapper takes the keyword arguments of its own tuner. `nested_tune_grid()` wants `grid=`. `nested_tune_random()` wants `param_info=` and `size=`. `nested_tune_bayes()` wants `param_info=` and a `control=` from `control_bayes()`. The racing wrappers take `grid=`, `param_info=` and a `control=` from `control_race()`. Seed, metrics and selection rule work the same everywhere. Same design and workflow as above:

```python
from py_tune import (nested_tune_random, nested_tune_race_anova, nested_tune_bayes,
                     control_race, control_bayes)

pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
ms = metric_set(rmse)
runs = {}
runs["grid"] = nested_tune_grid(wf, design, grid=grid, metrics=ms, seed=7)
runs["random"] = nested_tune_random(wf, design, param_info=pi, size=6, metrics=ms, seed=7)
runs["race_anova"] = nested_tune_race_anova(wf, design, grid=grid, param_info=pi,
                                            control=control_race(burn_in=2), metrics=ms, seed=7)
runs["bayes"] = nested_tune_bayes(wf, design, param_info=pi,
                                  control=control_bayes(n_initial=3, n_iter=2),
                                  metrics=ms, seed=7)
rows = [{"tuner": k, **r.collect_metrics().iloc[0][["mean", "std_err"]].astype(float).round(4)}
        for k, r in runs.items()]
print(pd.DataFrame(rows).to_string(index=False))
print(runs["random"].collect_selections()[["outer_id", "penalty", "mixture"]].round(4)
      .to_string(index=False))
```

```text
     tuner   mean  std_err
      grid 0.5304   0.0287
    random 0.5308   0.0279
race_anova 0.5304   0.0287
     bayes 0.5315   0.0286
outer_id  penalty  mixture
  Fold01   0.0026   0.2960
  Fold02   0.0012   0.4438
  Fold03   0.0045   0.4857
```

Random search and Bayesian search draw penalties off the 6-row grid, so their picks are continuous values such as 0.0026. Racing was no different from the grid here: with 3 inner folds there is little to drop early. The sim-anneal and genetic wrappers follow the same pattern (`param_info=` plus a `control=`). I didn't run them for this chapter.

![Outer RMSE mean with a one standard error bar for the grid, random, race_anova and bayes tuners](../images/ch82_tuner_outer_scores.png)

*All four tuners land within 0.001 of 0.530, far inside the standard error of about 0.028. On a flat grid the choice of tuner changes which penalty wins, and doesn't change the outer score.*

`SelectionRule("pct_loss", ...)` is the third rule. It drops candidates more complex than the best, then takes the first whose loss against the best is under `limit` percent. It needs `order_by`, like `one_std_err`. The limit moves the pick:

```python
out = []
for lim in (0.01, 0.1, 1):
    rule = SelectionRule("pct_loss", metric="rmse", maximize=False,
                         order_by=["penalty"], descending=[True], limit=lim)
    r = nested_tune_grid(wf, design, grid=grid, metrics=ms, seed=7, select=rule)
    m = r.collect_metrics().iloc[0]
    out.append({"limit": lim, "penalty_per_fold": r.collect_selections()["penalty"].tolist(),
                "rmse": round(m["mean"], 4), "std_err": round(m["std_err"], 4)})
print(pd.DataFrame(out).to_string(index=False))
```

```text
 limit      penalty_per_fold   rmse  std_err
  0.01 [0.001, 0.001, 0.001] 0.5304   0.0287
  0.10       [0.1, 0.1, 0.1] 0.5304   0.0284
  1.00       [1.0, 1.0, 1.0] 0.5304   0.0263
```

A tight limit keeps the best candidate. Each looser limit lets a simpler (higher penalty) one through. The outer RMSE stays at 0.5304 throughout.

![Selected penalty in each outer fold for pct_loss limits of 0.01, 0.1 and 1, on a log axis](../images/ch82_pct_loss_picks.png)

*Every fold makes the same pick at a given limit: 0.001, 0.1 and 1.0 for limits 0.01, 0.1 and 1.*

`extract_procedure()` returns a copy of the recorded procedure as a dict. `nested_final_fit()` accepts it in place of the results, with `data=`:

```python
from py_tune import extract_procedure
p = extract_procedure(runs["grid"])
print(p["tuner"], p["seed"], sorted(p["tuner_args"]), p["select"]["rule"])
final = nested_final_fit(p, wf, data=df, inside=inner)
print(final.selected)
```

```text
grid 7 ['grid'] best
{'penalty': 0.1, 'mixture': 0.0}
```

The dict is a record you can store next to the nested score. It holds the tuner name, its arguments, the metrics, the seed and the selection rule. Hand `nested_final_fit()` a different workflow and it raises `NestedWorkflowMismatchError`. With a formula of `y ~ x1` against the tuned `y ~ x1 + x2`, the message begins "workflow is not the workflow the nested run in results was built around. The preprocessor differs in formula".

`select_by_desirability()` and `DesirabilityGoal` are also exported from `py_tune`. This chapter doesn't run them.

## Time series data

For ordered data, build the outer and inner resamples with `time_series_cv()` (key arguments `initial=`, `assess=` and `slice_limit=`; there is no `v=`) so each assessment set follows its analysis set. The default `validate="raise"` check confirms that inner indices lie inside the outer analysis set; it doesn't know your series is ordered, so choosing time-aware constructors is on you. Don't use `vfold_cv()` on a series with serial correlation and then read the outer score as a forecast error. The runs above use `vfold_cv()` on independent synthetic rows. The next section builds a `time_series_cv()` design on real gas-demand data.

## Reading the design and the result objects

The examples so far used synthetic rows. This section runs the same functions on two years of daily gas demand from `_md/__data/european_gas_demand_weather_data.csv`, with `time_series_cv()` at both levels. It also names the three classes those functions return: `NestedResamples` (the design), `NestedResultsSet` (one nested run per workflow) and `NestedTuneGroupResults` (one nested run per series). The grids have three rows, so each block runs in under 10 seconds.

### `NestedResamples`

`nested_resamples()` returns a `NestedResamples`. `outer` is the outer rset, `inner` is a list with one inner rset per outer split, and `outer_ids` names the outer splits. Iterating it yields `(outer_split, inner_rset)` pairs. `inner_for(outer_id)` returns one inner rset. `check()` reruns the nested checks and returns the design, and `audit()` returns a `ResampleAudit` ([Chapter 18](10-resampling-for-evaluating-performance.md#the-resample-classes-and-auditing-them-with-resampleaudit)) instead of raising.

```python
import warnings
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import nested_resamples, time_series_cv
from py_tune import nested_tune_grid, tune
from py_workflows import workflow
from py_yardstick import metric_set, rmse, mae
warnings.filterwarnings("ignore", category=UserWarning)

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = (gas[(gas["country"] == "Germany") & (gas["date"] >= "2022-01-01")
          & (gas["date"] < "2024-01-01")].reset_index(drop=True))

outer_args = {"date_column": "date", "initial": "365 days", "assess": "90 days",
              "slice_limit": 3}
inner_args = {"date_column": "date", "initial": "180 days", "assess": "60 days"}
design = nested_resamples(de, time_series_cv, time_series_cv, outside_args=outer_args,
                          inside_args=inner_args, date_column="date")
print(type(design).__name__, len(design), design.outer_ids)
for outer_split, inner_rset in design:
    print(outer_split.analysis()["date"].max().date(), outer_split.assessment()["date"].min().date(),
          type(inner_rset).__name__, len(inner_rset))
first_inner = design.inner_for(design.outer_ids[0])
print([len(s.assessment()) for s in first_inner])
audit = design.audit()
print(type(audit).__name__, audit.scheme, audit.n_folds, audit.ok)
print(design.check() is design)
```

```text
NestedResamples 3 ['Slice001', 'Slice002', 'Slice003']
2022-12-31 2023-01-01 TimeSeriesCV 3
2023-03-31 2023-04-01 TimeSeriesCV 4
2023-06-29 2023-06-30 TimeSeriesCV 6
[60, 60, 60]
ResampleAudit forward 3 True
True
```

Each outer split trains on everything up to a date and assesses the next 90 days. The inner rset is built on that outer training set alone, so it grows from 3 to 6 folds as the outer window grows. Every assessment set starts the day after its training set ends. The inner constructor has no `slice_limit` on purpose. `slice_limit` keeps the earliest slices, and every expanding outer window starts on 2022-01-01, so a limit of 2 would give each outer fold the same two inner folds.

### `NestedResultsSet`

`WorkflowSet.nested_workflow_map()` (and `nested_workflow_map()`) returns a `NestedResultsSet`. Here a tuned lasso, a tuned nearest-neighbour model and an untuned temperature-only regression share the design:

```python
from py_parsnip import nearest_neighbor
from py_workflowsets import WorkflowSet

f = "gas_demand ~ temperature + wind_speed"
lasso = workflow().add_formula(f).add_model(
    linear_reg(penalty=tune(), mixture=1.0).set_engine("sklearn"))
knn = workflow().add_formula(f).add_model(
    nearest_neighbor(neighbors=tune()).set_mode("regression"))
ols = workflow().add_formula("gas_demand ~ temperature").add_model(linear_reg())
ws = WorkflowSet.from_workflows([lasso, knn, ols], ids=["lasso", "knn", "ols_temp"])
nm = ws.nested_workflow_map(
    design, fn="nested_tune_grid",
    tuner_args={"lasso": {"grid": pd.DataFrame({"penalty": [1.0, 100.0, 1000.0]})},
                "knn": {"grid": pd.DataFrame({"neighbors": [5, 15, 30]})}},
    metrics=metric_set(rmse, mae), seed=11)
print(type(nm).__name__, nm.wflow_ids, nm.routes)
print(nm.collect_metrics(type="wide").round(0).to_string(index=False))
print(nm.collect_selections().to_string(index=False))
```

```text
NestedResultsSet ['lasso', 'knn', 'ols_temp'] {'lasso': 'nested_tune_grid', 'knn': 'nested_tune_grid', 'ols_temp': 'nested_fit_resamples'}
wflow_id    rmse     mae
   lasso 13179.0 11029.0
     knn 13962.0 11487.0
ols_temp 13358.0 11305.0
wflow_id outer_id  penalty metric         mean  neighbors
   lasso Slice001      1.0   rmse 17645.450845        NaN
   lasso Slice002      1.0   rmse 16451.039828        NaN
   lasso Slice003      1.0   rmse 15538.222965        NaN
     knn Slice001      NaN   rmse 18014.412804       15.0
     knn Slice002      NaN   rmse 16730.139931       15.0
     knn Slice003      NaN   rmse 16076.547113       15.0
ols_temp Slice001      NaN    NaN          NaN        NaN
ols_temp Slice002      NaN    NaN          NaN        NaN
ols_temp Slice003      NaN    NaN          NaN        NaN
```

`routes` shows that `ols_temp`, with nothing to tune, went through `nested_fit_resamples`. `collect_metrics(type="wide")` puts one column per metric, holding the outer mean. `collect_selections()` takes the union of the parameter columns, so each workflow has NaN in the other's column, and the untuned workflow has NaN everywhere. The `mean` there is the winning candidate's inner score. Every fold picked the smallest penalty and 15 neighbours.

The remaining readers, the ranking and the per-workflow lookups:

```python
inner = nm.collect_inner_metrics()
print(inner.shape, list(inner.columns))
preds = nm.collect_predictions()
print(preds.shape, list(preds.columns))
print(preds.groupby("wflow_id").size().to_string())
print(nm.agreement().to_string(index=False))
print(nm.rank_results(metric="rmse").round(0).to_string(index=False))
print(type(nm["lasso"]).__name__, nm.extract_workflow("ols_temp") is ols)
```

```text
(156, 8) ['wflow_id', 'outer_id', 'metric', 'value', '.resample', '.config', 'penalty', 'neighbors']
(810, 8) ['wflow_id', 'outer_id', '.pred', 'gas_demand', 'id', '.row', '.resample', '.config']
wflow_id
knn         270
lasso       270
ols_temp    270
wflow_id  penalty  n  prop  neighbors
   lasso      1.0  3   1.0        NaN
     knn      NaN  3   1.0       15.0
 rank wflow_id                route metric    mean  std_err  n
    1    lasso     nested_tune_grid   rmse 13179.0    949.0  3
    2 ols_temp nested_fit_resamples   rmse 13358.0   1140.0  3
    3      knn     nested_tune_grid   rmse 13962.0   1076.0  3
NestedTuneResults True
```

- `collect_inner_metrics()` has one row per tuned workflow, outer fold, inner fold, candidate and metric. That is 13 inner folds (3 + 4 + 6) times 3 candidates times 2 metrics, or 78 rows for each of the two tuned workflows.
- `collect_predictions()` holds the outer assessment predictions: 3 outer folds of 90 days, so 270 rows per workflow.
- `agreement()` leaves out the untuned workflow, because it selects nothing.
- `rank_results()` orders by the outer mean. The lasso leads the temperature-only model by 179 RMSE, and the standard errors are about 950 and 1,140. Picking the top row is a further selection that the outer loop did not nest, so read this as a tie.
- `nm["lasso"]` is the plain `NestedTuneResults` for one workflow, and `extract_workflow()` returns the workflow as it was passed in.

### `NestedTuneGroupResults`

`nested_tune_per_group()` returns a `NestedTuneGroupResults`. `by_group` maps each tuned series to its `NestedTuneResults`, `groups` lists them, and `skipped` maps each untuned series to the reason. The panel below has four countries with 730 days each, plus 25 days of Luxembourg to show a skip:

```python
from py_workflowsets import nested_tune_per_group

recent = gas[(gas["date"] >= "2022-01-01") & (gas["date"] < "2024-01-01")]
panel = recent[recent["country"].isin(["Germany", "Italy", "Netherlands", "Spain"])]
lux = recent[recent["country"] == "Luxembourg"].head(25)
panel = pd.concat([panel, lux]).sort_values(["country", "date"]).reset_index(drop=True)

pg = nested_tune_per_group(
    lasso, panel, "country",
    outside=time_series_cv, outside_args=outer_args,
    inside=time_series_cv, inside_args=inner_args,
    tuner_args={"grid": pd.DataFrame({"penalty": [1.0, 100.0, 1000.0]})},
    metrics=metric_set(rmse), seed=11, date_column="date")
print(type(pg).__name__, pg.groups, dict(pg.skipped))
print(pg.collect_metrics().round(0).to_string(index=False))
print(pg.collect_selections()[["group", "outer_id", "penalty"]].to_string(index=False))
print(pg.agreement(by_group=False).to_string(index=False))
notes = pg.collect_notes()
print(notes.shape, list(notes.columns))
```

```text
NestedTuneGroupResults ['Germany', 'Italy', 'Netherlands', 'Spain'] {'Luxembourg': '25 rows < min_group_size=30'}
      group metric    mean  n  std_err    std
    Germany   rmse 13179.0  3    949.0 1644.0
      Italy   rmse 12151.0  3   1818.0 3149.0
Netherlands   rmse  6583.0  3    600.0 1039.0
      Spain   rmse 13086.0  3    948.0 1642.0
      group outer_id  penalty
    Germany Slice001      1.0
    Germany Slice002      1.0
    Germany Slice003      1.0
      Italy Slice001      1.0
      Italy Slice002      1.0
      Italy Slice003      1.0
Netherlands Slice001      1.0
Netherlands Slice002      1.0
Netherlands Slice003      1.0
      Spain Slice001      1.0
      Spain Slice002      1.0
      Spain Slice003      1.0
 penalty  n  prop
     1.0 12   1.0
(0, 5) ['group', 'outer_id', 'stage', 'type', 'message']
```

Luxembourg's 25 rows are under `min_group_size=30`, so it went to `skipped` with that reason, and no pooled data were used for it. (The skip also raises a `UserWarning`, which this block filters out.) Germany's outer RMSE, 13,179, is the same number the lasso got on the single-country design above, because the German rows and the folds are the same. `agreement(by_group=False)` pools the 12 completed folds: all chose penalty 1. With two predictors and about 365 to 545 training days, the lightest shrinkage wins everywhere, and this grid tells you little more than that. `collect_notes()` is empty because no fold failed. It would list failed folds with their stage and message.

## The MCP tools

The MCP server reports both ideas in plain text.

- `tune_hyperparameters` used to report only the inner best score. It now also scores the finalised winner on a held-out test split and prints it on its own line, `Held-out test <metric>`. That is a single split, so it works as a check and leaves the nested estimate to the outer mean.
- `run_nested_tuning` builds an outer by inner design (`time_series_cv` when you pass a `date_column`, otherwise `vfold_cv`), runs any of the seven tuners, and reports the outer mean and standard error as the unbiased estimate of the tuning procedure, plus per-fold selections and the `agreement()` table.

> **Note:** The resampling guide used to describe running `tune_grid()` on each outer fold as "unbiased nested CV". Single-level tuning on a fold doesn't do that, and the wording is gone. The function names in this chapter are the supported route.

## Limits

- Cost multiplies. Outer folds times inner folds times candidates, plus the final fit.
- Nested CV scores a procedure. It doesn't say which hyperparameter is right, and the final model can differ from every outer pick, as it did above.
- With few outer folds the outer standard error is rough.
- If you also choose among workflows or feature sets using these numbers, that choice needs its own outer loop.
- The examples use a linear model on 160 synthetic rows. They show the mechanics and the reader outputs. How large the optimism gap is on your data is something to measure: compare the best inner score with the outer mean on your own problem.

> **Note:** Chapter 26 runs the same nested design with the genetic, racing and annealing tuners and inspects the `NestedFinalFit` object.

## Summary

- The best inner-CV score is the best of several noisy numbers. Nested CV scores the whole tune-and-pick recipe on rows tuning never saw.
- `nested_resamples(data, outside, inside)` builds the design; `describe()` lists outer by inner folds, and a leaky design raises `NestedDesignError`.
- `nested_tune_grid()` and its six siblings return outer `mean`, `n`, `std_err` and `std` from `collect_metrics()`, per-fold picks from `collect_selections()`, and win counts from `agreement()`.
- On the synthetic data, the outer RMSE was 0.530 with standard error 0.029. All three folds chose penalty 0.001 under `"best"` and penalty 1.0 under `"one_std_err"` with `order_by=["penalty"], descending=[True]`.
- `order_by` and `descending` are lists. `nested_final_fit()` needs `inside=` for a custom inner constructor, and its selected penalty (0.1) differed from the folds' pick.
- `nested_workflow_map()` ran two workflows on one design (RMSE 0.530 against 1.134); ranking them is still a selection.
- `nested_tune_per_group()` gave per-series scores of 0.297 and 1.596 and sends undersized series to `.skipped`.
- The other wrappers keep their own tuner's keywords. Random, Bayes and race_anova landed on an outer RMSE of 0.531, 0.532 and 0.530. `pct_loss` limits of 0.01, 0.1 and 1 picked penalties 0.001, 0.1 and 1.0, and `extract_procedure()` returns the recorded procedure for `nested_final_fit()`.
- `tune_hyperparameters` now prints a held-out test score; `run_nested_tuning` prints the nested estimate.

## Exercises

1. Rerun the demo with a 24-row grid and `v=5` for both loops. How many inner fits is that, and how long does it take?
2. Change `descending=[True]` to `[False]` with the `one_std_err` rule. Which penalty wins, and what does the outer RMSE do?
3. Compute the plain inner-CV best RMSE from `tune_grid()` on the full data and compare it with the outer mean. Which is lower?
4. Build the design with `time_series_cv()` on a dated series and check that every assessment set follows its analysis set.
5. Add a third workflow to the `WorkflowSet` and rerun `nested_workflow_map()`. Does the ranking change?
6. In `nested_tune_per_group()`, give series `b` only 20 rows. What lands in `.skipped`?
