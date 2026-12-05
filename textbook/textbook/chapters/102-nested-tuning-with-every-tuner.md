# Chapter 26: Nested tuning with the genetic, racing and annealing tuners

[Chapter 25](82-nested-cross-validation.md) built a nested design, tuned an elastic net inside every outer fold and reported the outer mean as the score of the whole "tune, then pick" procedure. It ran four of the seven nested tuners (grid, random, Bayes and ANOVA racing) and named the other three without running them.

This chapter runs those three: `nested_tune_genetic()`, `nested_tune_race_win_loss()` and `nested_tune_sim_anneal()`. It also opens the objects Chapter 25 only used: the `TUNERS` registry behind `nested_tune(..., tuner=...)`, the per-fold `NestedFoldRecord`, the `NestedFinalFit` that `nested_final_fit()` returns, fold weights from `calculate_resample_weights()`, and the workflow-set pieces `MAP_ORCHESTRATORS` and `WorkflowSetNestedTuneResults`.

The single-level tuners are taught in [Chapter 22](14-iterative-search.md) and their control objects in [Chapter 23](94-tuning-controls-and-selection-steps.md). Read Chapter 25 first; designs and selection rules are not repeated here.

## Learning Objectives

- List the seven nested tuners and the keyword arguments each wrapper keeps for its own tuner
- Decide when a racing, annealing or genetic inner search is worth using in place of a grid
- Run three tuners on one nested design and compare outer mean, standard error, selections and `agreement()`
- Read a `NestedFoldRecord`, and show that the same master seed gives the same result
- Weight outer folds with `calculate_resample_weights()` and `collect_metrics(weights=)`
- Inspect a `NestedFinalFit`, and use `MAP_ORCHESTRATORS` and `WorkflowSetNestedTuneResults`
- Recognise the errors: an unknown tuner name, a wrong tuner argument that is recorded and not raised, and a mismatched workflow

## The scenario

The data are **synthetic** and seeded: 180 rows, three predictors, and `y = 2*x1 - x2 + noise` with noise standard deviation 0.6 (`x3` has no effect). The model is the elastic-net `linear_reg()` of Chapter 25 with `penalty` and `mixture` marked `tune()`. The design has 3 outer folds and 6 inner folds, because racing needs more inner folds than its burn-in.

```python
import inspect
import warnings
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_rsample import nested_resamples, vfold_cv, time_series_cv
from py_tune import (TUNERS, nested_tune, nested_tune_grid, nested_tune_genetic,
                     nested_tune_race_win_loss, nested_tune_race_anova, nested_tune_sim_anneal,
                     control_genetic, control_race, control_sim_anneal, tune)
from py_workflows import workflow
from py_yardstick import metric_set, rmse, mae
warnings.filterwarnings("ignore")

rng = np.random.default_rng(102)
n = 180
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                   "x3": rng.normal(size=n)})
df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.6, size=n)

wf = (workflow().add_formula("y ~ x1 + x2 + x3")
      .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")))
design = nested_resamples(df, vfold_cv, vfold_cv,
                          outside_args={"v": 3, "seed": 1}, inside_args={"v": 6, "seed": 2})
print(len(design), [len(inner) for inner in design.inner])
```

```text
3 [6, 6, 6]
```

The constructors are passed as `vfold_cv` with `outside_args=` and `inside_args=`, with no lambda wrapped around them. `nested_final_fit()` can rebuild a `py_rsample` constructor by name, so it will not need `inside=` later.

## The seven tuners

`py_tune.TUNERS` is the set of names `nested_tune()` accepts for `tuner=`. Each name has a wrapper, `nested_tune_<name>`.

```python
print(sorted(TUNERS))
for f in (nested_tune_genetic, nested_tune_race_win_loss, nested_tune_sim_anneal):
    print(f.__name__, inspect.signature(f))
```

```text
['bayes', 'genetic', 'grid', 'race_anova', 'race_win_loss', 'random', 'sim_anneal']
nested_tune_genetic (workflow, resamples, *, param_info, control=None, **kw)
nested_tune_race_win_loss (workflow, resamples, *, grid=None, param_info=None, control=None, **kw)
nested_tune_sim_anneal (workflow, resamples, *, param_info, initial=None, control=None, **kw)
```

The named arguments are the tuner's own. `**kw` is split in two: the driver options `metrics`, `select`, `seed`, `n_jobs`, `inner_n_jobs`, `on_fold_error` and `verbose` go to `nested_tune()`, and anything else is passed on to the single-level tuner. Chapter 25 gave the arguments of the grid, random, Bayes and ANOVA-race wrappers. For the three new ones:

- `nested_tune_genetic` needs `param_info` and takes a `control=` from `control_genetic()`.
- `nested_tune_race_win_loss` takes `grid=`, `param_info=` and a `control=` from `control_race()`, like the ANOVA race. Before any model is fitted it checks that every inner rset has more splits than `control.burn_in` (default 3).
- `nested_tune_sim_anneal` needs `param_info` and takes `initial=` and a `control=` from `control_sim_anneal()`. `initial` is a parameter dict such as `{"penalty": 0.1, "mixture": 0.5}`, the point the walk starts from. It is not a count. Left as `None`, the start is drawn at random.

The control defaults are sized for single-level tuning: `control_genetic()` is `population_size=50, n_generations=25` and `control_sim_anneal()` is `max_iter=50`. A nested design spends that budget once per outer fold, so set it on purpose.

## When each inner search is worth it

- **Grid.** You already know the handful of candidates worth trying. The cost is fixed (candidates times inner folds), it needs no seed, and every fold scores the same candidates, so `agreement()` is easy to read. Start here.
- **Win-loss racing.** You have a long grid and enough inner folds for early stopping to pay. After `burn_in` folds, candidates that keep losing fold-by-fold comparisons are dropped (a Bradley-Terry model on win/loss records; `race_anova` uses an ANOVA model). It can only choose from the grid.
- **Simulated annealing.** The space is continuous and you want a strict cap on candidates. It walks from one starting point, one candidate per iteration. A short walk from a poor start stays near that start.
- **Genetic.** The space has several dimensions and you can afford `population_size` times `n_generations` candidates per fold. It covers the space more broadly than annealing at a higher price.

```mermaid
flowchart TD
    A["Inner search for each outer fold"] --> B{"A short list of candidates?"}
    B -->|"yes"| C["nested_tune_grid"]
    B -->|"no: a long grid"| D["nested_tune_race_win_loss"]
    B -->|"no: continuous space"| E{"Hard cap on candidates?"}
    E -->|"yes"| F["nested_tune_sim_anneal"]
    E -->|"no: many dimensions"| G["nested_tune_genetic"]
```

None of the three is worth it for a two-parameter linear model on 180 rows. The runs below show the mechanics and how to read the results.

## Three tuners on one design

Same design, workflow, metrics and master seed. The grid has eight rows, three of them deliberately bad (large lasso penalties). The budgets are tiny: 6 individuals for 3 generations, and 8 annealing iterations. The race uses `burn_in=2` and `randomize=False`; the note at the end of this section explains the second setting.

```python
pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
grid = pd.DataFrame({"penalty": [0.001, 0.01, 0.1, 0.3, 1.0, 1.0, 2.0, 3.0],
                     "mixture": [0.5, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0, 1.0]})
ms = metric_set(rmse, mae)
race = control_race(burn_in=2, randomize=False)

runs = {}
runs["grid"] = nested_tune_grid(wf, design, grid=grid, metrics=ms, seed=7)
runs["race_win_loss"] = nested_tune_race_win_loss(wf, design, grid=grid, control=race,
                                                  metrics=ms, seed=7)
runs["sim_anneal"] = nested_tune_sim_anneal(
    wf, design, param_info=pi, initial={"penalty": 0.1, "mixture": 0.5},
    control=control_sim_anneal(max_iter=8), metrics=ms, seed=7)
runs["genetic"] = nested_tune_genetic(
    wf, design, param_info=pi,
    control=control_genetic(population_size=6, n_generations=3), metrics=ms, seed=7)

def inner_rmse(name):
    inner = runs[name].collect_inner_metrics()
    return inner[inner["metric"] == "rmse"]

rows = []
for name, r in runs.items():
    m = r.collect_metrics().set_index("metric").loc["rmse"]
    rows.append({"tuner": name, "mean": round(m["mean"], 4), "std_err": round(m["std_err"], 4),
                 "candidates_per_fold": inner_rmse(name).groupby("outer_id")[".config"]
                 .nunique().tolist(), "inner_fits": len(inner_rmse(name))})
print(pd.DataFrame(rows).to_string(index=False))
```

```text
        tuner   mean  std_err candidates_per_fold  inner_fits
         grid 0.5774   0.0270           [8, 8, 8]         144
race_win_loss 0.5774   0.0270           [8, 8, 8]         134
   sim_anneal 0.5905   0.0411           [9, 9, 9]         162
      genetic 0.5792   0.0279        [18, 18, 18]         324
```

The four outer means sit within 0.014 of each other and the standard errors run from 0.027 to 0.041, so no tuner is measurably better here. What differs is the cost. The grid scored 8 candidates on 6 inner folds in each of 3 outer folds, 144 inner fits. The race scored the same candidates with 134. Annealing scored 9 candidates per fold (the start plus 8 iterations), 162 fits. The genetic search scored 18 per fold (6 individuals times 3 generations), 324 fits. Annealing has the highest mean and the widest standard error, and the selections show why:

```python
picks = pd.concat([runs[k].collect_selections().assign(tuner=k)
                   for k in ("race_win_loss", "sim_anneal", "genetic")])
print(picks[["tuner", "outer_id", "penalty", "mixture", "mean"]].round(4).to_string(index=False))
print(runs["race_win_loss"].collect_selections().equals(runs["grid"].collect_selections()))
print(runs["genetic"].agreement().round(4).to_string(index=False))
```

```text
        tuner outer_id  penalty  mixture   mean
race_win_loss   Fold01   0.0010   0.5000 0.5996
race_win_loss   Fold02   0.0100   0.5000 0.5592
race_win_loss   Fold03   1.0000   0.0000 0.5981
   sim_anneal   Fold01   0.0432   0.5381 0.6065
   sim_anneal   Fold02   0.0803   0.3435 0.5724
   sim_anneal   Fold03   0.0839   0.4503 0.6134
      genetic   Fold01   0.0010   0.3792 0.5996
      genetic   Fold02   0.0163   0.3016 0.5597
      genetic   Fold03   0.0045   0.1799 0.5981
True
 mixture  penalty  n   prop
  0.3792   0.0010  1 0.3333
  0.3016   0.0163  1 0.3333
  0.1799   0.0045  1 0.3333
```

The race can only pick grid rows, and its picks are exactly the grid run's picks (the `True` line). The genetic picks are continuous values with penalties between 0.001 and 0.016. Their inner scores differ from the race's by at most 0.0005, so the surface is flat near the optimum and the extra 190 fits bought nothing. Annealing ended at penalties of 0.04 to 0.08 with slightly worse inner scores: eight steps from a start at penalty 0.1 did not travel far.

Read `agreement()` differently for a search over a continuous range. Two folds almost never land on the same real-valued point, so every candidate wins once with `prop` 0.3333. The table says nothing about stability there; compare the selected values in `collect_selections()` instead.

### What racing dropped

`collect_inner_metrics()` has one row per outer fold, inner fold, candidate and metric. Counting the inner folds each candidate was scored on shows the race. The ANOVA race of Chapter 25 is run with the same grid and control for comparison:

```python
runs["race_anova"] = nested_tune_race_anova(wf, design, grid=grid, control=race,
                                            metrics=ms, seed=7)
def folds_scored(name):
    return inner_rmse(name).groupby(["penalty", "mixture", "outer_id"]).size().unstack("outer_id")
both = folds_scored("race_win_loss").join(folds_scored("race_anova"),
                                          lsuffix="_wl", rsuffix="_anova")
print(both.reset_index().to_string(index=False))
print(len(inner_rmse("race_win_loss")), len(inner_rmse("race_anova")),
      runs["race_anova"].collect_selections().equals(runs["grid"].collect_selections()))
```

```text
 penalty  mixture  Fold01_wl  Fold02_wl  Fold03_wl  Fold01_anova  Fold02_anova  Fold03_anova
   0.001      0.5          6          6          6             6             6             6
   0.010      0.5          6          6          6             6             6             6
   0.100      0.5          6          6          6             6             6             6
   0.300      1.0          6          6          5             2             6             5
   1.000      0.0          6          6          6             6             6             6
   1.000      1.0          5          5          5             2             2             2
   2.000      1.0          5          5          5             2             2             2
   3.000      1.0          5          5          5             2             2             2
134 103 True
```

The `_wl` columns are the win-loss race and the `_anova` columns the ANOVA race. With `burn_in=2` nothing can be dropped before two inner folds are scored. The win-loss race then needed five folds of evidence before it dropped the three large lasso penalties, and it dropped penalty 0.3 only in Fold03, which saved 10 of 144 fits. The ANOVA race dropped the three worst candidates straight after the burn-in and used 103 fits. Both ended on the same selections as the full grid. On this design the win-loss race is the more cautious of the two. Racing pays when there are many inner folds and many clearly poor candidates; with six folds and eight candidates the saving is small either way.

![Left: outer RMSE with a one standard error bar for five tuners. grid, race_win_loss and race_anova are at 0.5774, genetic at 0.5792 and sim_anneal at 0.5905 with the widest bar. Right: the penalty and mixture each outer fold selected, on a log penalty axis. The grid and race picks coincide at penalties 0.001, 0.01 and 1, the genetic picks lie between 0.001 and 0.016, and the annealing picks between 0.04 and 0.08.](../images/ch102_outer_scores_and_picks.png)

Figure: `collect_metrics()` and `collect_selections()` for the five runs so far. The standard error bars overlap for every tuner, and the two races select the same candidates as the full grid.

> **Note:** With the default `control_race(randomize=True)` both racers shuffle the inner folds before racing. A nested race passes each fold's tuning seed to that shuffle, so the same `seed=` gives the same race: two runs of this chapter's win-loss call with `randomize=True` and `seed=7` scored 134 inner fits each and made the same selections. Outside nested tuning, `tune_race_anova()` and `tune_race_win_loss()` take their own `seed=` (default `None`, which draws a fresh order each run). This chapter uses `randomize=False` so that the inner folds stay in their built order and the fold counts below are easy to read.

## The general form: `nested_tune(tuner=...)`

Each wrapper is a thin layer over `nested_tune()`: the named arguments become `tuner_args` and the tuner is picked by name. Use this form when the tuner is a configuration value.

```python
same = nested_tune(wf, design, tuner="sim_anneal",
                   tuner_args={"param_info": pi, "initial": {"penalty": 0.1, "mixture": 0.5},
                               "control": control_sim_anneal(max_iter=8)},
                   metrics=ms, seed=7)
print(same.collect_metrics().equals(runs["sim_anneal"].collect_metrics()),
      same.procedure["tuner"], sorted(same.procedure["tuner_args"]))
for kwargs in ({"tuner": "hyperband", "tuner_args": {"grid": grid}},
               {"tuner": "genetic", "tuner_args": {"param_info": pi, "seed": 1}}):
    try:
        nested_tune(wf, design, **kwargs)
    except ValueError as e:
        print("ValueError:", e)
```

```text
True sim_anneal ['control', 'initial', 'param_info']
ValueError: tuner must be one of ['bayes', 'genetic', 'grid', 'race_anova', 'race_win_loss', 'random', 'sim_anneal'], got 'hyperband'
ValueError: tuner_args may not contain ['seed']: nested_tune sets metrics=, seed= (per-fold, from the master seed) and n_jobs= (inner_n_jobs=) itself.
```

Both errors are raised before any model is fitted. `metrics`, `seed` and `n_jobs` belong to the driver, which hands every fold its own seed, so they are refused inside `tuner_args` (as are `workflow` and `resamples`).

## Reading a `NestedFoldRecord`

`NestedTuneResults.folds` is a tuple with one frozen `NestedFoldRecord` per outer split. The collectors of Chapter 25 are built from these records, and the record is where you look when one fold needs explaining.

```python
fold = runs["genetic"].folds[0]
print(type(fold).__name__, fold.outer_id, fold.completed)
print({k: round(v, 4) for k, v in fold.selected.items()})
print(fold.outer_metrics.round(4).to_string(index=False))
print(fold.outer_predictions.shape, list(fold.outer_predictions.columns))
print(type(fold.inner).__name__, fold.inner.grid.shape)
print(fold.inner.show_best("rmse", n=2).round(4).to_string(index=False))
print(fold.notes.shape, list(fold.notes.columns))
print(fold.tuning_seed, fold.outer_fit_seed, fold.elapsed_s > 0)
```

```text
NestedFoldRecord Fold01 True
{'mixture': 0.3792, 'penalty': 0.001}
metric  value
  rmse 0.5443
   mae 0.4211
(60, 6) ['.pred', 'y', 'id', '.row', '.resample', '.config']
TuneResults (18, 3)
    .config   mean  mixture  penalty
config_0015 0.5996   0.3792    0.001
config_0013 0.5996   0.4328    0.001
(0, 3) ['stage', 'type', 'message']
393969088 1834709978 True
```

Fold01's genetic search scored 18 candidates on the inner folds. The rule picked mixture 0.3792 with penalty 0.001 (inner RMSE 0.5996), and that model scored 0.5443 on the 60 outer assessment rows. `inner` is an ordinary `TuneResults`, so `show_best()` and `select_best()` work on it; it is `None` when tuning did not finish. `notes` has `stage` (`inner_tune`, `select` or `outer_fit`), `type` and `message` rows and is empty here because nothing failed. `completed` is `False`, and `selected` is `{}`, when any stage failed. `elapsed_s` is the fold's wall-clock time.

## Seeds and reproducibility

`seed=` on any nested call is a master seed. `np.random.SeedSequence(seed).spawn(n_outer)` gives one child per outer fold, and each child spawns a tuning seed and an outer-fit seed. The seeded tuners (`random`, `bayes`, `sim_anneal`, `genetic`) receive the tuning seed as their own `seed=`.

```python
ga = dict(param_info=pi, control=control_genetic(population_size=6, n_generations=3),
          metrics=ms)
again = nested_tune_genetic(wf, design, seed=7, **ga)
other = nested_tune_genetic(wf, design, seed=8, **ga)
print(again.collect_selections().equals(runs["genetic"].collect_selections()),
      again.collect_metrics().equals(runs["genetic"].collect_metrics()))
print(other.collect_selections().equals(runs["genetic"].collect_selections()),
      round(other.collect_metrics()["mean"].iloc[0], 4))
print([f.tuning_seed for f in runs["genetic"].folds])
print([f.tuning_seed for f in runs["grid"].folds])
print([int(child.spawn(2)[0].generate_state(1)[0])
       for child in np.random.SeedSequence(7).spawn(3)])
unseeded = nested_tune_grid(wf, design, grid=grid, metrics=ms)
print([(f.tuning_seed, f.outer_fit_seed) for f in unseeded.folds])
```

```text
True True
False 0.581
[393969088, 75971499, 1685402102]
[393969088, 75971499, 1685402102]
[393969088, 75971499, 1685402102]
[(None, None), (None, None), (None, None)]
```

The same seed gives identical selections and identical outer metrics (`True True`). Seed 8 gives different selections and an outer RMSE of 0.5810 against 0.5792, a difference far inside the standard error of 0.028.

The fold seeds depend only on the master seed and the number of outer folds: the genetic run and the grid run carry the same three tuning seeds, and the third list derives them by hand. This is what lets `nested_workflow_map()` give every workflow identical per-fold seeds.

> **Warning:** Without `seed=` the fold seeds are `None`. A genetic, annealing or random-search run then draws different candidates on every call (checked for this chapter), and its outer score cannot be reproduced. Always pass `seed=`; `extract_procedure()` (Chapter 25) stores it.

## A wrong tuner argument is recorded, not raised

`on_fold_error` defaults to `"record"`: a fold that fails becomes a record with `completed=False` and a note, and the run carries on. That suits a long run with one bad fold. It also means a mistake in a tuner argument does not stop the call. Here `initial` is given as a count where this library wants a dict:

```python
bad = nested_tune_sim_anneal(wf, design, param_info=pi, initial=3, metrics=ms, seed=7)
notes = bad.collect_notes()
print(bad.completed, notes["stage"].tolist())
print(notes["message"].iloc[0])
try:
    bad.collect_metrics()
except ValueError as e:
    print("ValueError:", e)
try:
    nested_tune_sim_anneal(wf, design, param_info=pi, initial=3, metrics=ms, seed=7,
                           on_fold_error="raise")
except Exception as e:
    print(type(e).__name__ + ":", e)
```

```text
[False, False, False] ['inner_tune', 'inner_tune', 'inner_tune']
AttributeError: 'int' object has no attribute 'copy'
ValueError: Cannot build this summary: no outer fold completed. See collect_notes() for what went wrong.
AttributeError: 'int' object has no attribute 'copy'
```

The call returned normally. All three folds failed at the `inner_tune` stage with the tuner's own error, which does not mention `initial`. The first visible sign is `collect_metrics()` refusing to summarise. With `on_fold_error="raise"` the same error surfaces at once. Check `results.completed` after every nested run, and use `"raise"` while you are setting a run up.

## Weighting the outer folds

`collect_metrics()` averages the outer folds equally. In an expanding time-series design the folds are not equal: later folds train on more rows. `calculate_resample_weights(rset)` returns one weight per resample, proportional to the size of its analysis set and summing to 1. `collect_metrics(weights=)` takes a mapping `{outer_id: weight}`, so zip the weights with the design's `outer_ids`. The rows of `df` get a daily date here so that `time_series_cv()` can build such a design (see Chapter 25 for time-aware nesting).

```python
from py_tune import calculate_resample_weights

df["date"] = pd.date_range("2024-01-01", periods=n, freq="D")
ts_design = nested_resamples(
    df, time_series_cv, time_series_cv,
    outside_args={"date_column": "date", "initial": "80 days", "assess": "25 days",
                  "slice_limit": 4},
    inside_args={"date_column": "date", "initial": "40 days", "assess": "15 days"},
    date_column="date")
w = calculate_resample_weights(ts_design.outer)
print([len(s.analysis()) for s in ts_design.outer], [round(x, 4) for x in w])

ts_run = nested_tune_grid(wf, ts_design, grid=grid.head(4), metrics=metric_set(rmse), seed=7)
weights = dict(zip(ts_design.outer_ids, w))
print(ts_run.collect_metrics().round(4).to_string(index=False))
print(ts_run.collect_metrics(weights=weights).round(4).to_string(index=False))
print(ts_run.collect_metrics(summarize=False, weights=weights)["value"].round(4).tolist())
```

```text
[80, 105, 130, 155] [0.1702, 0.2234, 0.2766, 0.3298]
metric   mean  n  std_err    std
  rmse 0.6125  4   0.0511 0.1021
metric   mean  n  std_err    std
  rmse 0.6015  4   0.0534 0.1039
[0.7021, 0.5388, 0.6987, 0.5105]
```

The outer analysis sets grow from 80 to 155 rows, so the weights rise from 0.17 to 0.33. The unweighted RMSE is 0.6125 and the weighted one is 0.6015. It is lower because the last and heaviest fold has the lowest RMSE (0.5105) and the first and lightest has the highest (0.7021); `summarize=False` gives those per-fold values, plus a `weight` column. With weights, `mean` is the weighted mean, `std` the unbiased weighted standard deviation, and `std_err` is `std / sqrt(n_eff)` with `n_eff = sum(w)**2 / sum(w**2)`; `n` still counts folds.

Whether to weight is a judgement. Weighting by analysis size says the later folds resemble the model you will deploy, which trains on all rows. It corrects nothing, and with four folds neither standard error is precise. Decide before you look at the two numbers and report which one you used.

The mapping must name every completed fold and no unknown fold, with finite non-negative values. Passing the list `w` itself raises `TypeError: weights must be a mapping {outer_id: weight}`. `calculate_resample_weights()` wants an rset: passing the `NestedResamples` and not its `.outer` raises `TypeError: rset must be an rset object.`

![Left: bars for the four outer-fold weights 0.170, 0.223, 0.277 and 0.330 with analysis sizes 80, 105, 130 and 155 rows. Right: the four outer-fold RMSE values with the unweighted mean 0.6125 and the weighted mean 0.6015 as horizontal lines](../images/ch102_outer_fold_weights.png)

*The expanding time-series design from this section (160 synthetic daily rows, seed 42, four outer folds). The bars are `calculate_resample_weights()`; the right panel shows why the weighted mean sits below the unweighted one, since the heaviest fold has the lowest RMSE.*

## Inspecting the `NestedFinalFit`

`nested_final_fit()` replays the recorded procedure on all rows and returns a frozen `NestedFinalFit`. Chapter 25 used its `selected` and `predict()`. The rest:

```python
from py_tune import nested_final_fit, NestedWorkflowMismatchError

final = nested_final_fit(runs["genetic"], wf)
print(type(final).__name__, type(final.workflow_fit).__name__, type(final.tuning).__name__)
print({k: round(v, 4) for k, v in final.selected.items()})
print(final.tuning_seed, final.fit_seed)
print([int(s.generate_state(1)[0])
       for s in np.random.SeedSequence(7, spawn_key=(2**32 - 1,)).spawn(2)])
print(final.extract_tune_results() is final.tuning, final.extract_workflow() is final.workflow_fit)
print(final.tuning.show_best("rmse", n=1).round(4).to_string(index=False))
print(final.extract_scored_candidates().shape, final.extract_procedure()["tuner"])
print(nested_final_fit(runs["genetic"], wf).selected == final.selected)
```

```text
NestedFinalFit WorkflowFit TuneResults
{'mixture': 0.5533, 'penalty': 0.0168}
1370339627 1421875003
[1370339627, 1421875003]
True True
    .config   mean  mixture  penalty
config_0012 0.5755   0.5533   0.0168
(18, 3) genetic
True
```

- `workflow_fit` (also `extract_workflow()`) is the finalised `WorkflowFit` trained on all rows; `predict(new_data, **kwargs)` calls its `predict`.
- `selected` is what the rule chose on all rows: mixture 0.5533 and penalty 0.0168, none of the three fold picks. For a continuous search that is the normal case.
- `tuning` (also `extract_tune_results()`) is the full-data `TuneResults` the selection came from. It scored 18 candidates, listed by `extract_scored_candidates()`.
- `tuning_seed` and `fit_seed` come from `SeedSequence(seed, spawn_key=(2**32 - 1,)).spawn(2)`, a spawn key no outer fold uses. The fourth line reproduces them from the master seed 7.
- Replaying the procedure again gives the same selection (the last `True`).

> **Warning:** The 0.5755 shown by `show_best()` chose the model, so it flatters the model. Report the nested `collect_metrics()` of the run you passed in.

`nested_final_fit()` compares the workflow you hand it with the identity recorded in the run. Two changed workflows, one with a different formula and one that no longer tunes `mixture`:

```python
wf_formula = (workflow().add_formula("y ~ x1 + x2")
              .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")))
wf_lasso = (workflow().add_formula("y ~ x1 + x2 + x3")
            .add_model(linear_reg(penalty=tune(), mixture=1.0).set_engine("sklearn")))
for other_wf in (wf_formula, wf_lasso):
    try:
        nested_final_fit(runs["genetic"], other_wf)
    except NestedWorkflowMismatchError as e:
        print(isinstance(e, ValueError), str(e))
```

```text
True workflow is not the workflow the nested run in results was built around. The preprocessor differs in formula: recorded {'formula': 'y~x1+x2+x3'}, given {'formula': 'y~x1+x2'}. Hand over the workflow the nested run was built around.
True workflow is not the workflow the nested run in results was built around. The model differs (args: recorded {'intercept': 'True', 'mixture': 'tune()', 'penalty': 'tune()'}, given {'intercept': 'True', 'mixture': '1.0', 'penalty': 'tune()'}). Hand over the workflow the nested run was built around.
```

The message names the part that differs and shows both values. The nested score describes one procedure; a final fit from a different workflow would carry a score that was never measured for it.

## Workflow sets: `MAP_ORCHESTRATORS` and `WorkflowSetNestedTuneResults`

`nested_workflow_map()` (Chapter 25) takes `fn=`, the name of the nested function to run on every workflow. `MAP_ORCHESTRATORS` is the tuple of valid names. A bare `TUNERS` name is also accepted and mapped to its wrapper, as `routes` shows below. The single-level function name (`"tune_grid"`) is not.

```python
from py_workflowsets import MAP_ORCHESTRATORS, WorkflowSet, WorkflowSetNestedTuneResults

print(MAP_ORCHESTRATORS)
ws = WorkflowSet.from_workflows([wf, wf_lasso], ids=["enet", "lasso"])
nm = ws.nested_workflow_map(design, fn="grid", metrics=metric_set(rmse), seed=7,
                            tuner_args={"enet": {"grid": grid.head(2)},
                                        "lasso": {"grid": grid[["penalty"]].head(2)}})
print(nm.routes)
try:
    ws.nested_workflow_map(design, fn="tune_grid", tuner_args={})
except ValueError as e:
    print("ValueError:", e)
```

```text
('nested_tune_bayes', 'nested_tune_genetic', 'nested_tune_grid', 'nested_tune_race_anova', 'nested_tune_race_win_loss', 'nested_tune_random', 'nested_tune_sim_anneal', 'nested_fit_resamples')
{'enet': 'nested_tune_grid', 'lasso': 'nested_tune_grid'}
ValueError: fn must be one of ['nested_tune_bayes', 'nested_tune_genetic', 'nested_tune_grid', 'nested_tune_race_anova', 'nested_tune_race_win_loss', 'nested_tune_random', 'nested_tune_sim_anneal', 'nested_fit_resamples'], got 'tune_grid'
```

`nested_tune_per_group()` (Chapter 25) nests inside each series of a panel. `WorkflowSet.nested_tune_per_group(data, group_col, *, tuner_args=None, **kwargs)` does that for every workflow in a set and returns a `WorkflowSetNestedTuneResults`. `tuner_args` is shared or keyed by `wflow_id`. The other keywords are those of `nested_tune_per_group()`, including `tuner=` (a `TUNERS` name, default `"grid"`) and `min_group_size=30`. The panel has two series of 120 rows and one of 20:

```python
def series(name, seed, slope, noise, m=120):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"x1": r.normal(size=m), "x2": r.normal(size=m),
                      "x3": r.normal(size=m), "series": name})
    d["y"] = slope * d["x1"] - d["x2"] + r.normal(scale=noise, size=m)
    return d

panel = pd.concat([series("a", 10, 2.0, 0.3), series("b", 11, 0.5, 1.5),
                   series("c", 12, 1.0, 1.0, m=20)], ignore_index=True)
gctrl = control_genetic(population_size=6, n_generations=2)
pg = ws.nested_tune_per_group(
    panel, "series", outside=vfold_cv, outside_args={"v": 3, "seed": 1},
    inside=vfold_cv, inside_args={"v": 3, "seed": 2}, tuner="genetic",
    tuner_args={"enet": {"param_info": pi, "control": gctrl},
                "lasso": {"param_info": {"penalty": pi["penalty"]}, "control": gctrl}},
    metrics=metric_set(rmse), seed=7)
print(isinstance(pg, WorkflowSetNestedTuneResults), list(pg.by_workflow),
      type(pg.by_workflow["enet"]).__name__)
print(pg.skipped.to_string(index=False))
print(pg.collect_metrics().round(4).to_string(index=False))
print(list(pg.collect_selections().columns), len(pg.collect_selections()))
print(pg.agreement().shape, pg.agreement(by_group=False).shape, list(pg.collect_notes().columns))
```

```text
True ['enet', 'lasso'] NestedTuneGroupResults
wflow_id group                      reason
    enet     c 20 rows < min_group_size=30
   lasso     c 20 rows < min_group_size=30
wflow_id group metric   mean  n  std_err    std
    enet     a   rmse 0.3167  3   0.0266 0.0460
    enet     b   rmse 1.4836  3   0.0931 0.1612
   lasso     a   rmse 0.3162  3   0.0262 0.0454
   lasso     b   rmse 1.4840  3   0.0930 0.1611
['wflow_id', 'group', 'outer_id', 'mixture', 'penalty', 'metric', 'mean'] 12
(12, 6) (12, 5) ['wflow_id', 'group', 'outer_id', 'stage', 'type', 'message']
```

`by_workflow` maps each `wflow_id` to the `NestedTuneGroupResults` of Chapter 25. Series `c` has 20 rows, under `min_group_size=30`, so it was skipped for both workflows and no pooled data were used for it. `skipped` is a DataFrame here (a dict on the per-group class) with one row per workflow and skipped group.

Every reader leads with `wflow_id` and `group`. Both workflows score about 0.32 on the clean series `a` and about 1.48 on the noisy series `b`, far closer to each other than their standard errors. `collect_selections()` has 12 rows (2 workflows, 2 tuned series, 3 outer folds), with `mixture` NaN for the lasso. `agreement(by_group=False)` pools the groups of a workflow and drops the `group` column.

## Common mistakes

Every row was run for this chapter.

| Mistake | What happens | Do this instead |
|---|---|---|
| `nested_tune(..., tuner="hyperband")` | `ValueError: tuner must be one of ['bayes', 'genetic', 'grid', 'race_anova', 'race_win_loss', 'random', 'sim_anneal'], got 'hyperband'` | Use a name from `sorted(TUNERS)` |
| `seed` (or `metrics`, `n_jobs`) inside `tuner_args` | `ValueError: tuner_args may not contain ['seed']: ...` | Pass `seed=`, `metrics=` and `inner_n_jobs=` to the nested call |
| `initial=3` for simulated annealing | No error. Every fold is recorded as failed and `collect_metrics()` raises `Cannot build this summary: no outer fold completed` | Pass a dict; check `.completed` and `collect_notes()`; use `on_fold_error="raise"` while developing |
| Omitting `seed=` with a genetic, annealing or random tuner | Fold seeds are `None` and the run cannot be reproduced | Always pass `seed=` |
| `tune_race_anova()` or `tune_race_win_loss()` with the default `control_race(randomize=True)` and no `seed=` | The fold order is drawn afresh each run, so the fits can change between runs | Pass `seed=` (a nested race takes it from the fold's tuning seed), or `control_race(randomize=False)` |
| `collect_metrics(weights=w)` with the list from `calculate_resample_weights()` | `TypeError: weights must be a mapping {outer_id: weight}` | `dict(zip(design.outer_ids, w))` |
| `calculate_resample_weights(design)` | `TypeError: rset must be an rset object.` | Pass `design.outer` |
| `fn="tune_grid"` in `nested_workflow_map()` | `ValueError: fn must be one of [...], got 'tune_grid'` | Use a `MAP_ORCHESTRATORS` name such as `"nested_tune_grid"` |
| Handing `nested_final_fit()` an edited workflow | `NestedWorkflowMismatchError` naming the difference | Pass the workflow the nested run was built around |
| Reporting `extract_tune_results()` metrics as the model's score | An optimistic number: those metrics chose the model | Report the nested `collect_metrics()` |

## Summary

- `sorted(py_tune.TUNERS)` lists the seven tuner names. `nested_tune(workflow, resamples, tuner=name, tuner_args={...})` dispatches on the name, and the `nested_tune_<name>` wrappers keep each tuner's own keywords.
- The genetic, win-loss race and annealing tuners ran on one 3 by 6 design. Outer RMSE was 0.5792, 0.5774 and 0.5905, against 0.5774 for the grid, for 324, 134, 162 and 144 inner fits.
- The win-loss race dropped candidates only before the sixth inner fold; the ANOVA race dropped them after the two burn-in folds (103 fits). A nested race repeats under the same `seed=`, with or without `randomize`.
- `agreement()` is uninformative for continuous searches; read `collect_selections()`.
- A `NestedFoldRecord` holds one fold's selection, outer metrics and predictions, inner `TuneResults`, notes and two seeds. The same master seed reproduces selections and metrics exactly, and fold seeds do not depend on the tuner.
- A wrong tuner argument is recorded as failed folds under the default `on_fold_error="record"`. Check `.completed`.
- `calculate_resample_weights(design.outer)` gives analysis-size weights, and `collect_metrics(weights={outer_id: w})` returns the weighted mean, standard deviation and effective-sample-size standard error.
- `NestedFinalFit` exposes `workflow_fit`, `selected`, `tuning`, `tuning_seed`, `fit_seed`, `predict()` and four `extract_*` readers. A changed workflow raises `NestedWorkflowMismatchError`.
- `MAP_ORCHESTRATORS` lists the `fn=` names for `nested_workflow_map()`. `WorkflowSet.nested_tune_per_group()` returns a `WorkflowSetNestedTuneResults` whose readers lead with `wflow_id` and `group`.

## Exercises

1. Raise the genetic budget to `population_size=10, n_generations=5` and rerun the comparison. How many inner fits is that, and does the outer RMSE move by more than its standard error?
2. Rerun the win-loss race with `control_race(burn_in=4, randomize=False)` and count the inner folds each candidate was scored on. Then try `burn_in=6` on the same design and read the error.
3. Run `nested_tune_sim_anneal()` with `initial=None` and with `initial={"penalty": 1.0, "mixture": 1.0}` under the same seed. What does a poor start cost with 8 iterations?
4. On `ts_design`, weight the folds by assessment-set size instead of analysis-set size (build the mapping by hand). Explain why the weighted and unweighted summaries now agree.
5. Call `nested_final_fit()` on `runs["race_win_loss"]` and compare `final.selected` with the folds' `agreement()` table. Is the full-data pick one of the candidates the folds chose?
