# Chapter 166: py_tune

## Learning Objectives

- Say where `py_tune` sits in the layer stack and what it adds over `py_workflows` and `py_rsample`
- Enumerate the public surface of `py_tune` with `inspect`, grouped by role
- Mark arguments with `tune()`, list them with `tunable()`, and run `tune_grid`
- Read a `TuneResults` and pick a candidate with `select_best`, `select_by_one_std_err` and `select_by_pct_loss`
- Compare the seven tuners on one problem, and finish with `finalize_workflow`, `fit_best` and `last_fit`
- Run nested tuning (`nested_tune_grid`, `nested_final_fit`) to score the tune-then-select procedure itself

`py_tune` searches hyperparameters. You mark arguments of a model or recipe step with `tune()`, hand `py_tune` a workflow and a set of resamples, and it fits and scores every candidate on every fold. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_tune` is **Layer 7**. It imports `py_workflows` (to build and fit candidates), `py_rsample` (the resamples), `py_yardstick` (scoring) and `py_recipes` (so steps can carry `tune()` too). Nothing below it imports it back. `py_workflowsets` sits above it and runs the same tuners across many workflows.

The package's one data structure is `TuneResults`: a long metrics frame with one row per metric, fold and candidate (`.config` names the candidate), plus the workflow that was tuned.

## Public API tour

The list below is built from the package, not from memory. `TUNERS` is the registry the nested driver reads.

```python
import inspect, py_tune as t

names = t.__all__
classes = [n for n in names if inspect.isclass(getattr(t, n))]
tuners = sorted(n for n in names if n.startswith("tune_"))
controls = sorted(n for n in names if n.startswith("control_"))
nested = sorted(n for n in names if "nested" in n.lower() or n == "extract_procedure")
print("names in __all__:", len(names))
print("tuners:", tuners)
print("controls:", controls)
print("nested:", nested)
print("TUNERS registry:", sorted(t.TUNERS))
print("classes:", classes)
rest = sorted(set(names) - set(classes) - set(tuners) - set(controls) - set(nested) - {"TUNERS"})
print("other functions:", rest)
```

```text
names in __all__: 54
tuners: ['tune_bayes', 'tune_genetic', 'tune_grid', 'tune_race_anova', 'tune_race_win_loss', 'tune_random', 'tune_sim_anneal']
controls: ['control_bayes', 'control_genetic', 'control_last_fit', 'control_race', 'control_sim_anneal']
nested: ['NestedFinalFit', 'NestedFoldRecord', 'NestedTuneResults', 'NestedWorkflowMismatchError', 'extract_procedure', 'nested_final_fit', 'nested_fit_resamples', 'nested_tune', 'nested_tune_bayes', 'nested_tune_genetic', 'nested_tune_grid', 'nested_tune_race_anova', 'nested_tune_race_win_loss', 'nested_tune_random', 'nested_tune_sim_anneal']
TUNERS registry: ['bayes', 'genetic', 'grid', 'race_anova', 'race_win_loss', 'random', 'sim_anneal']
classes: ['TuneParameter', 'TuneResults', 'RaceControl', 'SimAnnealControl', 'BayesControl', 'GeneticControl', 'LastFitControl', 'LastFitResults', 'SelectionRule', 'DesirabilityGoal', 'NestedFoldRecord', 'NestedTuneResults', 'NestedFinalFit', 'NestedWorkflowMismatchError']
other functions: ['add_resample_weights', 'calculate_resample_weights', 'extract_resample_weights', 'filter_parameters_anova', 'filter_parameters_bt', 'finalize_model', 'finalize_recipe', 'finalize_workflow', 'fit_best', 'fit_resamples', 'grid_random', 'grid_regular', 'last_fit', 'select_by_desirability', 'tunable', 'tune']
```

Role by role:

| Role | Names |
|---|---|
| Mark and list | `tune`, `TuneParameter`, `tunable` |
| Candidate grids | `grid_regular`, `grid_random` |
| Search | `tune_grid`, `tune_random`, `tune_race_anova`, `tune_race_win_loss`, `tune_bayes`, `tune_sim_anneal`, `tune_genetic`, `fit_resamples` (no search, one configuration) |
| Search settings | `control_race`, `control_bayes`, `control_sim_anneal`, `control_genetic`, `control_last_fit` and their `*Control` classes; `filter_parameters_anova` and `filter_parameters_bt` (the racing filters) |
| Pick | `TuneResults.select_best`, `select_by_one_std_err`, `select_by_pct_loss`, `SelectionRule`, `DesirabilityGoal`, `select_by_desirability` |
| Finish | `finalize_workflow`, `finalize_model`, `finalize_recipe`, `fit_best`, `last_fit` |
| Resample weights | `add_resample_weights`, `calculate_resample_weights`, `extract_resample_weights` |
| Nested CV | `nested_tune` and its seven `nested_tune_*` wrappers, `nested_fit_resamples`, `nested_final_fit`, `NestedTuneResults`, `NestedFinalFit`, `extract_procedure` |


```mermaid
flowchart TD
    A["workflow with tune() slots + resamples"] --> B{"how to choose candidates"}
    B --> G["tune_grid: every grid row on every fold"]
    B --> RD["tune_random: random draws"]
    B --> RC["tune_race_anova / tune_race_win_loss: drop candidates that fall behind"]
    B --> AD["tune_bayes / tune_sim_anneal / tune_genetic: propose new points from results"]
    G --> S["select_best, one_std_err, pct_loss"]
    RD --> S
    RC --> S
    AD --> S
    S --> F["finalize_workflow, fit_best, last_fit"]
```

## Example 1: mark, list, search, pick

The data are **synthetic**, from a seeded generator: six standardised drivers, three of which carry signal. `linear_reg(penalty=tune(), mixture=tune())` is an elastic net with both knobs open. `tunable()` lists the open arguments; `param_info` gives each one a range (and `trans="log"` for the penalty).

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_rsample import vfold_cv
from py_tune import tune, tunable, grid_regular, tune_grid
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(178)
n = 240
x = pd.DataFrame(rng.normal(size=(n, 6)), columns=["demand", "temp", "freight", "n1", "n2", "n3"])
df = x.assign(spread=2 + 1.5 * x["demand"] - x["temp"] + 0.5 * x["freight"] + rng.normal(0, 1, n))

wf = workflow().add_formula("spread ~ .").add_model(
    linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
print(tunable(wf)[["name", "component_id"]].to_string(index=False))

pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
folds = vfold_cv(df, v=5, seed=1)
grid = grid_regular(pi, levels=3)
res = tune_grid(wf, folds, grid=grid, metrics=metric_set(rmse), param_info=pi)

print(type(res).__name__, "| method:", res.method)
print("metrics rows:", len(res.collect_metrics()), "= 9 candidates x 5 folds x 1 metric")
print(res.show_best("rmse", n=3).round(4).to_string(index=False))
print("select_best        :", res.select_best("rmse"))
print("one_std_err (no order_by):", res.select_by_one_std_err("rmse"))
print("one_std_err (penalty, simplest = largest):",
      res.select_by_one_std_err("rmse", order_by="penalty", desc=True))
print("pct_loss   (penalty, limit 2):",
      res.select_by_pct_loss("rmse", order_by="penalty", desc=True, limit=2))
```

```text
   name component_id
penalty         main
mixture         main
TuneResults | method: grid
metrics rows: 45 = 9 candidates x 5 folds x 1 metric
   .config   mean  penalty  mixture
config_006 1.0631   0.0316      1.0
config_005 1.0646   0.0316      0.5
config_003 1.0661   0.0010      1.0
select_best        : {'penalty': 0.03162277660168379, 'mixture': 1.0}
one_std_err (no order_by): {'penalty': 0.001, 'mixture': 0.0}
one_std_err (penalty, simplest = largest): {'penalty': 1.0, 'mixture': 0.0}
pct_loss   (penalty, limit 2): {'penalty': 1.0, 'mixture': 0.0}
```

`select_best` is the lowest mean RMSE. The one-standard-error and percent-loss rules need to know which parameter measures complexity: pass `order_by=` (and `desc=True` when a larger value means a simpler model, as it does for `penalty`). Without `order_by` the rule has no complexity ordering to work with, and the first call above shows the effect: it returns the least-regularised corner of the grid, the opposite of what the rule is for.

## Example 2: the seven tuners on one problem

All seven take a workflow and resamples; they differ in how they choose candidates. The racing tuners drop candidates that are statistically behind; `tune_bayes`, `tune_sim_anneal` and `tune_genetic` propose new points from the results so far and need `param_info`. Seeds make the random ones repeatable.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_rsample import vfold_cv
from py_tune import (tune, tune_grid, tune_random, tune_race_anova, tune_race_win_loss,
                     tune_bayes, tune_sim_anneal, tune_genetic, control_bayes,
                     control_sim_anneal, control_genetic, grid_regular)
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(178)
n = 240
x = pd.DataFrame(rng.normal(size=(n, 6)), columns=["demand", "temp", "freight", "n1", "n2", "n3"])
df = x.assign(spread=2 + 1.5 * x["demand"] - x["temp"] + 0.5 * x["freight"] + rng.normal(0, 1, n))
wf = workflow().add_formula("spread ~ .").add_model(
    linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
folds = vfold_cv(df, v=5, seed=1)
ms = metric_set(rmse)
grid = grid_regular(pi, levels=4)

runs = {
    "grid":          lambda: tune_grid(wf, folds, grid=grid, metrics=ms, param_info=pi),
    "random":        lambda: tune_random(wf, folds, param_info=pi, size=10, metrics=ms, seed=1),
    "race_anova":    lambda: tune_race_anova(wf, folds, grid=grid, metrics=ms, param_info=pi, seed=1),
    "race_win_loss": lambda: tune_race_win_loss(wf, folds, grid=grid, metrics=ms, param_info=pi, seed=1),
    "bayes":         lambda: tune_bayes(wf, folds, param_info=pi, metrics=ms, seed=1,
                                        control=control_bayes(n_initial=5, n_iter=5)),
    "sim_anneal":    lambda: tune_sim_anneal(wf, folds, param_info=pi, metrics=ms, seed=1,
                                             control=control_sim_anneal(max_iter=6)),
    "genetic":       lambda: tune_genetic(wf, folds, param_info=pi, metrics=ms, seed=1,
                                          control=control_genetic(population_size=6, n_generations=3)),
}
rows = []
for name, go in runs.items():
    r = go()
    m = r.collect_metrics()
    best = r.select_best("rmse")
    cand = m[m["metric"] == "rmse"].groupby(".config")["value"].mean()
    rows.append({"tuner": name, "candidates scored": len(cand), "fold fits": len(m),
                 "best mean rmse": round(cand.min(), 4),
                 "penalty": round(best["penalty"], 4), "mixture": round(best["mixture"], 3)})
print(pd.DataFrame(rows).to_string(index=False))
```

```text
        tuner  candidates scored  fold fits  best mean rmse  penalty  mixture
         grid                 16         80          1.0646   0.0100    1.000
       random                 10         50          1.0637   0.0343    0.754
   race_anova                 16         74          1.0646   0.0100    1.000
race_win_loss                 16         80          1.0646   0.0100    1.000
        bayes                 10         50          1.0642   0.0169    0.828
   sim_anneal                  7         35          1.0632   0.0343    0.950
      genetic                 18         90          1.0635   0.0412    0.828
```

The grid scores all 16 candidates on all 5 folds (80 fold fits). `tune_race_anova` starts from the same 16 and stopped early: 74 fold fits, same winner. `tune_race_win_loss` eliminated nothing on this problem and used all 80. `tune_random`, `tune_bayes` and `tune_sim_anneal` scored 10, 10 and 7 points, and `tune_genetic` scored 18. The best mean RMSE differs by under 0.002 across all seven (1.0632 to 1.0646), well inside fold-to-fold noise, so on this smooth two-parameter problem the tuners are interchangeable and the cheapest is the sensible pick. The gap opens when a fit is expensive or the space is large.

![Heatmap of mean cross-validated RMSE over a four by four penalty and mixture grid with the best cell outlined](../images/ch178_tune_grid_surface.png)

*Synthetic data, seed 178: 240 rows, 6 predictors, 5-fold vfold_cv, tune_grid over penalty (0.001 to 1, log scale) and mixture (0 to 1). Penalty 1 hurts every mixture above 0; at or below 0.1 the surface is nearly flat (within 0.007).*

## Example 3: finish the job

A tuned workflow still has `tune()` placeholders. `finalize_workflow` fills them from a parameter dict. `fit_best` is the shortcut for select, finalize and fit on the training data. `last_fit` fits on the analysis rows of one split and scores the assessment rows, which is the held-out number to report.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_rsample import vfold_cv, initial_split, training
from py_tune import tune, tune_grid, grid_regular, finalize_workflow, fit_best, last_fit
from py_yardstick import metric_set, rmse, r_squared

rng = np.random.default_rng(178)
n = 240
x = pd.DataFrame(rng.normal(size=(n, 6)), columns=["demand", "temp", "freight", "n1", "n2", "n3"])
df = x.assign(spread=2 + 1.5 * x["demand"] - x["temp"] + 0.5 * x["freight"] + rng.normal(0, 1, n))

split = initial_split(df, prop=0.75, seed=3)
train = training(split)
wf = workflow().add_formula("spread ~ .").add_model(
    linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
ms = metric_set(rmse, r_squared)
res = tune_grid(wf, vfold_cv(train, v=5, seed=1), grid=grid_regular(pi, levels=3), metrics=ms, param_info=pi)

best = res.select_best("rmse")
final_wf = finalize_workflow(wf, best)
print("chosen:", {k: round(v, 4) for k, v in best.items()})
fit = fit_best(res, metric="rmse")
print("fit_best type:", type(fit).__name__)

lf = last_fit(final_wf, split, metrics=ms)
print(type(lf).__name__, "| analysis rows:", lf.analysis_n, "| assessment rows:", lf.assessment_n)
print(lf.collect_metrics().round(4).to_string(index=False))
print("predictions columns:", list(lf.collect_predictions().columns))
```

```text
chosen: {'penalty': 0.0316, 'mixture': 1.0}
fit_best type: WorkflowFit
LastFitResults | analysis rows: 180 | assessment rows: 60
   metric  value        .resample         .config
     rmse 1.1727 train/test split pre0_mod0_post0
r_squared 0.7370 train/test split pre0_mod0_post0
predictions columns: ['.pred', 'spread', 'id', '.row', '.resample', '.config']
```

`last_fit` is not the same as the best CV score: the CV mean was used to choose, so it is slightly optimistic. The `last_fit` rows were never seen by the search.

## Example 4: nested tuning scores the procedure

Picking the best of many candidates and then reporting that same score is optimistic. Nested CV tunes inside each outer analysis set and scores the chosen candidate on the outer assessment rows. `py_rsample.nested_resamples` builds the design (pass the constructors, here `vfold_cv`, with `outside_args` and `inside_args`; a lambda cannot be rebuilt by name, and `nested_final_fit` then refuses without `inside=`); `nested_tune_grid` runs it; `nested_final_fit` replays the procedure on all rows to give the model you would deploy.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_rsample import nested_resamples, vfold_cv
from py_tune import tune, grid_regular, nested_tune_grid, nested_final_fit, SelectionRule
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(178)
n = 240
x = pd.DataFrame(rng.normal(size=(n, 6)), columns=["demand", "temp", "freight", "n1", "n2", "n3"])
df = x.assign(spread=2 + 1.5 * x["demand"] - x["temp"] + 0.5 * x["freight"] + rng.normal(0, 1, n))
wf = workflow().add_formula("spread ~ .").add_model(
    linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}

design = nested_resamples(df, outside=vfold_cv, inside=vfold_cv,
                          outside_args={"v": 4, "seed": 1}, inside_args={"v": 3, "seed": 2})
res = nested_tune_grid(wf, design, grid=grid_regular(pi, levels=3), param_info=pi,
                       metrics=metric_set(rmse), seed=7,
                       select=SelectionRule("best", metric="rmse"))
print(type(res).__name__, "| outer folds:", len(res.outer_ids))
print(res.collect_selections().round(4).to_string(index=False))
print(res.collect_metrics().round(4).to_string(index=False))

final = nested_final_fit(res, wf, df)
print(type(final).__name__, "| selected on all rows:", {k: round(v, 4) for k, v in final.selected.items()})
```

```text
NestedTuneResults | outer folds: 4
outer_id  penalty  mixture metric   mean
  Fold01   0.0316      1.0   rmse 1.1126
  Fold02   0.0010      1.0   rmse 1.0651
  Fold03   0.0316      1.0   rmse 1.1163
  Fold04   0.0316      1.0   rmse 1.0851
metric   mean  n  std_err  std
  rmse 1.0663  4     0.02 0.04
NestedFinalFit | selected on all rows: {'penalty': 0.0316, 'mixture': 1.0}
```

`collect_metrics()` is the number to report: the mean and standard error of the outer-fold scores of the whole tune-then-select procedure. `collect_selections()` shows how stable the chosen configuration was from fold to fold. `nested_final_fit` is for deployment only; the outer folds play no part in it. Chapter 26 runs every nested tuner.

## Gotchas (verified here)

- **`select_by_one_std_err` and `select_by_pct_loss` need `order_by=`.** Without it they have no complexity ordering (Example 1 shows the result). For a penalty, pass `order_by="penalty", desc=True`.
- **A tuner needs `param_info` for `tune()` arguments it cannot range itself.** `tune_bayes`, `tune_sim_anneal` and `tune_genetic` take `param_info` as a required-in-practice argument; `tune_grid` can take a grid you built with `grid_regular(param_info, levels=...)`.
- **Seeds.** `tune_random`, `tune_race_anova`, `tune_race_win_loss`, `tune_bayes`, `tune_sim_anneal` and `tune_genetic` take `seed=`; `tune_grid` is deterministic given the grid and folds.
- **`TuneResults.select_best(metric)` returns a plain dict**, which `finalize_workflow` takes directly.
- **The CV score is not the test score.** Use `last_fit` for a held-out number and `nested_tune` for an unbiased estimate of the procedure.
- **`tune_grid` can log to MLflow** (`mlflow_tracking=True`, `mlflow_experiment_name=`). See [Chapter 170](182-submodule-py_mlflow.md).

## Dashboard

The tuning results page is the **Tuning** tab (`/dashboard/tuning`). It is filled by the same tuners: the Build page's tuning switch sends `tune_grid`, `tune_random`, `tune_bayes`, the racing methods, `tune_sim_anneal` or `tune_genetic` through the workflow executor, which tunes on folds built from the training rows only and passes the run's `random_seed` to the randomised tuners. The tab shows hyperparameter results, a "Selected configuration" table (one row per tuned workflow) and the Best and 1-SE configuration cards.

![Tuning tab for a tuned rand_forest run: selected configuration (trees 200, min_n 2) and the best and one-standard-error cards](../images/dash/dash_tuning_overview.png)

The capture is from the bundled `refinery_margins` data with `rand_forest` tuning `trees` and `min_n` by `tune_grid` over 3-fold CV. No capture of the nested-tuning panel is available: the dashboard has no nested-tuning page; the MCP tool `run_nested_tuning` and the library are the routes for it.

## When to use it, pros and cons

Use `py_tune` when a model has settings you cannot derive from the data and you have enough rows to resample. Start with `tune_grid` on two or three parameters; move to racing when a grid is large and fits are costly, and to `tune_bayes` or `tune_sim_anneal` when the space is continuous. Report `last_fit` or nested numbers, not the tuning mean.

| Pros | Cons |
|---|---|
| One interface for seven search strategies | Selection rules need `order_by=` to mean anything |
| Recipe steps can be tuned too (`step_pca(num_comp=tune())`) | A tuned run costs candidates x folds fits |
| Nested tuning gives an unbiased estimate of the procedure | Nested designs multiply cost again (outer x inner) |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 20: Model tuning and overfitting](12-model-tuning-and-overfitting.md)
- [Chapter 23: Tuning controls and selection steps](94-tuning-controls-and-selection-steps.md)
- [Chapter 26: Nested tuning with every tuner](102-nested-tuning-with-every-tuner.md)
- [Chapter 162: py_rsample](174-submodule-py_rsample.md), the resamples
- [Chapter 163: py_workflows](175-submodule-py_workflows.md), what is tuned
- [Chapter 164: py_workflowsets](176-submodule-py_workflowsets.md), tuning many workflows
