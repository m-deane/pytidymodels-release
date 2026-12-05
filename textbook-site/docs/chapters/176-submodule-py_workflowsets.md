# Chapter 164: py_workflowsets

## Learning Objectives

- Build a set of workflows from preprocessor and model lists with `WorkflowSet.from_cross`
- Enumerate the `py_workflowsets` public API with `inspect`
- Evaluate a set on resamples and read, rank and compare the results (`collect_metrics`, `rank_results`, `pareto`, `desirability`)
- Fit a set per group with `fit_nested`, deferring outputs until `evaluate`
- Know the multi-round and automatic entry points (`iterative_search`, `auto_ml`, templates)

`py_workflowsets` runs many workflows through the same evaluation and puts the results side by side. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_workflowsets` is **Layer 8**, the top of the core stack in the repository's numbering. It imports `py_workflows` and `py_tune` (per the repository's `CLAUDE.md`). A `WorkflowSet` holds a dict of workflows and an `info` table; `from_cross(preproc, models)` builds every combination. The dashboard's Model Comparison tab is, underneath, one of these.

## Public API tour

```python
import inspect, py_workflowsets as ws_pkg
from py_workflowsets import WorkflowSet, WorkflowSetResults

names = ws_pkg.__all__
classes = [n for n in names if inspect.isclass(getattr(ws_pkg, n))]
print("names in __all__:", len(names))
print("classes:", classes)
print("functions:", [n for n in names if n not in classes and callable(getattr(ws_pkg, n))])
print("data:", [n for n in names if not callable(getattr(ws_pkg, n))])

for cls in (WorkflowSet, WorkflowSetResults):
    ms = [n for n, o in inspect.getmembers(cls) if not n.startswith("_") and callable(o)]
    print(f"\n{cls.__name__}:\n  {ms}")

print("\nfrom_cross        ", inspect.signature(WorkflowSet.from_cross))
print("fit_resamples     ", inspect.signature(WorkflowSet.fit_resamples))
print("rank_results      ", inspect.signature(WorkflowSetResults.rank_results))
print("fit_nested        ", inspect.signature(WorkflowSet.fit_nested))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">names in __all__: 24
classes: ['WorkflowSet', 'WorkflowSetResults', 'WorkflowSetNestedResults', 'WorkflowSetNestedResamples', 'AutoMLResults', 'IterativeSearchResults', 'NestedTuneGroupResults', 'WorkflowSetNestedTuneResults', 'NestedResultsSet']
functions: ['generate_formula_combinations', 'leave_out_formula_vars', 'generate_recipe_combinations', 'generate_recipe_grid', 'count_recipe_combinations', 'all_combinations', 'auto_ml', 'core_tabular_workflowset', 'hybrid_ts_workflowset', 'list_templates', 'workflowset_from_template', 'iterative_search', 'nested_tune_per_group', 'nested_workflow_map']
data: ['MAP_ORCHESTRATORS']

WorkflowSet:
  ['compare_conformal', 'fit_backtests', 'fit_backtests_grouped', 'fit_global', 'fit_global_resamples', 'fit_nested', 'fit_nested_resamples', 'fit_resamples', 'from_cross', 'from_workflows', 'nested_tune_per_group', 'nested_workflow_map', 'sensitivity', 'tune_bayes', 'tune_genetic', 'tune_grid', 'tune_race_anova', 'tune_race_win_loss', 'tune_random', 'tune_sim_anneal', 'workflow_map']

WorkflowSetResults:
  ['autoplot', 'collect_metrics', 'collect_predictions', 'desirability', 'get_fit', 'pareto', 'pct_improvement_over_baseline', 'promote', 'rank_results']

from_cross         (preproc: Union[List[Union[str, Any]], Dict[str, Union[str, Any]], List[Tuple[str, Union[str, Any]]], NoneType] = None, models: Union[List[Any], Dict[str, Any], List[Tuple[str, Any]], NoneType] = None, ids: Optional[List[str]] = None, formulas: Optional[List[str]] = None, recipes: Union[List[Any], Dict[str, Any], NoneType] = None)
fit_resamples      (self, resamples: Any, metrics: Any = None, control: Optional[Dict[str, Any]] = None, n_jobs: Optional[int] = None, verbose: bool = False, show_progress: bool = False, suppress_warnings: bool = False) -&gt; 'WorkflowSetResults'
rank_results       (self, rank_metric: Optional[str] = None, metric: Optional[str] = None, metrics: Union[Dict[str, float], ForwardRef('MetricSet'), NoneType] = None, select_best: bool = False, n: int = 10) -&gt; pandas.core.frame.DataFrame
fit_nested         (self, data: pandas.core.frame.DataFrame, group_col: str, per_group_prep: bool = True, min_group_size: int = 30, n_jobs: Optional[int] = None, verbose: bool = False, show_progress: bool = False, suppress_warnings: bool = False, allow_pooled_fallback: bool = False, defer_outputs: bool = False) -&gt; 'WorkflowSetNestedResults'</div>

Seven tuning methods hang off `WorkflowSet` (`tune_grid`, `tune_random`, `tune_bayes`, `tune_race_anova`, `tune_race_win_loss`, `tune_sim_anneal`, `tune_genetic`) and `workflow_map` dispatches them by name; they are covered with `py_tune` and not run here.


```mermaid
flowchart LR
    P["preproc dict or list"] --> X["WorkflowSet.from_cross()"]
    MD["models dict or list"] --> X
    X --> RUN["fit_resamples / tune_* / fit_nested"]
    RUN --> RS["results object"]
    RS --> CM["collect_metrics()"]
    RS --> RK["rank_results()"]
    RS --> PA["pareto(), desirability()"]
```

## Example 1: build a set and evaluate it on time-ordered folds

Two preprocessors (a small and a larger formula) crossed with two models give four workflows. Passing dicts gives readable ids; passing lists gives `prep_1_...` ids. The resamples are four expanding-window slices of one country's monthly series.

```python
import pandas as pd
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest
from py_rsample import time_series_cv

df = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
ger = df[df["country"] == "Germany"].reset_index(drop=True)
y = "brent_cracking_nw_europe"
pre = {"core": f"{y} ~ brent + dubai + wti",
       "plus": f"{y} ~ brent + dubai + wti + urals_cracking_nw_europe + es_sider_cracking_med"}
mods = {"lm": linear_reg().set_engine("sklearn"),
        "rf": rand_forest(trees=50, min_n=5).set_engine("sklearn").set_mode("regression")}

wset = WorkflowSet.from_cross(preproc=pre, models=mods)
print("workflow ids:", list(wset.workflows))
print(wset.info[["wflow_id", "info", "model"]].to_string(index=False))

resamples = time_series_cv(ger, date_column="date", initial="8 years", assess="12 months", skip="12 months")
results = wset.fit_resamples(resamples)
print("\n", type(results).__name__, "| failures:", results.errors)
print(results.collect_metrics().query("metric == 'rmse'")[["wflow_id", "mean", "std", "n"]].round(3).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">workflow ids: ['core_lm', 'core_rf', 'plus_lm', 'plus_rf']
wflow_id                info       model
 core_lm  formula_linear_reg  linear_reg
 core_rf formula_rand_forest rand_forest
 plus_lm  formula_linear_reg  linear_reg
 plus_rf formula_rand_forest rand_forest

 WorkflowSetResults | failures: {}
wflow_id  mean   std  n
 core_lm 2.554 1.225  4
 core_rf 2.673 1.297  4
 plus_lm 0.752 0.157  4
 plus_rf 1.182 0.625  4</div>

## Ranking and comparing

`rank_results(rank_metric=...)` orders workflows on a metric. `pct_improvement_over_baseline(metric, baseline_wflow_id)` expresses the gap to a baseline workflow, and `promote(metric, threshold)` keeps workflows beating a threshold.

```python
ranked = results.rank_results(rank_metric="rmse")
print(ranked[["rank", "wflow_id", "rmse_mean", "rmse_std", "r_squared_mean"]].round(3).to_string(index=False))

print("\npercent RMSE improvement over core_lm:")
print(results.pct_improvement_over_baseline("rmse", "core_lm")[["wflow_id", "rmse_mean", "rmse_pct_improvement"]].round(2).to_string(index=False))

print("\npromote (rmse below 1.0):", results.promote("rmse", 1.0)["wflow_id"].tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;"> rank wflow_id  rmse_mean  rmse_std  r_squared_mean
    1  plus_lm      0.752     0.157           0.671
    2  plus_rf      1.182     0.625           0.295
    3  core_lm      2.554     1.225          -2.198
    4  core_rf      2.673     1.297          -2.850

percent RMSE improvement over core_lm:
wflow_id  rmse_mean  rmse_pct_improvement
 plus_lm       0.75                 70.57
 plus_rf       1.18                 53.72
 core_lm       2.55                  0.00
 core_rf       2.67                 -4.65

promote (rmse below 1.0): ['plus_lm']</div>

With four folds the standard deviations are large (the `core` formulas have fold-to-fold RMSE standard deviations above 1), so a gap between two workflows that is smaller than the fold spread should not be read as a decision. The repository's `CLAUDE.md` notes that `iterative_search` reports standard errors but selects on the mean.

## Multi-objective views: Pareto and desirability

`pareto(metrics)` returns the non-dominated ordering over several metrics; `desirability(targets)` is a Derringer-Suich weighted geometric mean, where any metric outside its acceptable bound scores zero and zeroes the composite.

```python
print(results.pareto({"rmse": "minimize", "r_squared": "maximize"}).round(3).to_string(index=False))

targets = {"rmse": {"goal": "minimize", "low": 0.5, "high": 2.0}}
print("\n", results.desirability(targets).round(3).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">wflow_id preprocessor       model  pareto_rank  rmse  r_squared
 plus_lm      formula  linear_reg            0 0.752      0.671
 plus_rf      formula rand_forest            1 1.182      0.295
 core_lm      formula  linear_reg            2 2.554     -2.198
 core_rf      formula rand_forest            3 2.673     -2.850

  rank wflow_id preprocessor       model  desirability  d_rmse
    1  plus_lm      formula  linear_reg         0.832   0.832
    2  plus_rf      formula rand_forest         0.545   0.545
    3  core_rf      formula rand_forest         0.000   0.000
    4  core_lm      formula  linear_reg         0.000   0.000</div>

![Left, RMSE with standard deviation for four workflows; right, RMSE against R squared coloured by Pareto rank](../images/ch176_workflow_ranking.png)

*Germany brent_cracking_nw_europe from refinery_margins.csv, four expanding-window slices (8 years initial, 12 months assessed). Left: mean RMSE with the standard deviation over the slices. Right: the pareto() ranks on RMSE and R squared.*

`get_fit(wflow_id)` returns the stored result object for one workflow, and `autoplot()` returns a Matplotlib figure:

```python
print("get_fit ->", type(results.get_fit("plus_lm")).__name__)
fig = results.autoplot()
print("autoplot ->", type(fig).__module__ + "." + type(fig).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">get_fit -&gt; TuneResults
autoplot -&gt; matplotlib.figure.Figure</div>

## Example 2: fitting a set per group

`WorkflowSet.fit_nested(data, group_col, per_group_prep=True, min_group_size=30, defer_outputs=False, ...)` fits every workflow once per group. `defer_outputs=True` skips the train-only `extract_outputs()` at fit time for callers that go straight to `evaluate(test)`, which fills them in.

```python
panel = df[["date", "country", "refinery_kbd", "brent", "dubai", "wti", "urals_cracking_nw_europe"]]
train, test = panel[panel["date"] < "2018-01-01"], panel[panel["date"] >= "2018-01-01"]

pset = WorkflowSet.from_cross(
    preproc={"small": "refinery_kbd ~ brent + wti",
             "big": "refinery_kbd ~ brent + wti + urals_cracking_nw_europe"},
    models={"lm": linear_reg().set_engine("sklearn")})
nested = pset.fit_nested(train, group_col="country", defer_outputs=True).evaluate(test)
print(type(nested).__name__)
print("ranked on the mean across the 10 groups:")
print(nested.rank_results("rmse")[["rank", "wflow_id", "mean", "std", "n"]].round(1).to_string(index=False))
m = nested.collect_metrics()
print("\nper-group test RMSE, workflow 'big':")
print(m[(m["wflow_id"] == "big_lm") & (m["metric"] == "rmse") & (m["split"] == "test")][["group", "value"]].round(1).head(5).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">WorkflowSetNestedResults
ranked on the mean across the 10 groups:
 rank wflow_id        mean   std  n
    1   big_lm  172.136384 134.2 10
    2 small_lm  187.385439 149.1 10

per-group test RMSE, workflow 'big':
      group       value
    Algeria  147.191634
    Denmark   14.434896
    Germany  221.017087
      Italy  211.438743
Netherlands  104.957639</div>

The mean across groups is dominated by the groups with the largest scale; read the per-group table before declaring a winner.

## Templates, `auto_ml` and `iterative_search`

Ready-made sets exist for common cases, and `auto_ml` builds, evaluates and ranks a set from a frame and an outcome. They are listed here and left unexecuted because they fit many gradient-boosted and rule models and need optional packages (xgboost, lightgbm, catboost) that I did not exercise in this build.

```python
from py_workflowsets import list_templates
for t in list_templates():
    print(t["id"], "-", t["description"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">core_tabular - Linear regression, XGBoost, LightGBM, CatBoost, and RuleFit on a leak-safe normalised recipe.
hybrid_ts - lm_boost, arima_boost, lm_gam, and gam_boost with target lags and leak-safe normalisation.</div>

```python
from py_workflowsets import auto_ml, iterative_search
# auto_ml(data, outcome, *, preset="quick", date_column=None, group_column=None, cv=None, ..., seed=42)
# iterative_search(data, formulas, models, resamples, *, metrics=..., state_path=...)
```

*Not executed in this chapter's build (see the note above); no output is shown.*

`auto_ml(..., seed=42)` seeds the automatic `vfold_cv` used when `cv=None`. `iterative_search` runs multi-round formula-by-model searches, stops on convergence or after `patience` rounds without improvement, and can resume from `state_path=`; it is library-only (the dashboard panel for it was removed).

## Gotchas (verified here)

| Wrong | Right |
|---|---|
| `from_cross(preproc=[...])` and then guessing ids | Pass dicts to name the ids (`core_lm`), otherwise ids are `prep_1_linear_reg` and so on |
| Reading `rank_results` columns as `mean`/`std` | The wide table has `<metric>_mean`, `<metric>_std`, `<metric>_n`; use `collect_metrics()` for the long form |
| `pct_improvement_over_baseline(baseline_id=...)` | The arguments are `(metric, baseline_wflow_id)`; the first keyword guess raised `TypeError` |
| Picking the top-ranked workflow from a few noisy folds | Look at `std` and `n`; consider `pareto` or `desirability` |
| Ranking per-group results by the raw mean across groups | Groups differ in scale; inspect `collect_metrics()` per group |

## Dashboard

Model Comparison is built on a `WorkflowSet`: `services/workflow_executor.py` creates one with `WorkflowSet.from_cross(...)` or `WorkflowSet.from_workflows(...)` from the Build page's recipes and models, then evaluates it with `fit_nested`, `fit_global` or the resample methods according to the fit mode. Tuning runs call the matching `WorkflowSet.tune_*` method, with the run's seed passed to every randomised tuner. The leaderboard ranks on the run's primary metric on test rows; a custom ranking and the desirability editor (`frontend/src/features/leaderboard/DesirabilityEditor.tsx`) build on the same ideas as `desirability()` above.

Model Comparison, metric selection and summary statistics:

![Model Comparison: Metrics and Ranking, with metric selection chips and the summary statistics ranking table.](../images/dash/dash_comparison_leaderboard.png)

The Model Leaderboard ranked on Test RMSE for linear_reg, boost_tree and rand_forest, per group and overall:

![Model Leaderboard ranked on Test RMSE per group and overall for three models.](../images/dash/dash_comparison_model_leaderboard.png)

A tuned run, with the "Selected configuration" table and the Best and 1-SE cards:

![Tuning tab: hyperparameter results, selected configuration (trees 200, min_n 2) and the Best and 1-SE configuration cards.](../images/dash/dash_tuning_overview.png)

## When to use it, pros and cons

Use a `WorkflowSet` when you are comparing more than a couple of workflows and want one resampling design applied to all of them. For a single model, a `Workflow` and `fit_resamples` from `py_tune` are enough.

| Pros | Cons |
|---|---|
| Same resamples, metrics and seeds for every workflow: a fair comparison | Cost is workflows x folds (x groups); a full cross grows quickly |
| Readers for ranking, Pareto and desirability built in | The winner of a noisy comparison is optimistic; picking it is an un-nested selection |
| Per-group (`fit_nested`) and pooled (`fit_global`) modes | Per-group mean rankings are scale-dominated |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 162: py_rsample](174-submodule-py_rsample.md), the resamples used above
- [Chapter 163: py_workflows](175-submodule-py_workflows.md), the unit a set is made of
- [Chapter 25: Nested cross-validation](82-nested-cross-validation.md), for an unbiased score of the selection
