# Chapter 163: py_workflows

## Learning Objectives

- Compose a preprocessor (formula or recipe) and a model spec into a `Workflow` and fit it
- Enumerate the public API of `py_workflows` and the methods of `Workflow`, `WorkflowFit` and `NestedWorkflowFit`
- Explain why a workflow with a recipe is leak-safe by construction
- Fit per-group (`fit_nested`) and pooled (`fit_global`) models and read the group-size rules
- Use a postprocessor, `forecast`, `conformal_predict`, `to_sql` and `workflow_to_script`

`py_workflows` bundles preprocessing and a model into one object whose `fit()` does the right thing in the right order. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_workflows` is **Layer 4** in the repository's numbering. A `Workflow` is an immutable composition: `add_formula()` or `add_recipe()` for preprocessing, `add_model()` for a `ModelSpec`, optionally `add_postprocessor()`. Each `add_*` returns a **new** workflow. `fit(data)` prepares the recipe on the supplied data, bakes it, fits the model on the baked frame and returns a `WorkflowFit` that remembers the prepared recipe, so `predict(new_data)` bakes new rows with the training-time state.

Because `fit()` is the only place the recipe is prepared, handing it only the training rows keeps every learned quantity (means, levels, selected features) off the test set.

## Public API tour

```python
import inspect, py_workflows as w
from py_workflows import Workflow, WorkflowFit, NestedWorkflowFit

names = w.__all__
classes = [n for n in names if inspect.isclass(getattr(w, n))]
print("names in __all__:", len(names))
print("classes:", classes)
print("functions:", [n for n in names if n not in classes])

for cls in (Workflow, WorkflowFit, NestedWorkflowFit):
    ms = [n for n, o in inspect.getmembers(cls) if not n.startswith("_") and callable(o)]
    print(f"\n{cls.__name__} ({len(ms)} public methods):\n  {ms}")

print("\nWorkflow.fit        ", inspect.signature(Workflow.fit))
print("Workflow.fit_nested ", inspect.signature(Workflow.fit_nested))
print("Workflow.fit_global ", inspect.signature(Workflow.fit_global))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">names in __all__: 17
classes: ['Workflow', 'WorkflowFit', 'NestedWorkflowFit', 'Postprocessor', 'Calibrator', 'IterationState', 'MissingOutcomeError', 'ForecastTable']
functions: ['workflow', 'bound_prediction', 'cal_apply', 'recipe_needs_history', 'bake_with_history', 'fit_direct_multi_horizon', 'forecast_table', 'to_sql', 'workflow_to_script']

Workflow (14 public methods):
  ['add_expected_signs', 'add_formula', 'add_model', 'add_model_group_name', 'add_model_name', 'add_postprocessor', 'add_recipe', 'fit', 'fit_global', 'fit_nested', 'remove_formula', 'remove_model', 'update_formula', 'update_model']

WorkflowFit (21 public methods):
  ['augment', 'conformal_predict', 'evaluate', 'explain', 'explain_interactions', 'explain_plot', 'extract_fit_parsnip', 'extract_formula', 'extract_outputs', 'extract_postprocessor', 'extract_preprocessed_data', 'extract_preprocessor', 'extract_spec_parsnip', 'forecast', 'glance', 'multi_predict', 'predict', 'save_mlflow', 'selected_features', 'sensitivity', 'update']

NestedWorkflowFit (21 public methods):
  ['conformal_predict', 'evaluate', 'explain', 'explain_interactions', 'explain_plot', 'extract_fit_parsnip', 'extract_formula', 'extract_outputs', 'extract_preprocessed_data', 'extract_preprocessor', 'extract_spec_parsnip', 'fit_residuals', 'forecast', 'get_feature_comparison', 'get_group_fit', 'get_group_residuals', 'predict', 'reconcile', 'save_mlflow', 'selected_features', 'sensitivity']

Workflow.fit         (self, data: pandas.core.frame.DataFrame, data_calibration: Optional[pandas.core.frame.DataFrame] = None, _prepared_recipe: Optional[ForwardRef('PreparedRecipe')] = None, verbose: bool = False, _fold_context=None, fold_context=None) -&gt; 'WorkflowFit'
Workflow.fit_nested  (self, data: pandas.core.frame.DataFrame, group_col: str, per_group_prep: bool = True, min_group_size: int = 30, n_jobs: Optional[int] = None, verbose: bool = False, allow_pooled_fallback: bool = False) -&gt; 'NestedWorkflowFit'
Workflow.fit_global  (self, data: pandas.core.frame.DataFrame, group_col: str, verbose: bool = False, _fold_context=None, fold_context=None) -&gt; 'WorkflowFit'</div>


```mermaid
flowchart LR
    R["add_formula() or add_recipe()"] --> W["Workflow (immutable)"]
    M["add_model()"] --> W
    PP["add_postprocessor()"] --> W
    W -- "fit(train)" --> WF["WorkflowFit: prepped recipe + fitted model"]
    WF --> PR["predict(new_data)"]
    WF --> EV["evaluate(test)"]
    WF --> FC["forecast(horizon=N)"]
    WF --> CP["conformal_predict(data, alpha)"]
```

## Example 1: recipe plus model, fit on train, evaluate on test

The workflow normalises four numeric predictors and one-hot encodes `country`, then fits a linear model on `refinery_kbd`. The test rows are passed to `evaluate()`, never to `fit()`.

```python
import numpy as np, pandas as pd
from py_workflows import workflow
from py_parsnip import linear_reg
from py_recipes import recipe

df = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["date", "country", "refinery_kbd", "brent", "dubai", "wti", "urals_cracking_nw_europe"]
df = df[cols]
train, test = df[df["date"] < "2018-01-01"], df[df["date"] >= "2018-01-01"]

num = ["brent", "dubai", "wti", "urals_cracking_nw_europe"]
rec = (recipe("refinery_kbd ~ brent + dubai + wti + urals_cracking_nw_europe + country", train)
       .step_normalize(num).step_dummy(["country"]))
wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
print("type:", type(wf).__name__, "| model:", wf.spec.model_type, "| post:", wf.post)

fit = wf.fit(train).evaluate(test)
print("fit type:", type(fit).__name__)
print(fit.predict(test.head(3)).round(1))
stats = fit.extract_outputs()[2]
print(stats[stats["metric"] == "rmse"][["split", "value"]].round(1).to_string(index=False))
print("\nextract_preprocessor:", type(fit.extract_preprocessor()).__name__,
      "| extract_fit_parsnip:", type(fit.extract_fit_parsnip()).__name__)
print("baked training frame:", fit.extract_preprocessed_data(train).shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">type: Workflow | model: linear_reg | post: None
fit type: WorkflowFit
       .pred
1440   489.6
1441   151.1
1442  2010.2
split       value
train  206.069688
 test  264.562931

extract_preprocessor: PreparedRecipe | extract_fit_parsnip: ModelFit
baked training frame: (1440, 16)</div>

To see that nothing from the test rows leaked into the preprocessing, compare the means the fit learned with the training means:

```python
prepared = fit.extract_preprocessor()
norm = next(s for s in prepared.prepared_steps if type(s).__name__ == "PreparedStepNormalize")
from py_recipes import tidy_step
learned = tidy_step(norm).set_index("term")["estimate"]
print("learned brent mean:", round(learned["brent:mean"], 4))
print("train brent mean:  ", round(train["brent"].mean(), 4))
print("all-rows brent mean (would be a leak):", round(df["brent"].mean(), 4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">learned brent mean: 79.8943
train brent mean:   79.8943
all-rows brent mean (would be a leak): 75.4111</div>

## Formula or recipe

`add_formula("y ~ x1 + x2")` hands the formula straight to the model, which molds it ([Chapter 159](171-submodule-py_hardhat.md)). `add_recipe(rec)` transforms the frame first. With a recipe the baked columns become the model's predictors, so the model's formula is built from them; the next block prints the formula the fit above actually used.

```python
print(fit.extract_formula())

simple = workflow().add_formula("refinery_kbd ~ brent + wti").add_model(linear_reg().set_engine("sklearn"))
print(simple.fit(train).predict(test.head(2)).round(1))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">refinery_kbd ~ brent + dubai + wti + urals_cracking_nw_europe + country_Algeria + country_Denmark + country_Germany + country_Italy + country_Netherlands + country_Norway + country_Romania + country_Russian_Federation + country_Turkey + country_United_Kingdom
       .pred
1440  1278.0
1441  1278.0</div>

## Example 2: a workflow is portable: SQL and script export

`to_sql(workflow_fit, table="input", dialect="ansi")` turns a fitted linear workflow into one SQL expression, with the learned normalisation constants and coefficients inlined. `workflow_to_script(workflow)` returns Python source that rebuilds a workflow. The SQL below is run on an in-memory SQLite database against the test rows of a single country and compared with `predict()`.

```python
import sqlite3
ger = df[df["country"] == "Germany"].reset_index(drop=True)
g_train, g_test = ger[ger["date"] < "2018-01-01"], ger[ger["date"] >= "2018-01-01"]

rec_g = recipe("refinery_kbd ~ brent + urals_cracking_nw_europe", g_train).step_normalize(["brent", "urals_cracking_nw_europe"])
wf_g = workflow().add_recipe(rec_g).add_model(linear_reg().set_engine("sklearn"))
fit_g = wf_g.fit(g_train)

from py_workflows import to_sql, workflow_to_script
sql = to_sql(fit_g)
print(sql[:260], "...")

con = sqlite3.connect(":memory:")
g_test.to_sql("input", con, index=False)
from_sql = pd.read_sql_query(sql, con)[".pred"].to_numpy()
print("\nSQL result equals predict():", np.allclose(from_sql, fit_g.predict(g_test)[".pred"].to_numpy()))
print("\n" + workflow_to_script(wf_g))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">SELECT (2011.0218458333334 + -9.0738461471334269 * ((("brent") - 79.894305555555576) / 26.407398023112393) + 65.748173014499415 * ((("urals_cracking_nw_europe") - 5.8724999999999996) / 2.5191046414241005)) AS ".pred" FROM "input" ...

SQL result equals predict(): True

"""Workflow rebuilt from an in-memory py-tidymodels object."""
from py_parsnip.model_spec import ModelSpec
from py_workflows import workflow
from py_recipes import recipe

def build_workflow():
    rec = (
        recipe('refinery_kbd ~ brent + urals_cracking_nw_europe')
        .step_normalize(columns=['brent', 'urals_cracking_nw_europe'])
    )
    return (
        workflow()
        .add_recipe(rec)
        .add_model(ModelSpec(model_type='linear_reg', mode='regression', engine='sklearn', args={'intercept': True}))
    )</div>

## Example 3: postprocessing, forecasting and conformal intervals

`add_postprocessor(clip=(lower, upper), round=, threshold=, calibrate=, bound_prediction=, ...)` applies a step to predictions after the model. Here the upper clip is set to the median prediction so the effect is visible.

```python
base = workflow().add_formula("refinery_kbd ~ brent + wti").add_model(linear_reg().set_engine("sklearn"))
raw = base.fit(g_train).predict(g_test)[".pred"]
cap = float(raw.median())
clipped = base.add_postprocessor(clip=(None, cap)).fit(g_train).predict(g_test)[".pred"]
print(f"max prediction: {raw.max():.1f} -> {clipped.max():.1f} (cap {cap:.1f})")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">max prediction: 2045.7 -&gt; 1998.5 (cap 1998.5)</div>

`WorkflowFit.forecast(horizon=N)` generates future dates for a time-series workflow. `conformal_predict(new_data, alpha=..., method="auto")` gives distribution-free intervals.

```python
from py_parsnip import exp_smoothing
ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])
ets = (workflow().add_formula("passengers ~ date")
       .add_model(exp_smoothing(seasonal_period=12, trend="additive", season="multiplicative")).fit(ap.iloc[:132]))
print(ets.forecast(horizon=3).round(1).to_string())

ci = base.fit(g_train).conformal_predict(g_test.head(3), alpha=0.1)
print("\nconformal columns:", [c for c in ci.columns if c.startswith(".")])
aci = base.fit(g_train).conformal_predict(g_test.head(3), alpha=0.1, method="aci", gamma=0.005)
print("method='aci' adds:", [c for c in aci.columns if c.startswith(".") and c not in ci.columns])
print(ci[[".pred", ".conf_alpha", ".conf_coverage"]].round(2).to_string())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                 date  .pred
date                        
1960-01-01 1960-01-01  471.8
1960-02-01 1960-02-01  494.5
1960-03-01 1960-03-01  525.5

conformal columns: ['.pred', '.conf_method', '.pred_lower', '.pred_upper', '.conf_alpha', '.conf_coverage']
method='aci' adds: ['.aci_alpha_t']
     .pred  .conf_alpha  .conf_coverage
0  1996.23          0.1             0.9
1  2015.95          0.1             0.9
2  2011.96          0.1             0.9</div>

![Germany test-period refinery_kbd with the point prediction and a 90 percent conformal band](../images/ch175_conformal_band.png)

*Germany from refinery_margins.csv, linear model on brent and wti fitted before 2018, 48 test months. The band is the conformal_predict(alpha=0.1) interval. Only 54% of the actuals fall inside it: every test month sits below the prediction, so a band sized on training residuals does not reach the nominal 90%.*

## Example 4: per-group and pooled fits

`fit_nested(data, group_col, per_group_prep=True, min_group_size=30, n_jobs=None, allow_pooled_fallback=False)` fits one workflow per group, each with its own recipe preparation. `fit_global(data, group_col)` fits one model on all rows.

```python
rec_p = recipe("refinery_kbd ~ brent + urals_cracking_nw_europe", train).step_normalize(["brent", "urals_cracking_nw_europe"])
wf_p = workflow().add_recipe(rec_p).add_model(linear_reg().set_engine("sklearn"))

nested = wf_p.fit_nested(train, group_col="country").evaluate(test)
print(type(nested).__name__, "with", len(nested.group_fits), "groups")
resid = nested.get_group_residuals()
print("residual series per group:", {k: len(v) for k, v in list(resid.items())[:3]}, "...")

ns = nested.extract_outputs()[2]
print(ns[(ns["metric"] == "rmse") & (ns["split"] == "test")][["country", "value"]].round(1).head(4).to_string(index=False))

pooled = wf_p.fit_global(train, group_col="country").evaluate(test)
print("\nglobal formula (no group term is added):", pooled.extract_formula())
print("global:", type(pooled).__name__, "->",
      round(float(pooled.extract_outputs()[2].query("metric == 'rmse' and split == 'test'")["value"].iloc[0]), 1))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">NestedWorkflowFit with 10 groups
residual series per group: {'Algeria': 144, 'Denmark': 144, 'Germany': 144} ...
country       value
Algeria  147.537925
Denmark   14.221737
Germany  201.219091
  Italy  193.712636

global formula (no group term is added): refinery_kbd ~ brent + urals_cracking_nw_europe
global: WorkflowFit -&gt; 1573.9</div>

The pooled model's RMSE is far above the per-group ones because it fits one line to ten series on very different scales, and, as the printed formula shows, `Workflow.fit_global` did not add a country term to this recipe workflow. If you want group effects in a pooled model, put the group column in the formula or recipe (for example `step_dummy`).

The group-size rule: groups with fewer than `min_group_size` rows are **skipped** rather than fitted on a recipe prepared over the pooled panel; `allow_pooled_fallback=True` restores the old pooled fallback and its leak. A run in which every group is below the threshold behaves differently, as this call shows (each group has 144 rows; the threshold is set to 150):

```python
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    small = wf_p.fit_nested(train, group_col="country", min_group_size=150)
print("groups fitted:", len(small.group_fits))
print("warning:", str(caught[0].message))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">groups fitted: 10
warning: Every group is below min_group_size=150 (smallest has 144 rows). Each group will be prepped on its own rows. No pooled recipe is used, so other groups' rows do not enter preprocessing.</div>

The warning says each group is prepped on its own rows with no pooled recipe. I did not test a mixed case, where only some groups are undersized, so the skip behaviour described in the repository's `CLAUDE.md` is not demonstrated here.

## Gotchas (verified here)

| Wrong | Right |
|---|---|
| `workflow.fit(all_data)` then score on a slice | Fit on training rows, `evaluate(test)` on the rest |
| Calling `forecast()` on a stacked panel fit | It raised `KeyError` for the `country` column on the stacked-panel fit (block above); forecast a single series, or use a nested fit's `forecast` (I did not run that one) |
| Expecting `add_postprocessor` to mutate | It returns a new workflow |
| Assuming a pooled recipe is used for small groups | `allow_pooled_fallback` defaults to `False` |
| Reusing `n_jobs=-1` with `fit_nested` on very many groups | The worker count is capped for large group counts (`py_workflows/parallel_utils.py`); I did not trigger the cap here |

The forecast row in the table above, run on the Example 1 fit (a recipe workflow fitted on the stacked panel):

```python
try:
    fit.forecast(horizon=3)
except Exception as e:
    print(type(e).__name__, "->", str(e)[:90])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">KeyError -&gt; "None of [Index(['country'], dtype='object')] are in the [columns]"</div>

## Dashboard

The dashboard's executor builds a `Workflow` per model and recipe (`services/workflow_executor.py`) and picks the fit routine from the Execute section's fit mode: standard, nested (per-group models) or global. The Build page also carries a `PostprocessorEditor` (`frontend/src/features/workflow/builder/`) whose payload is handled by `services/postprocessor_payload.py`. Per-group runs default to `per_group_prep=True`, undersized groups are skipped, and the skip or leak warning from `fit_nested` is captured into the run's workflow errors with kind `warning` so the page shows it. The Forecast tab calls `WorkflowFit.forecast`; its conformal intervals are `conformal_predict`.

Execute section: fit mode "Nested (per-group models)", group by country:

![Build & Execute, Execute section: nested per-group fit mode grouped by country, budget and safeguards.](../images/dash/dash_build_execute.png)

Forecast tab, an `arima_reg` forecast of the airline series for 12 months with the values table:

![Forecast tab: 12-month forecast after the airline series with the forecast values table and Download CSV.](../images/dash/dash_forecast_airpassengers_ets.png)

## When to use it, pros and cons

Use a `Workflow` whenever there is any preprocessing, so that fitting and prediction cannot drift apart. Use a bare `ModelSpec` only for a one-off fit with a formula.

| Pros | Cons |
|---|---|
| Recipe prepared inside `fit()`: no manual prep/bake bookkeeping | An extra object layer to learn |
| Per-group, pooled and time-series entry points share one API | Per-group fits multiply cost; many groups need `n_jobs` care |
| Export to SQL and script for deployment | `to_sql` covers models whose form can be written in SQL (here, a linear model); I did not test other models |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 160: py_parsnip](172-submodule-py_parsnip.md) and [Chapter 161: py_recipes](173-submodule-py_recipes.md), the two halves a workflow joins
- [Chapter 164: py_workflowsets](176-submodule-py_workflowsets.md), which runs many workflows
