# Chapter 161: py_recipes

## Learning Objectives

- Describe the prep/bake split and why it is the library's main leak guard
- Enumerate the `py_recipes` public API and its step catalogue with `inspect` and `py_core`
- Use the default-selector, value-changing-transform and panel (`group_by`) rules correctly
- Build reusable column selectors with `make_selector` and `DatasetVariant`
- Preview a recipe and read what a prepared step learned

`py_recipes` is the feature-engineering layer: a `Recipe` is an ordered list of steps that are *learned* on training data (`prep`) and *replayed* on any data (`bake`). This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md). Individual steps are covered in the recipe chapters of this book; here the focus is the machinery around them.

## Purpose and layer

`py_recipes` is **Layer 5** in the repository's numbering, and `py_workflows` imports it (the dependency graph is acyclic and bottom-up, per the repository's `CLAUDE.md`). Steps are **methods** on the `Recipe` object: `rec.step_normalize(["x1"])`. `prep()` returns a `PreparedRecipe` holding the fitted state of each step (means, levels, selected columns); `bake(new_data)` applies that state.

## Public API tour

```python
import inspect, py_recipes as r
from py_recipes import Recipe

names = r.__all__
classes = [n for n in names if inspect.isclass(getattr(r, n))]
step_classes = [n for n in classes if n.startswith("Step")]
funcs = [n for n in names if callable(getattr(r, n)) and not inspect.isclass(getattr(r, n))]
selectors = [n for n in funcs if n.startswith("all_") or n in {"starts_with", "ends_with", "contains", "matches",
             "everything", "one_of", "none_of", "where", "union", "intersection", "difference"}]
print("names in __all__:", len(names), "| step classes exported:", len(step_classes))
print("selector helpers:", selectors)
print("other classes:", [n for n in classes if not n.startswith("Step")])
print("other functions:", [n for n in funcs if n not in selectors and not n.startswith("step_")])

methods = sorted(n for n in dir(Recipe) if n.startswith("step_"))
print("\nstep_ methods on Recipe:", len(methods))
print("Recipe non-step methods:", [n for n, o in inspect.getmembers(Recipe) if not n.startswith(("_", "step_")) and callable(o)])
print("PreparedRecipe methods:", [n for n, o in inspect.getmembers(r.PreparedRecipe) if not n.startswith("_") and callable(o)])
print("\nrecipe()       ", inspect.signature(r.recipe))
print("Recipe.prep    ", inspect.signature(Recipe.prep))
print("PreparedRecipe.bake", inspect.signature(r.PreparedRecipe.bake))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">names in __all__: 105 | step classes exported: 46
selector helpers: ['all_numeric', 'all_nominal', 'all_integer', 'all_float', 'all_string', 'all_datetime', 'all_predictors', 'all_outcomes', 'all_numeric_predictors', 'all_nominal_predictors', 'starts_with', 'ends_with', 'contains', 'matches', 'everything', 'one_of', 'none_of', 'where', 'union', 'intersection', 'difference']
other classes: ['Recipe', 'PreparedRecipe', 'RecipePreview', 'FoldContext', 'MissingOutcomeError', 'VintageContext', 'RecipeSuggestion', 'ScoreResult', 'DatasetVariant']
other functions: ['degree_day_diagnostics', 'smearing_factor', 'chow_test', 'cusum_test', 'sup_f_test', 'recipe', 'suggest_recipe', 'desc', 'score_corr', 'score_variance', 'score_mutual_info', 'suggest_model_type', 'has_role_selector', 'resolve_selector', 'resolve_step_columns', 'make_selector', 'make_pattern_selector', 'bind_scores', 'fill_safe_values', 'rank_best_score', 'tidy_step']

step_ methods on Recipe: 184
Recipe non-step methods: ['add_role', 'add_step', 'describe_step', 'has_role', 'plot_trace', 'prep', 'preview', 'remove_role', 'trace_pipeline', 'update_role']
PreparedRecipe methods: ['bake', 'juice', 'selected_features']

recipe()        (formula_or_data: Union[str, pandas.core.frame.DataFrame, NoneType] = None, data: Optional[pandas.core.frame.DataFrame] = None) -&gt; py_recipes.recipe.Recipe
Recipe.prep     (self, data: pandas.core.frame.DataFrame, training: bool = True, fold_context: Optional[Any] = None, *, outcome: Optional[str] = None) -&gt; 'PreparedRecipe'
PreparedRecipe.bake (self, new_data: pandas.core.frame.DataFrame) -&gt; pandas.core.frame.DataFrame</div>

## The step catalogue

The 184 `step_*` methods are catalogued by `py_core.list_steps()` ([Chapter 158](170-submodule-py_core.md)), including which are supervised (they use the outcome while learning).

```python
from collections import Counter
from py_core import list_steps

steps = list_steps()
by_mod = Counter(s["module"].split(".")[-1] for s in steps)
print("steps:", len(steps), "| supervised:", sum(s["supervised"] for s in steps), "| step modules:", len(by_mod))
print("largest step modules:", by_mod.most_common(8))
print("\nsupervised examples:", [s["name"] for s in steps if s["supervised"]][:6])
print("unsupervised examples:", [s["name"] for s in steps if not s["supervised"]][:6])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">steps: 184 | supervised: 87 | step modules: 90
largest step modules: [('impute', 8), ('advanced_selection', 7), ('practical_selection', 7), ('filter_supervised', 7), ('timeseries', 6), ('timeseries_transformations', 6), ('feature_engine_steps', 6), ('ensemble_selection', 6)]

supervised examples: ['step_splitwise', 'step_quantile_encode', 'step_target_encode', 'step_lencode_bayes', 'step_lencode_glm', 'step_lencode_mixed']
unsupervised examples: ['step_impute_median', 'step_impute_mean', 'step_impute_mode', 'step_impute_knn', 'step_impute_linear', 'step_impute_bag']</div>

A new supervised step must also be added to `_SUPERVISED_STEP_TYPE_NAMES` in `py_workflows/supervised_steps.py`, or a workflow will not treat it as supervised (stated in the repository's `CLAUDE.md`; I did not test adding one).

## Example 1: learn on train, replay on test

`prep(train)` learns, `bake(test)` replays. The test rows never influence the learned means. Three things are verified below: `step_normalize` standardises with the **training** mean, it uses the population standard deviation (`ddof=0`), and `step_log` keeps the source column and adds `brent_log`.

```python
import numpy as np, pandas as pd
from py_recipes import recipe

df = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["date", "country", "refinery_kbd", "brent", "dubai", "wti", "urals_cracking_nw_europe"]
df = df[cols]
train, test = df[df["date"] < "2018-01-01"], df[df["date"] >= "2018-01-01"]

rec = (recipe("refinery_kbd ~ brent + dubai + wti + urals_cracking_nw_europe", train)
       .step_log(["brent"])
       .step_normalize(["dubai", "wti"]))
prepped = rec.prep(train)
baked = prepped.bake(test)

print("baked columns:", baked.columns.tolist())
mu = train["dubai"].mean()
for ddof in (0, 1):
    print(f"dubai == (x - train mean) / train std(ddof={ddof}):",
          np.allclose(baked["dubai"], (test["dubai"] - mu) / train["dubai"].std(ddof=ddof)))
print("test mean of baked dubai (not 0, because the TRAIN mean was used):", round(baked["dubai"].mean(), 4))
print("brent kept:", np.allclose(baked["brent"], test["brent"]), "| brent_log == log(brent):",
      np.allclose(baked["brent_log"], np.log(test["brent"])))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">baked columns: ['date', 'country', 'refinery_kbd', 'brent', 'dubai', 'wti', 'urals_cracking_nw_europe', 'brent_log']
dubai == (x - train mean) / train std(ddof=0): True
dubai == (x - train mean) / train std(ddof=1): False
test mean of baked dubai (not 0, because the TRAIN mean was used): -0.6374
brent kept: True | brent_log == log(brent): True</div>


```mermaid
flowchart LR
    TR["train rows"] --> P["prep(train): learn means, levels, lags state"]
    P --> PR["prepped recipe"]
    PR --> B1["bake(train)"]
    PR --> B2["bake(test): replay with train statistics"]
    TE["test rows"] --> B2
```

Value-changing steps (`step_log`, `step_sqrt`, `step_boxcox`, `step_yeojohnson`, `step_inverse`, `step_stationary`) preserve the original column by default and write `<col><suffix>`. Pass `inplace=True` (or `suffix=None` for `step_stationary`) for the legacy overwrite. Steps that only rescale (`step_normalize`, `step_center`, `step_scale`, `step_dummy`, encoders) stay in place, as the output above shows.

## Example 2: lags on a panel need `group_by`

The refinery file stacks ten countries. A plain lag shifts across the group boundary, so Denmark's first row would read Algeria's last value. `group_by=` resets the lag per group. The lag steps assume rows are already sorted within each group (they take no date column).

```python
base = recipe("refinery_kbd ~ brent", train)
with_group = base.step_lag(["refinery_kbd"], lags=[1], group_by="country").prep(train).bake(train)
no_group = recipe("refinery_kbd ~ brent", train).step_lag(["refinery_kbd"], lags=[1]).prep(train).bake(train)

k = train.index[train["country"] == "Denmark"][0]       # Denmark's first row (Jan 2006)
print(train.loc[[k - 1, k], ["country", "date", "refinery_kbd"]].to_string())
print("\nlag_1 at Denmark's first row, group_by='country':", with_group.loc[k, "refinery_kbd_lag_1"])
print("lag_1 at Denmark's first row, no group_by:       ", no_group.loc[k, "refinery_kbd_lag_1"],
      "<- Algeria's value leaks in")
print("\nNaN count per country (group_by):", with_group.groupby("country")["refinery_kbd_lag_1"].apply(lambda s: s.isna().sum()).head(3).to_dict())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   country       date  refinery_kbd
0  Algeria 2006-01-01      450.0000
1  Denmark 2006-01-01      172.9948

lag_1 at Denmark's first row, group_by='country': nan
lag_1 at Denmark's first row, no group_by:        450.0 &lt;- Algeria's value leaks in

NaN count per country (group_by): {'Algeria': 1, 'Denmark': 1, 'Germany': 1}</div>

![First twelve stacked refinery rows: actual refinery_kbd, the lag without group_by and the lag with group_by='country'](../images/ch173_lag_group_by.png)

*The first 12 rows of the training frame of refinery_margins.csv (stacked by date, one row per country each month). Without group_by each lag is the previous row, a different country; with group_by the first row of each country is NaN and only the two February rows have a lag.*

## Example 3: default selectors and the univariate fallback

Omitting the column argument means `all_numeric_predictors()`, which excludes the outcome (so a recipe cannot scale or lag the target by accident). When that resolves to **zero** columns, as in a univariate series where only the outcome is numeric, the selection falls back to `all_numeric()`, so `step_lag(lags=[1, 12])` builds autoregressive features with no special-casing. Explicit columns are never overridden.

```python
ap = pd.read_csv("react-dashboard/backend/sample_data/airpassengers.csv", parse_dates=["date"])

uni = recipe("passengers ~ date", ap).step_lag(lags=[1, 12]).prep(ap).bake(ap)
print("univariate default ->", uni.columns.tolist(), "| complete rows:", uni.dropna().shape[0])

multi = recipe("refinery_kbd ~ brent + dubai", train).step_lag(lags=[1]).prep(train).bake(train)
print("multivariate default ->", [c for c in multi.columns if "lag" in c], "(outcome not lagged)")

named = recipe("refinery_kbd ~ brent + dubai", train).step_lag(["refinery_kbd"], lags=[1]).prep(train).bake(train)
print("naming the outcome ->", [c for c in named.columns if "lag" in c])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">univariate default -&gt; ['date', 'passengers', 'passengers_lag_1', 'passengers_lag_12'] | complete rows: 132
multivariate default -&gt; ['brent_lag_1', 'dubai_lag_1', 'wti_lag_1', 'urals_cracking_nw_europe_lag_1'] (outcome not lagged)
naming the outcome -&gt; ['refinery_kbd_lag_1']</div>

## Example 4: reusable selectors and dataset variants

`make_selector(mode, columns=None, *, patterns=None, ignore_case=False)` builds a callable that any `columns=` argument accepts. Modes are `include`, `exclude`, `include_contains` and `exclude_contains`. `DatasetVariant(name, selector=None, stack=None, split=None)` bundles a selector with stable metadata for sweeping one model over feature subsets.

```python
from py_recipes import make_selector, DatasetVariant, tidy_step

wide = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])[
    ["date", "country", "refinery_kbd", "brent", "dubai", "wti", "urals_cracking_nw_europe", "brent_hydroskimming_nw_europe"]]

sel = make_selector("include_contains", patterns=["brent", "dubai"])
print("mode:", sel.mode, "->", sel(wide))
print("exclude mode:", make_selector("exclude", ["date", "country", "refinery_kbd"])(wide))

variant = DatasetVariant("crude_only", selector=sel)
print("variant columns:", variant.columns(wide), "| applied shape:", variant.apply(wide).shape)

prepped = recipe("refinery_kbd ~ .", wide).step_normalize(sel).prep(wide)
print("\nprepared steps:", [type(s).__name__ for s in prepped.prepared_steps])
print(tidy_step(prepped.prepared_steps[0]).head(4).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">mode: include_contains -&gt; ['brent', 'dubai', 'brent_hydroskimming_nw_europe']
exclude mode: ['brent', 'dubai', 'wti', 'urals_cracking_nw_europe', 'brent_hydroskimming_nw_europe']
variant columns: ['brent', 'dubai', 'brent_hydroskimming_nw_europe'] | applied shape: (1920, 3)

prepared steps: ['PreparedStepNormalize']
       term  estimate std_error statistic p_value
 brent:mean 75.411146      &lt;NA&gt;      &lt;NA&gt;    &lt;NA&gt;
brent:scale 25.127397      &lt;NA&gt;      &lt;NA&gt;    &lt;NA&gt;
 dubai:mean 73.075781      &lt;NA&gt;      &lt;NA&gt;    &lt;NA&gt;
dubai:scale 24.213875      &lt;NA&gt;      &lt;NA&gt;    &lt;NA&gt;</div>

`tidy_step()` covers only `PreparedStepPCA`, `PreparedStepNormalize`, `PreparedStepCenter` and `PreparedStepScale`; a tidy method on every prepared step is out of scope.

## Example 5: preview and suggest

`Recipe.preview(data)` shows what a recipe would add, remove and introduce as missing values, using a small sample of rows (the percentages below are over that sample, which is why a lag looks 100% missing). `suggest_recipe(data, outcome, ...)` proposes steps from the data's structure.

```python
rec = recipe("refinery_kbd ~ brent", train).step_lag(["brent"], lags=[1, 3], group_by="country").step_log(["brent"])
pv = rec.preview(train)
print("columns added:  ", pv.columns_added)
print("columns removed:", pv.columns_removed)
print("missing introduced (% of the preview sample):", {k: v for k, v in pv.missingness_introduced_pct.items() if v})

from py_recipes import suggest_recipe
sug = suggest_recipe(train[["date", "country", "refinery_kbd", "brent", "dubai", "wti"]], outcome="refinery_kbd")
for s in sug.steps:
    print(f"{s['step']:14s}{s['columns']}  --  {s['reason']}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">columns added:   ['brent_lag_1', 'brent_lag_3', 'brent_log']
columns removed: []
missing introduced (% of the preview sample): {'brent_lag_1': 100.0, 'brent_lag_3': 100.0}
step_lag      ['refinery_kbd']  --  Lag features for time series outcome (within each series)
step_rolling  ['refinery_kbd']  --  Rolling window statistics for time series outcome (within each series)
step_dummy    ['country']  --  Categorical columns one-hot encoded
step_date     ['date']  --  Extracting date features from 'date'
step_interact ['dubai', 'brent', 'wti']  --  Interaction terms for top correlated predictors</div>

## Two more pitfalls: row-dropping steps and exact-name selectors

A step that drops rows (`step_naomit`) changes the number of rows `bake` returns, so a baked frame no longer lines up with the original rows by position. And `make_selector("include", [...])` matches **exact column names**: a partial name selects nothing, without an error.

```python
rec = recipe("refinery_kbd ~ brent", train).step_lag(["brent"], lags=[3], group_by="country").step_naomit()
baked = rec.prep(train).bake(test)
print("test rows:", len(test), "| baked rows:", len(baked), "(rows with a NaN lag were dropped)")

print("include exact name  :", make_selector("include", ["brent"])(wide))
print("include partial name:", make_selector("include", ["brent_hydro"])(wide), "<- nothing, no error")
print("include_contains    :", make_selector("include_contains", patterns=["brent_hydro"])(wide))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">test rows: 480 | baked rows: 450 (rows with a NaN lag were dropped)
include exact name  : ['brent']
include partial name: [] &lt;- nothing, no error
include_contains    : ['brent_hydroskimming_nw_europe']</div>

## Gotchas (verified here)

| Wrong | Right |
|---|---|
| Expecting `step_log(["x"])` to overwrite `x` | It writes `x_log`; pass `inplace=True` to overwrite |
| `step_lag(["y"], lags=[1])` on stacked panels without `group_by` | Add `group_by="country"`; otherwise lags cross series |
| Fitting the recipe on all rows, then splitting | `prep(train)` then `bake(test)` |
| Assuming `step_normalize` uses the sample standard deviation | It matched `ddof=0` here |
| `make_selector("include", ["brent_hydro"])` for a partial name | Selects nothing silently; use `include_contains` with `patterns=` |
| Reading `suggest_recipe` as what the dashboard recommends | The dashboard's `/recommend` route uses a rule engine in `py_mcp/tools/recipes.py`, not `suggest_recipe` |

## Dashboard

The Recipes page (`/recipes`, `frontend/src/features/recipes/`) mounts the builder's recipe studio and a code pane. The step list comes from `GET /api/recipes/steps` (`api/routes/recipes.py`), which advertises every `py_core.list_steps()` name; `POST /api/recipes/bake` prepares and bakes a recipe on the loaded dataset so the page can preview each stage; `POST /api/recipes/recommend` returns tiered step recommendations from the MCP rule engine. The code pane generates the Python you would write by hand.

The Recipes page with no steps, showing the generated `Recipe(...)` code and the recipe grid builder:

![Recipes page with no steps: the recipe builder, generated Python code and the recipe grid builder.](../images/dash/dash_recipes_empty.png)

Two steps added, a lag and a rolling mean, with the step Inspector open:

![Recipes page with step_lag and step_rolling in the pipeline and the step Inspector open.](../images/dash/dash_recipes_lag_rolling.png)

The code generated for that pipeline:

![Generated code for the lag and rolling pipeline: step_lag with lags 1, 7, 14 and step_rolling with window 7.](../images/dash/dash_recipes_code.png)

## When to use it, pros and cons

Use a `Recipe` for any preprocessing that learns from data (scaling, encoding, imputation, selection) or that must be replayed identically at prediction time. For a purely algebraic transform of a column, a formula term is lighter.

| Pros | Cons |
|---|---|
| prep/bake keeps test data out of everything learned | A recipe must be prepped on the right rows; prepping on all rows silently leaks |
| 184 steps, one fluent API | Large surface: some steps need optional packages, and supervised steps depend on the outcome |
| Selectors and `group_by` make panel work explicit | `group_by` assumes sorted rows and must be passed per step |
| Previews and traces expose what each step did | `tidy_step` covers only four prepared-step types |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 158: py_core](170-submodule-py_core.md), the step catalogue
- [Chapter 163: py_workflows](175-submodule-py_workflows.md), which prepares a recipe on the training rows only
- [Chapter 80: Filter scores and supervised step safety](86-filter-scores-and-supervised-step-safety.md)
