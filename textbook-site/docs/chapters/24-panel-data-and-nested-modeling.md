# Chapter 44: Panel Data and Nested Modeling

## Learning Objectives

- Understand panel and grouped data structures and why they require specialized modeling approaches
- Fit separate models per group using `Workflow.fit_nested()`
- Fit a single pooled model across groups using `Workflow.fit_global()`
- Implement fixed and random effects estimation with `panel_reg()`
- Extract, compare, and interpret per-group results from `NestedWorkflowFit`
- Speed up grouped modeling with parallel processing via `n_jobs`

## What Is Panel Data?

Panel data --- also known as longitudinal data or grouped time series --- arises whenever you observe multiple entities repeatedly over time. Each entity (a store, a patient, a region, a sensor) generates its own time series, and the collection of all those series forms a panel.

Examples abound in practice:

- **Retail**: Daily sales for 200 stores across 3 years
- **Finance**: Monthly returns for 50 stocks over 10 years
- **Healthcare**: Weekly patient vitals across 100 patients in a clinical trial
- **Energy**: Hourly electricity demand across 30 substations

![Panel Data Structure: A grid showing 5 entities (stores) observed across 12 time periods (months). Each colored cell is an observation with its value. The horizontal dimension captures longitudinal variation (time), while the vertical dimension captures cross-sectional variation (entities). A few missing cells illustrate that panels can be unbalanced.](../images/ch24_panel_structure.png)

The defining characteristic is a **group column** that identifies which entity each row belongs to. A typical panel DataFrame looks like this:

```python
import pandas as pd

data = pd.DataFrame({
    "date": pd.date_range("2023-01-01", periods=12, freq="MS").tolist() * 3,
    "store_id": ["A"] * 12 + ["B"] * 12 + ["C"] * 12,
    "sales": [100, 110, 105, 120, 130, 125, 140, 135, 150, 145, 160, 170,
              200, 210, 220, 215, 230, 225, 240, 250, 245, 260, 255, 270,
              50, 55, 52, 58, 60, 57, 65, 62, 68, 70, 72, 75],
    "price": [10, 10, 11, 11, 10, 10, 12, 12, 11, 11, 10, 10,
              15, 15, 14, 14, 15, 16, 16, 15, 14, 14, 15, 15,
              8, 8, 9, 9, 8, 8, 7, 7, 8, 8, 9, 9],
    "promo": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
              1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
              0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
})
```

Each store here has only 12 monthly rows, below the default `min_group_size=30`, so `fit_nested()` would skip every group and fit nothing. This toy panel is for reading the structure, so the calls below pass `min_group_size=12` explicitly. On real data use groups of at least 30 rows (each country in `_md/__data/european_gas_demand_weather_data.csv` has thousands of daily rows) and leave the default alone.

The critical modeling question is: should each store get its own model, or should all stores share a single model? py-tidymodels supports both approaches and makes it easy to compare them.

```mermaid
graph TD
    subgraph "Panel Data Structure"
        direction TB
        G1[Store A<br/>T observations]
        G2[Store B<br/>T observations]
        G3[Store C<br/>T observations]
    end
    subgraph "Nested Approach"
        G1 --> M1[Model A]
        G2 --> M2[Model B]
        G3 --> M3[Model C]
    end
    subgraph "Global Approach"
        G1 --> MG[Single Model<br/>All Stores]
        G2 --> MG
        G3 --> MG
    end
    style M1 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style M2 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style M3 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style MG fill:#16304D,stroke:#59A8F0,color:#E6EDF7
```

## Two Approaches: Nested vs. Global

### Nested Modeling (`fit_nested`)

Nested modeling fits **one independent model per group**. Store A gets its own linear regression. Store B gets its own. Each model learns only from that group's data.

**When to use nested modeling:**
- Groups have truly different relationships (Store A responds to promotions differently than Store B)
- Sufficient data per group (at least 30-50 observations each)
- You need group-specific coefficients for interpretation

### Global Modeling (`fit_global`)

Global modeling fits **one model across all groups**, with the group column included as a feature. All stores contribute to a single model.

**When to use global modeling:**
- Groups share common patterns
- Some groups have too little data for reliable individual models
- You want to borrow strength across groups (regularization through pooling)

### Panel Regression (`panel_reg`)

Panel regression occupies the middle ground: a mixed-effects model that estimates both **fixed effects** (shared across groups) and **random effects** (group-specific deviations). This is the statistical gold standard for panel data.

## Nested Modeling with `Workflow.fit_nested()`

The `fit_nested()` method on a `Workflow` splits data by group and fits an independent model for each:

```python
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

wf = (
    workflow()
    .add_formula("sales ~ price + promo")
    .add_model(linear_reg())
)

nested_fit = wf.fit_nested(data, group_col="store_id", min_group_size=12)
```

The full signature:

```python title="fit_nested signature — skip undersized groups by default"
Workflow.fit_nested(
    data: pd.DataFrame,
    group_col: str,
    per_group_prep: bool = True,
    min_group_size: int = 30,
    allow_pooled_fallback: bool = False,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
) -> NestedWorkflowFit
```

**Key parameters:**

- `group_col`: The column identifying groups. Must exist in the data.
- `per_group_prep`: When `True` (the default), a recipe preprocessor is fitted separately for each group. This means PCA components, normalization parameters, and feature selection results can differ by group. When `False`, the recipe is fitted once on the full dataset and applied identically to all groups. Formula-based workflows always use shared preprocessing regardless of this setting.
- `min_group_size`: Groups smaller than this (default 30) are **skipped** when `allow_pooled_fallback=False` (the default). They are not fitted, and they are not baked through a recipe prepped on other groups.
- `allow_pooled_fallback`: Set `True` only if you accept the leaky pooled `global_recipe` path described below. Default `False`.
- `n_jobs`: Controls parallel execution. `None` or `1` for sequential, `-1` for all CPU cores, or a positive integer for a specific number of workers.
- `verbose`: Print progress messages during fitting.

![Style A: default skip keeps n < 30 out; allow_pooled_fallback=True lets other groups enter prep. per_group_prep needs a recipe.](../images/style-a/sa_ch24_skip_vs_pool.png)

![Undersized groups: n ≥ 30 is fitted with per_group_prep; n < 30 is skipped unless you opt into allow_pooled_fallback=True, which bakes the small group through a pooled global_recipe. Formula-only workflows never skip.](../images/ch24_nested_skip.png)

> **Policy (2026-06):** the default is to skip an undersized group. Chapter 33 walks through a recipe-backed skip (group C, 8 rows) and the formula-only pitfall (`per_group_prep` falls back to `False` without a recipe, so the skip never fires). The rest of this section documents the *opt-in* leak so you know what `allow_pooled_fallback=True` still does.

### The `allow_pooled_fallback=True` Path Is a Pooled-Data Leak Hole

By default, an undersized group is skipped. It is not fitted, and no other group's rows reach its preprocessing. Only `allow_pooled_fallback=True` lets an undersized group bake through a pooled recipe, and that path is where the leak sits.

There is a second route that the flag does not gate. If a large group's own recipe prep raises an exception, `fit_nested` falls back to the pooled recipe for that group. It warns ("Recipe prep failed for group ... Falling back to global recipe for this group.") and continues, whatever `allow_pooled_fallback` is set to (`py_workflows/workflow.py:1033-1044`, with the deferred pass at `workflow.py:1496-1502`). A prep failure in one group therefore pools that group's preprocessing too. Treat that warning as a leak signal and never as noise.

The pooled recipe is the same `Recipe` object (`self.preprocessor`), prepped on the rows of every group pooled into one frame. `_prep_nested_global_recipe` (`py_workflows/workflow.py:849-862`) makes that call:

```python
if needs_outcome or global_is_univariate:
    return self.preprocessor.prep(data.drop(columns=[group_col]))
return self.preprocessor.prep(data.drop(columns=[outcome_col, group_col]))  # every group's rows at once
```

The pooled recipe is built lazily. `_nested_needs_eager_global_recipe` (`workflow.py:818-848`) builds it up front only when `per_group_prep=False`, or when `allow_pooled_fallback=True` and the panel has both undersized and large groups. Otherwise it is built only when a group's own prep raises (`workflow.py:1500`). With the default per-group prep, large groups never see the full panel.

Each group is routed by one line (`workflow.py:941`):

```python
use_group_recipe = per_group_prep and len(group_data) >= min_group_size
```

With the default, the small group is skipped and the warning says so. With `allow_pooled_fallback=True`, the small group is baked through the pooled recipe, and the warning states that the fallback recipe was prepped on all groups pooled together.

So the small group's own statistics -- and, for a supervised step like `step_select_for_model` or `step_vif`, its own feature-selection decisions -- are derived from *other groups'* rows, not from an abstract "population" the small group happens to be a sample of. That is the opposite of what `per_group_prep=True` promises for every group above the threshold: independent, leak-safe, group-specific preprocessing.

Earlier builds of this chapter quoted a warning that named only the threshold. The current warning discloses the pooling, so a reader who sees it knows what the fallback does.

Here is the leak made concrete on a 2-group panel: a 100-row group ("big", `x1` centered near 100) and a 12-row group ("small", `x1` centered near 1) -- 12 rows is below the default `min_group_size=30`:

```python
import warnings
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe, Recipe
from py_recipes.selectors import all_numeric_predictors
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

np.random.seed(0)
big = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=100, freq="D"),
    "store_id": "big",
    "x1": np.random.randn(100) * 10 + 100,
    "y": np.random.randn(100) * 5 + 500,
})
small = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=12, freq="D"),
    "store_id": "small",
    "x1": np.random.randn(12) * 0.1 + 1,
    "y": np.random.randn(12) * 0.1 + 2,
})
leak_data = pd.concat([big, small], ignore_index=True)

# Spy on every Recipe.prep() call to see exactly what data it receives
prep_calls = []
orig_prep = Recipe.prep
def spy_prep(self, data=None, *args, **kwargs):
    prep_calls.append(len(data) if data is not None else None)
    return orig_prep(self, data, *args, **kwargs)
Recipe.prep = spy_prep

wf_leak = (
    workflow()
    .add_recipe(recipe(leak_data, "y ~ x1").step_normalize(all_numeric_predictors()))
    .add_model(linear_reg())
)

def fit(pooled):
    prep_calls.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = wf_leak.fit_nested(leak_data, group_col="store_id", per_group_prep=True,
                            min_group_size=30, allow_pooled_fallback=pooled)
    msgs = [str(x.message) for x in w if str(x.message).startswith("Group 'small'")]
    print("allow_pooled_fallback =", pooled)
    print("  groups fitted:", list(out.group_fits.keys()))
    print("  Recipe.prep() n_rows:", prep_calls)
    print("  warning says skipped:", "Skipping this group" in msgs[0])
    return out

default_fit = fit(False)
pooled_fit = fit(True)
Recipe.prep = orig_prep

scaler = pooled_fit.group_recipes["small"].prepared_steps[0].scaler
print("mean_/scale_ used to bake 'small':", scaler.mean_, scaler.scale_)
only_small = recipe(small, "y ~ x1").step_normalize(all_numeric_predictors())
only_scaler = only_small.prep(small.drop(columns=["store_id"])).prepared_steps[0].scaler
print("mean_/scale_ if fit on 'small' alone:", only_scaler.mean_, only_scaler.scale_)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
allow_pooled_fallback = False
  groups fitted: ['big']
  Recipe.prep() n_rows: [100]
  warning says skipped: True
allow_pooled_fallback = True
  groups fitted: ['big', 'small']
  Recipe.prep() n_rows: [112, 100]
  warning says skipped: False
mean_/scale_ used to bake 'small': [89.92758617] [32.24171299]
mean_/scale_ if fit on 'small' alone: [1.00680293] [0.07282012]
</div>

With the default, `small` is never fitted, and `Recipe.prep()` runs once, on `big`'s 100 rows. With the opt-in, `Recipe.prep()` runs twice: once with all 112 rows pooled (the pooled recipe used for the small-group fallback), and once with the 100 `big` rows (that group's own recipe). It is **never** called with the small group's own 12 rows. As a result, the `x1` values fed to `small`'s model are normalized against a mean of ~90 and a scale of ~32 --- `big`'s statistics -- when `small`'s own data is centered near 1 with a scale near 0.07. Every normalized feature `small`'s model ever sees is, in effect, contaminated by `big`'s distribution.

**Pitfall (observed).** With `allow_pooled_fallback=True`, raising or lowering `min_group_size` does more than set a
"how much data is enough" tuning knob: it moves a leak-safety boundary. Any group that ends up
below it inherits statistics (and, for supervised selection steps, feature-selection *decisions*)
computed partly or wholly from rows it never contributed. For leak-sensitive panel work with a
long tail of small groups, either set `min_group_size` deliberately low enough that only groups
you are comfortable pooling fall back, or drop undersized groups from the panel before calling
`fit_nested()` rather than relying on the fallback silently absorbing them.

### Per-Group vs. Shared Preprocessing

The `per_group_prep` parameter matters when your recipe includes data-dependent steps like normalization, PCA, or feature selection. Consider this example:

```python
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

wf_recipe = (
    workflow()
    .add_recipe(
        recipe(data, "sales ~ price + promo")
        .step_normalize(all_numeric_predictors())
    )
    .add_model(linear_reg())
)

# Per-group: each store gets its own mean/std for normalization
nested_per = wf_recipe.fit_nested(data, group_col="store_id", per_group_prep=True, min_group_size=12)

# Shared: all stores use the same mean/std (computed on full data)
nested_shared = wf_recipe.fit_nested(data, group_col="store_id", per_group_prep=False, min_group_size=12)
```

With `per_group_prep=True`, Store A's price column is normalized using Store A's mean and standard deviation. With `per_group_prep=False`, the global mean and standard deviation are used for all stores.

> **py-tidymodels Extra:** The `per_group_prep` option has no direct equivalent in R's tidymodels. It enables group-specific feature engineering within a single `fit_nested()` call, which would otherwise require manual looping in R.

### Parallel Execution

For large panels (tens or hundreds of groups), fitting can be slow. Use `n_jobs` to parallelize across CPU cores:

```python
# Use all available cores
nested_fit = wf.fit_nested(
    data,
    group_col="store_id",
    min_group_size=12,
    n_jobs=-1,
    verbose=True
)
```

The parallel backend uses `loky` for true multiprocessing (not threads), providing 3-6x speedup on CPU-bound workloads. Note that formula-based workflows (without a recipe) cannot be parallelized and will fall back to sequential execution with a warning.

`WorkflowSet.fit_nested()` spends `n_jobs` in one of two places. With a single workflow, the set passes `n_jobs` to that workflow's per-group fit, so the groups fan out and the 120-group worker cap applies. With several workflows, the outer pool is the only pool: the workflows run in parallel and each per-group fit stays sequential (`py_workflowsets/workflowset.py:2146`).

## Global Modeling with `Workflow.fit_global()`

The global approach pools all groups into a single dataset and fits one model. The group column is included as a predictor (typically dummy-encoded):

```python
from py_parsnip.models.rand_forest import rand_forest

wf_global = (
    workflow()
    .add_formula("sales ~ price + promo + store_id")
    .add_model(rand_forest())
)

global_fit = wf_global.fit_global(data, group_col="store_id", verbose=True)
```

The signature:

```python
Workflow.fit_global(
    data: pd.DataFrame,
    group_col: str,
    verbose: bool = False,
) -> WorkflowFit
```

The returned `WorkflowFit` is a standard fitted workflow. You can call `predict()`, `evaluate()`, and `extract_outputs()` as usual. The group column simply becomes another feature in the model matrix.

### When Global Beats Nested

Global modeling shines when individual groups have sparse data. If Store C only has 12 observations, a per-group linear regression with 3 predictors leaves just 9 degrees of freedom --- dangerously few. A global model trained on all 36 observations is far more stable.

Tree-based models (random forests, gradient boosting) are particularly effective in the global setting because they can learn group-specific patterns through interaction effects without explicit specification.

![Nested vs Global Fit: Four stores shown in a faceted layout. The green solid line (nested) fits each store independently, capturing group-specific slopes. The orange dashed line (global) uses a single shared slope for all stores. Stores with distinct price sensitivity (e.g., Store C with a steep slope) benefit from nested modeling, while the global model compromises toward the average effect.](../images/ch24_nested_vs_global.png)

## Panel Regression with `panel_reg()`

The `panel_reg()` model specification creates a linear mixed-effects model, the classic statistical approach to panel data. It estimates fixed effects (shared coefficients) and random effects (group-specific deviations):

```python
from py_parsnip.models.panel_reg import panel_reg

spec = panel_reg(random_effects="intercept")
```

The full signature:

```python
panel_reg(
    random_effects: Optional[str] = "intercept",
    penalty: Optional[float] = None,
    intercept: bool = True,
    engine: str = "statsmodels",
) -> ModelSpec
```

**Effect types:**

- `random_effects="intercept"` (default): Each group has its own baseline level. The slopes (coefficients for price, promo) are shared across groups. This is the most common specification.
- `random_effects="slope"`: Each group has its own slope for a specified variable. Requires setting `slope_var` via `set_args()`.
- `random_effects="both"`: Each group has its own intercept and its own slope for the specified variable.
- `random_effects=None`: No random effects. Equivalent to `linear_reg()` with group dummies.

### Random Intercepts

The simplest and most common panel model. Each store has its own average sales level, but the effect of price and promotions is assumed identical across stores:

```python
spec = panel_reg(random_effects="intercept")

wf = (
    workflow()
    .add_formula("sales ~ price + promo")
    .add_model(spec)
)

fit = wf.fit_global(data, group_col="store_id")
outputs, coefficients, stats = fit.extract_outputs()
```

The `stats` DataFrame includes an **ICC** (Intraclass Correlation Coefficient) indicating what fraction of the variance is attributable to between-group differences.

### Random Slopes

When the effect of a variable differs by group --- for instance, if promotions boost sales more in some stores than others --- you need random slopes:

```python
spec = panel_reg(random_effects="both")
spec = spec.set_args(slope_var="promo")

wf = (
    workflow()
    .add_formula("sales ~ price + promo")
    .add_model(spec)
)

fit = wf.fit_global(data, group_col="store_id")
```

> **py-tidymodels Extra:** The `panel_reg()` model has no equivalent in R's parsnip. R users would typically use the `lme4` package directly. py-tidymodels wraps statsmodels' `MixedLM` behind the standard `ModelSpec` interface, so panel regression fits seamlessly into workflows and workflowsets.

## The `NestedWorkflowFit` Class

When you call `fit_nested()`, the return value is a `NestedWorkflowFit` object. It provides a unified interface for working with multiple per-group models.

### Key Attributes

- `group_col`: The name of the grouping column
- `group_fits`: A dictionary mapping each group value to its `WorkflowFit`
- `group_recipes`: A dictionary of per-group fitted recipes (only when `per_group_prep=True`)
- `group_train_data`: Per-group training data (used internally for date extraction)

### Predictions

The `predict()` method automatically routes each row to the appropriate group model:

```python
predictions = nested_fit.predict(test_data)
```

The returned DataFrame includes the group column and a `.pred` column. If the test data contains groups not seen during training, a `ValueError` is raised.

### Evaluation

The `evaluate()` method computes metrics per group:

```python
eval_results = nested_fit.evaluate(test_data)
```

This returns a DataFrame with metrics for each group, allowing you to identify which groups are well-modeled and which need attention.

### Extracting Outputs

The `extract_outputs()` method follows the standard three-DataFrame pattern, with an added group column:

```python
outputs, coefficients, stats = nested_fit.extract_outputs()
```

- **outputs**: Observation-level data with columns including `group`, `actuals`, `forecast`, `residuals`, and `split`
- **coefficients**: Model parameters with a `group` column, enabling cross-group coefficient comparison
- **stats**: Model-level metrics (RMSE, MAE, R-squared) with a `group` column

![Per-Group Coefficients: A forest plot showing the price coefficient estimated separately for each store, with 95% confidence intervals. Stores show meaningfully different price sensitivities (ranging from -3.1 to -1.5). The black diamond at the bottom shows the global pooled estimate (-2.2) with a much tighter confidence interval, illustrating the bias-variance tradeoff between nested and global approaches.](../images/ch24_group_coefficients.png)

### Feature Comparison

The `get_feature_comparison()` method ranks features across groups:

```python
feature_comp = nested_fit.get_feature_comparison()
```

This returns a DataFrame showing each feature's importance or coefficient across all groups, making it easy to spot which predictors matter universally and which are group-specific.

### Forecasting

For time series workflows, the `forecast()` method generates h-step-ahead predictions per group:

```python
forecasts = nested_fit.forecast(horizon=12)
```

### Conformal Prediction

Distribution-free prediction intervals per group:

```python
intervals = nested_fit.conformal_predict(test_data, alpha=0.05, method="auto")
```

### SHAP Explanations

Per-group model interpretability:

```python
shap_results = nested_fit.explain(test_data)
```

This computes SHAP values independently for each group's model, returning a combined DataFrame with the group column.

### Hierarchical Reconciliation

When groups form a hierarchy (e.g., stores within regions within countries), forecasts can be reconciled for coherence:

```python
from py_reconcile.methods import BottomUp

reconciled = nested_fit.reconcile(method=BottomUp())
```

## WorkflowSet for Multi-Model Panel Comparison

The `WorkflowSet` class supports nested and global fitting across multiple model specifications, enabling systematic comparison:

```python
from py_workflowsets.workflowset import WorkflowSet
from py_parsnip.models.boost_tree import boost_tree

formulas = ["sales ~ price + promo"]
models = [linear_reg(), rand_forest(), boost_tree()]

wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Nested: separate model per group for each model type
nested_results = wf_set.fit_nested(
    data,
    group_col="store_id",
    min_group_size=12,
    n_jobs=-1
)

# Compare across models (rank_results scores the test split, so evaluate first)
nested_results = nested_results.evaluate(test_data)
metrics = nested_results.collect_metrics()
ranked = nested_results.rank_results("rmse")
```

For cross-validated evaluation of nested models, build one `time_series_cv` per group and pass them as a dict. `fit_nested_resamples` takes `resamples={group: splits}`; handing it a single `time_series_cv` object built on the stacked panel fails, because stacked rows repeat each date and `time_series_cv` requires ascending dates (`ValueError: Date column 'date' is not sorted in ascending order`). `train` here is the 144-row training frame (3 stores, 48 months each) built in the practical example below, and `wf_set` is the set from the previous snippet:

```python
from py_rsample import time_series_cv
from py_yardstick import metric_set, rmse

resamples = {
    store: time_series_cv(g, date_column="date", initial="24 months",
                          assess="6 months", skip="6 months", cumulative=True)
    for store, g in train.groupby("store_id")
}

nested_cv_results = wf_set.fit_nested_resamples(
    resamples, group_col="store_id", metrics=metric_set(rmse)
)
print(nested_cv_results.collect_metrics()[["wflow_id", "group", "metric", "mean", "std", "n"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">             wflow_id group metric      mean       std  n
0   prep_1_linear_reg     A   rmse  5.001024  2.095301  2
1   prep_1_linear_reg     B   rmse  6.168085  1.748652  2
2   prep_1_linear_reg     C   rmse  6.984148  3.000427  2
3  prep_1_rand_forest     A   rmse  5.566562  1.397641  2
4  prep_1_rand_forest     B   rmse  6.792485  2.449581  2
5  prep_1_rand_forest     C   rmse  8.002749  2.825000  2</div>

Two folds per group is all 48 months allow with these settings, so `std` is a spread over two numbers. Use more history or a smaller `initial` before reading anything into it.

> **py-tidymodels Extra:** Both `Workflow.fit_nested()` and `WorkflowSet.fit_nested()` default to `per_group_prep=True` (each group gets its own recipe fit). Pass `per_group_prep=False` explicitly to prep once globally for speed on many-group runs. Set this parameter explicitly when the difference matters for your use case.

## Practical Example: Multi-Store Sales Forecasting

Here is a complete workflow for panel forecasting, from data preparation through model comparison. The panel is seeded synthetic data: three stores with 60 months each, where each store has its own price sensitivity and promotion lift. The last 12 months are held out.

```python
import numpy as np
import pandas as pd
from py_workflows.workflow import workflow
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
from py_parsnip import linear_reg, rand_forest, boost_tree

# --- 1. A seeded panel: 3 stores, 60 months, store-specific price sensitivity ---
rng = np.random.default_rng(42)
frames = []
for store, base, slope, lift in [("A", 200, -3.0, 25), ("B", 120, -1.5, 10), ("C", 300, -5.0, 40)]:
    price = rng.uniform(8, 14, 60)
    promo = rng.integers(0, 2, 60)
    sales = base + slope * price + lift * promo + rng.normal(0, 6, 60)
    frames.append(pd.DataFrame({
        "date": pd.date_range("2019-01-01", periods=60, freq="MS"),
        "store_id": store, "price": price, "promo": promo, "sales": sales,
    }))
data = pd.concat(frames, ignore_index=True)
train = data[data["date"] < "2023-01-01"]
test = data[data["date"] >= "2023-01-01"]
print(len(train), len(test))

# --- 2. One recipe, one model per store ---
rec = recipe(train, "sales ~ price + promo").step_normalize(all_numeric_predictors())
wf = workflow().add_recipe(rec).add_model(linear_reg())
nested_fit = wf.fit_nested(train, group_col="store_id", min_group_size=12)

# --- 3. Score on the held-out year and compare per-group results ---
nested_fit = nested_fit.evaluate(test)
outputs, coefficients, stats = nested_fit.extract_outputs()
print(stats[stats["metric"] == "rmse"][["group", "split", "value"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">144 36
group split     value
    A train  5.139822
    A  test  8.505974
    B train  6.204693
    B  test  6.025836
    C train  5.713255
    C  test  4.648823</div>

Store A's test RMSE (8.5) is well above its training RMSE (5.1), which is what a single 12-month holdout of 12 noisy points can do; stores B and C score about the same on both splits. Read per-group scores as one draw each, not as a ranking of the stores.

```python
# Per-group coefficients for price (predictors were standardised by the recipe)
price_coefs = coefficients[coefficients["variable"] == "price"]
print(price_coefs[["group", "coefficient"]].round(2).to_string(index=False))

# --- 4. Feature comparison across groups ---
print(nested_fit.get_feature_comparison())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">group  coefficient
    A        -4.65
    B        -3.44
    C        -7.35
   price  promo
A   True   True
B   True   True
C   True   True</div>

The price coefficients differ by store, as they were built to (the recipe standardises the predictors, so the numbers are per standard deviation of price, not per currency unit). `get_feature_comparison()` returns a boolean table of which features each group's recipe produced; with no selection step in the recipe every group keeps both.

```python
from py_workflowsets.workflowset import WorkflowSet

# --- 5. Multi-model comparison via WorkflowSet ---
models = [linear_reg(), rand_forest(trees=100), boost_tree()]
wf_set = WorkflowSet.from_cross(preproc=["sales ~ price + promo"], models=models)
nested_results = wf_set.fit_nested(train, group_col="store_id", min_group_size=12)
nested_results = nested_results.evaluate(test)
ranked = nested_results.rank_results("rmse")
print(ranked[["rank", "wflow_id", "mean", "std", "n"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">rank           wflow_id      mean  std  n
   1 prep_1_rand_forest   6.12958 1.43  3
   2  prep_1_linear_reg  6.393545 1.95  3
   3  prep_1_boost_tree  7.882192 2.47  3</div>

`rank_results()` defaults to `split="test"`, so it needs `evaluate(test)` to have run first; on an un-evaluated result it raises `ValueError: No data found for metric 'rmse' and split 'test'`. The `mean` and `std` columns are the test RMSE averaged over the three groups. With three groups and 12 test rows each, the gap between the forest and the linear model is smaller than the spread (`std`), so do not treat that ordering as settled.

## Per-group ensembles with `NestedEnsemble`

Two `fit_nested()` results on the same group column can be combined group by group. `py_stacks.NestedEnsemble(models, type="average", ...)` is the Python counterpart of modeltime.ensemble `ensemble_nested_average()` and `ensemble_nested_weighted()`. `models` is a dict `{name: NestedWorkflowFit}`, and all members must share `group_col`.

- `type="average"` combines the members in each group with `average="mean"` (or `"median"`). `group_weights={group: {member: weight}}` overrides the equal weights for named groups.
- `type="weighted"` ranks members within each group by `metric` (`"rmse"` by default) on `test_data`, and gives the top `model_id_sel` ranks the scaled `loadings`. Lower ranks get weight 0.

Methods used below: `get_model_weights()`, `predict(new_data, keep_submodels=False)` and `accuracy(data=None, keep_submodels=True)`.

The panel is daily gas demand for Germany, Italy, the Netherlands and Spain from `_md/__data/european_gas_demand_weather_data.csv`. 2019-2021 train the members, 2022 ranks them, and 2023 scores the result. Ranking and scoring on the same rows would grade the weighted ensemble on the data that picked it.

```python
import warnings
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_stacks import NestedEnsemble
from py_workflows import workflow
warnings.filterwarnings("ignore", category=UserWarning)

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
panel = gas[gas["country"].isin(["Germany", "Italy", "Netherlands", "Spain"])
            & (gas["date"] >= "2019-01-01")].reset_index(drop=True)
train = panel[panel["date"] < "2022-01-01"]
valid = panel[(panel["date"] >= "2022-01-01") & (panel["date"] < "2023-01-01")]
test = panel[panel["date"] >= "2023-01-01"]
print(len(train), len(valid), len(test))

formula = "gas_demand ~ temperature + wind_speed"
lin = workflow().add_formula(formula).add_model(linear_reg()).fit_nested(train, group_col="country")
rf = (workflow().add_formula(formula)
      .add_model(rand_forest(trees=300, min_n=10).set_mode("regression"))
      .fit_nested(train, group_col="country"))

avg = NestedEnsemble({"lin": lin, "rf": rf}, type="average")
wtd = NestedEnsemble({"lin": lin, "rf": rf}, type="weighted", test_data=valid,
                     metric="rmse", model_id_sel=1)
print(wtd.get_model_weights().round(1).to_string(index=False))
```

```text
4384 1460 1464
    country model  rank    rmse  weight
    Germany   lin   1.0 13596.4     1.0
    Germany    rf   2.0 13900.3     0.0
      Italy   lin   2.0 12982.4     0.0
      Italy    rf   1.0 12772.2     1.0
Netherlands   lin   1.0  6494.9     1.0
Netherlands    rf   2.0  6792.6     0.0
      Spain   lin   1.0 12747.7     1.0
      Spain    rf   2.0 13280.9     0.0
```

With `model_id_sel=1` the weighted ensemble keeps one member per group. On 2022 the linear model wins in three countries and the forest in Italy, by about 210 on an RMSE near 13,000.

Score both ensembles and both members on 2023:

```python
pred = wtd.predict(test, keep_submodels=True)
print(pred.shape, list(pred.columns))
acc = wtd.accuracy(test)
acc_avg = avg.accuracy(test, keep_submodels=False).assign(model="average")
tab = pd.concat([acc, acc_avg]).pivot(index="country", columns="model", values="rmse")
print(tab[["lin", "rf", "average", "ensemble"]].round(0).to_string())
print(tab[["lin", "rf", "average", "ensemble"]].mean().round(0).to_string())
```

```text
(1464, 5) ['country', 'date', '.pred', '.pred_lin', '.pred_rf']
model            lin       rf  average  ensemble
country                                         
Germany      13464.0  13941.0  13512.0   13464.0
Italy        12802.0  13494.0  12970.0   13494.0
Netherlands   6522.0   6703.0   6495.0    6522.0
Spain        13488.0  14237.0  13620.0   13488.0
model
lin         11569.0
rf          12094.0
average     11649.0
ensemble    11742.0
```

`ensemble` is the weighted one. It equals the linear model in three countries and the forest in Italy, where the forest then lost by about 700 in 2023. Averaged over the four countries the linear model alone is best (11,569), the equal-weight average is second (11,649) and the weighted pick is third (11,742).

A one-year ranking window was not enough to separate two models that close. Before you trust per-group weights, check that the winning margin on the ranking window is larger than the year-to-year change in that margin. When it isn't, the equal average or the simpler member is the safer choice.

> **Note:** `NestedEnsemble` also has `predict(type="pred_int", alpha=)` (a per-group split-conformal band from `calibrate()` residuals, else `test_data`), `calibrate()`, `refit()`, `select_models()` and `forecast()`. When `test_data` is omitted, rows stored by the members' `evaluate()` calls are used if every member was evaluated.

## Summary

Panel data is ubiquitous in practice, and py-tidymodels provides three complementary approaches for handling it:

1. **`fit_nested()`** fits independent models per group, ideal when groups have distinct patterns and sufficient data
2. **`fit_global()`** fits a single pooled model, ideal when data is sparse or groups share common dynamics
3. **`panel_reg()`** fits a mixed-effects model that balances shared and group-specific estimation

The `NestedWorkflowFit` class provides a unified interface for prediction, evaluation, interpretation, and forecasting across groups. Combined with parallel processing (`n_jobs=-1`) and `WorkflowSet`, you can efficiently compare modeling strategies across hundreds of groups and multiple model types.

## Exercises

1. **Nested vs. Global**: Using a dataset with at least 3 groups, fit both a nested workflow (`fit_nested`) and a global workflow (`fit_global`) with the same model specification. Compare RMSE per group. Under what conditions does the nested approach outperform the global approach?

2. **Per-Group Preprocessing**: Create a recipe with `step_normalize()` and `step_pca(num_comp=3)`. Fit nested models with `per_group_prep=True` and `per_group_prep=False`. Extract the PCA loadings from each group's recipe. How do they differ?

3. **Panel Regression Effects**: Fit three `panel_reg()` models: one with `random_effects="intercept"`, one with `random_effects="slope"` (using `set_args(slope_var="price")`), and one with `random_effects="both"`. Compare the ICC and model-level statistics from `extract_outputs()`.

4. **Scaling with Parallel Processing**: Generate a synthetic panel dataset with 50 groups and 1,000 observations per group. Time `fit_nested()` with `n_jobs=1` and `n_jobs=-1`. What speedup do you observe?

5. **WorkflowSet Comparison**: Use `WorkflowSet.from_cross()` to compare `linear_reg()`, `rand_forest()`, and `panel_reg()` on a panel dataset. Rank the results by RMSE. Which model type wins overall? Which wins for the largest group? The smallest?
