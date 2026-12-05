# Chapter 19: Comparing Models with Resampling

## Learning Objectives

- Understand why comparing models on resampled data is more reliable than a single train/test split
- Create a `WorkflowSet` from combinations of preprocessors and models using `from_cross()`
- Evaluate all workflows across resampled folds with `fit_resamples()`
- Aggregate and compare results with `collect_metrics()`, `rank_results()`, and `autoplot()`
- Interpret metric summaries to select the best modeling approach

## Why Compare on Resamples?

A single train/test split gives you one number per metric per model. That number has variance --- if you had drawn a slightly different split, the ranking might change. Cross-validation gives you multiple estimates, revealing not just which model is best on average but how stable that estimate is.

py-tidymodels makes this comparison systematic through the `WorkflowSet` class in py-workflowsets. A `WorkflowSet` pairs every preprocessor with every model, creating a full factorial design of modeling strategies. You then evaluate all of them on the same resampled folds, producing directly comparable results.

## Creating a WorkflowSet

The `WorkflowSet.from_cross()` class method creates all combinations of preprocessors and models:

The snippets in this chapter run in order on one synthetic table: 300 rows, three predictors and `y = 1 + 2*x1 - x2 + 0.5*x3 + noise` (seed 42). Replace `data` with your own frame to reuse them.

```python
import numpy as np
import pandas as pd

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
rng = np.random.default_rng(42)
n = 300
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 1.0 + 2.0 * data["x1"] - 1.0 * data["x2"] + 0.5 * data["x3"] + rng.normal(scale=0.5, size=n)
```

```python
from py_workflowsets.workflowset import WorkflowSet
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree

# Define formulas (preprocessors)
formulas = ["y ~ x1 + x2", "y ~ x1 + x2 + x3"]

# Define models
models = [linear_reg(), rand_forest(trees=100), boost_tree()]

# Create all combinations: 2 formulas x 3 models = 6 workflows
wf_set = WorkflowSet.from_cross(formulas=formulas, models=models)
```

This produces six workflows: each formula paired with each model. The `from_cross()` method accepts preprocessors in several formats:

```python
# List of formulas (generic IDs: formula_1, formula_2, ...)
wf_set = WorkflowSet.from_cross(formulas=["y ~ x1", "y ~ x1 + x2"], models=models)

# Dict of recipes (custom IDs from keys)
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

rec_norm = recipe(data, "y ~ x1 + x2").step_normalize(all_numeric_predictors())
rec_pca = recipe(data, "y ~ x1 + x2 + x3").step_pca(all_numeric_predictors(), num_comp=3)

wf_set = WorkflowSet.from_cross(
    recipes={"normalized": rec_norm, "pca": rec_pca},
    models={"lr": linear_reg(), "rf": rand_forest()}
)

# Mixed formulas and recipes
wf_set = WorkflowSet.from_cross(
    formulas=["y ~ x1 + x2"],
    recipes={"pca": rec_pca},
    models=models
)
```

```mermaid
graph TD
    subgraph "Preprocessors"
        P1[Basic Formula<br/>'y ~ .']
        P2[Recipe with<br/>Normalization]
    end
    subgraph "Models"
        M1[linear_reg]
        M2[boost_tree]
        M3[rand_forest]
    end
    subgraph "WorkflowSet (2×3 = 6)"
        W1[Basic + LR]
        W2[Basic + XGB]
        W3[Basic + RF]
        W4[Recipe + LR]
        W5[Recipe + XGB]
        W6[Recipe + RF]
    end
    P1 --> W1
    P1 --> W2
    P1 --> W3
    P2 --> W4
    P2 --> W5
    P2 --> W6
```

You can also use the legacy `preproc` parameter, which accepts lists, dicts, or lists of tuples:

```python
# Dict format for both preprocessors and models
wf_set = WorkflowSet.from_cross(
    preproc={"formula_basic": "y ~ x1 + x2", "recipe_pca": rec_pca},
    models={"lr": linear_reg(), "rf": rand_forest()}
)
# Creates: formula_basic_lr, formula_basic_rf, recipe_pca_lr, recipe_pca_rf
```

## Evaluating All Workflows

Once you have a `WorkflowSet`, evaluate every workflow on the same resampled folds:

```python
from py_rsample.vfold_cv import vfold_cv
from py_yardstick.metrics import metric_set, rmse, mae, r_squared

folds = vfold_cv(data, v=5)
my_metrics = metric_set(rmse, mae, r_squared)

results = wf_set.fit_resamples(folds, metrics=my_metrics)
```

The returned `WorkflowSetResults` object stores per-fold metrics for every workflow. For large comparisons, parallelize with `n_jobs`:

```python
results = wf_set.fit_resamples(
    folds,
    metrics=my_metrics,
    n_jobs=-1,
    verbose=True
)
```

> **R Equivalent:** This mirrors `workflow_map(wf_set, "fit_resamples", resamples = folds)` in R's workflowsets package. py-tidymodels has a direct equivalent too: `WorkflowSet.workflow_map(fn, resamples=..., metrics=..., grid=..., param_info=..., **kwargs)` dispatches by string name to any of `wf_set`'s 8 evaluation methods (`"fit_resamples"` plus the 7 `py_tune` tuning methods --- `"tune_grid"`, `"tune_bayes"`, `"tune_random"`, `"tune_race_anova"`, `"tune_race_win_loss"`, `"tune_sim_anneal"`, `"tune_genetic"`), so `wf_set.workflow_map("fit_resamples", resamples=folds)` and `wf_set.fit_resamples(folds)` produce numerically identical `WorkflowSetResults`. In practice, calling `fit_resamples()` (or `tune_grid()`, etc.) directly on `wf_set` is the more common and more Pythonic style in this codebase --- it reads clearly and gives you each method's real keyword-argument signature with autocomplete/type-checking, rather than a string-keyed dispatch. Reach for `workflow_map()` instead when the *method name itself* is a variable at runtime --- e.g. an agentic search loop or a CLI/config-driven pipeline that picks `"tune_bayes"` vs `"tune_grid"` from a string parameter, mirroring how R users already call `workflow_map()`.

## Collecting and Comparing Metrics

### `collect_metrics()`

The `collect_metrics()` method aggregates per-fold results into mean and standard deviation:

```python
metrics_df = results.collect_metrics()
print(metrics_df)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">            wflow_id     metric      mean       std  n preprocessor        model
0   formula_basic_lr        mae  0.552199  0.065913  5      formula   linear_reg
1   formula_basic_lr  r_squared  0.899441  0.024702  5      formula   linear_reg
2   formula_basic_lr       rmse  0.705379  0.094875  5      formula   linear_reg
3   formula_basic_rf        mae  0.675568  0.040594  5      formula  rand_forest
4   formula_basic_rf  r_squared  0.849915  0.022223  5      formula  rand_forest
5   formula_basic_rf       rmse  0.864037  0.043623  5      formula  rand_forest
6      recipe_pca_lr        mae  0.390841  0.032324  5       recipe   linear_reg
7      recipe_pca_lr  r_squared  0.949435  0.008506  5       recipe   linear_reg
8      recipe_pca_lr       rmse  0.500959  0.031920  5       recipe   linear_reg
9      recipe_pca_rf        mae  0.672142  0.085572  5       recipe  rand_forest
10     recipe_pca_rf  r_squared  0.844587  0.030999  5       recipe  rand_forest
11     recipe_pca_rf       rmse  0.880579  0.115155  5       recipe  rand_forest</div>

The returned DataFrame has columns `wflow_id`, `metric`, `mean`, `std`, `n`, `preprocessor`, and `model` -- not `std_err` (there is no standard-error column; `std` is the raw standard deviation across folds). Each row is one workflow-metric combination, in long/tidy format. Notice that `preprocessor` here reads `recipe` for every row and never `basic`/`normalized`. It records the preprocessor *type* (`formula` vs. `recipe`), while the custom name you gave each preprocessor lives in `wflow_id` instead. Also notice `basic_lr` and `normalized_lr` (and the `_rf`/`_xgb` pairs) have identical metrics: `step_normalize()` rescales the predictors, but linear regression, random forests, and gradient boosting are all scale-invariant, so normalizing changed nothing for any of these three model types.

### `rank_results()`

To rank workflows by a specific metric:

```python
ranked = results.rank_results(metric="rmse")
print(ranked)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank          wflow_id preprocessor        model  mae_mean  r_squared_mean  rmse_mean  mae_n  r_squared_n  rmse_n   mae_std  \
2     1     recipe_pca_lr       recipe   linear_reg  0.390841        0.949435   0.500959    5.0          5.0     5.0  0.032324   
0     2  formula_basic_lr      formula   linear_reg  0.552199        0.899441   0.705379    5.0          5.0     5.0  0.065913   
1     3  formula_basic_rf      formula  rand_forest  0.675568        0.849915   0.864037    5.0          5.0     5.0  0.040594   
3     4     recipe_pca_rf       recipe  rand_forest  0.672142        0.844587   0.880579    5.0          5.0     5.0  0.085572   

   r_squared_std  rmse_std  
2       0.008506  0.031920  
0       0.024702  0.094875  
1       0.022223  0.043623  
3       0.030999  0.115155  </div>

![Horizontal bar chart of workflows ranked by RMSE with standard error bars, color-coded by model type](../images/ch11_rank_results.png)

This sorts all workflows from best to worst on the specified metric. For error metrics like RMSE, lower is better (the method handles directionality automatically).

Two things about the real return value are easy to get wrong:

- **The call must use the keyword `metric=`, not a bare positional string.** `results.rank_results("rmse")` binds that string to `rank_metric`, the method's *first* positional parameter -- a deprecated alias kept only for backward compatibility. It still returns the correct ranking, but it raises `DeprecationWarning: The 'rank_metric' parameter is deprecated. Use 'metric' instead.` on every call (verified by running it inside `warnings.catch_warnings(record=True)`). Always write `rank_results(metric="rmse")`.
- **The output is wide, not the long/tidy shape `collect_metrics()` returns.** As the example above shows, `rank_results()` gives one row *per workflow* (not per workflow-metric pair), with `preprocessor`/`model` columns and a `<metric>_mean` / `<metric>_n` / `<metric>_std` triplet for **every** metric in the `metric_set` you passed to `fit_resamples()` -- here `mae`, `r_squared`, and `rmse` all appear, sorted by `rmse_mean` because that's what was passed to `metric=`. There is no plain `metric`, `mean`, or `std_err` column, and asking for one (e.g. `ranked['std_err']`) raises a `KeyError`.

### `autoplot()`

For a visual comparison:

```python
fig = results.autoplot()
fig.show()
```

![Autoplot: Model performance comparison with 95% confidence intervals, showing workflows ranked by mean RMSE with error bars color-coded by model type](../images/ch11_code_autoplot.png)

The `autoplot()` method produces a Plotly figure showing metric values with confidence intervals for each workflow, making it easy to spot overlapping intervals (suggesting no meaningful difference) and clear winners.

![Heatmap of workflows by metrics (RMSE, MAE, R-squared) with color coding: green cells indicate better performance](../images/ch11_model_heatmap.png)

## A Complete Comparison Workflow

```python
import pandas as pd
from py_workflowsets.workflowset import WorkflowSet
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
from py_rsample.vfold_cv import vfold_cv
from py_yardstick.metrics import metric_set, rmse, mae, r_squared

# --- 1. Define preprocessors ---
rec_basic = recipe(data, "y ~ x1 + x2 + x3")
rec_norm = (
    recipe(data, "y ~ x1 + x2 + x3")
    .step_normalize(all_numeric_predictors())
)

# --- 2. Define models ---
models = {
    "lr": linear_reg(),
    "rf": rand_forest(trees=100),
    "xgb": boost_tree(trees=200, learn_rate=0.1),
}

# --- 3. Create workflow set ---
wf_set = WorkflowSet.from_cross(
    recipes={"basic": rec_basic, "normalized": rec_norm},
    models=models
)

# --- 4. Evaluate on 5-fold CV ---
folds = vfold_cv(data, v=5)
my_metrics = metric_set(rmse, mae, r_squared)

results = wf_set.fit_resamples(folds, metrics=my_metrics, n_jobs=-1)

# --- 5. Compare ---
ranked = results.rank_results(metric="rmse")
print(ranked)

# --- 6. Visualize ---
fig = results.autoplot()
fig.show()
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank        wflow_id preprocessor        model  mae_mean  r_squared_mean  rmse_mean  mae_n  r_squared_n  rmse_n   mae_std  \
0     1        basic_lr       recipe   linear_reg  0.386073        0.950095   0.494569    5.0          5.0     5.0  0.034462   
3     2   normalized_lr       recipe   linear_reg  0.386073        0.950095   0.494569    5.0          5.0     5.0  0.034462   
2     3       basic_xgb       recipe   boost_tree  0.565009        0.891220   0.735039    5.0          5.0     5.0  0.077791   
5     4  normalized_xgb       recipe   boost_tree  0.565009        0.891220   0.735039    5.0          5.0     5.0  0.077791   
1     5        basic_rf       recipe  rand_forest  0.675304        0.835659   0.904168    5.0          5.0     5.0  0.084946   
4     6   normalized_rf       recipe  rand_forest  0.675304        0.835659   0.904168    5.0          5.0     5.0  0.084946   

   r_squared_std  rmse_std  
0       0.009449  0.048769  
3       0.009449  0.048769  
2       0.014359  0.091097  
5       0.014359  0.091097  
1       0.017259  0.107078  
4       0.017259  0.107078  </div>

![Autoplot-style dot plot with 95% confidence intervals showing model performance; overlapping intervals indicate no significant difference](../images/ch11_autoplot.png)

## Interpreting Overlapping Confidence Intervals

When two workflows have overlapping standard error bars on `autoplot()`, it means the data cannot distinguish between them. In that case, prefer the simpler model:

- A linear regression with similar RMSE to a random forest is preferable --- it is faster, more interpretable, and less likely to overfit
- A formula-only workflow with similar performance to a recipe-based workflow suggests the extra preprocessing steps are not adding value

This principle of parsimony is central to responsible model selection.

> **py-tidymodels Extra:** Unlike R's tidymodels, where `workflow_map()` is the *only* way to evaluate a workflow set, py-tidymodels lets you call `fit_resamples()` (or any `tune_*()` method) directly on the `WorkflowSet` object --- `wf_set.workflow_map()` also exists (see [py_workflowsets in Chapter 157](37-submodule-deep-dives.md) for a worked example dispatching it by string), as a thin wrapper for the cases where you want to pick the method by name at runtime rather than call it by name in code. Either way you reach the same execution path, so the direct call and `workflow_map()` cost nothing extra. The parallel backend uses `loky` for true multiprocessing, providing 3-6x speedup on multi-core machines.

## Summary

The `WorkflowSet` class provides a systematic framework for model comparison:

1. `WorkflowSet.from_cross()` creates all preprocessor-model combinations
2. `fit_resamples()` evaluates every workflow on the same CV folds
3. `collect_metrics()` aggregates fold-level results into means and standard deviations (long/tidy format: one row per workflow-metric pair)
4. `rank_results(metric="...")` sorts workflows by a chosen metric, returning one row per workflow with `<metric>_mean`/`<metric>_n`/`<metric>_std` columns for every metric in the metric set
5. `autoplot()` visualizes the comparison with confidence intervals

This approach eliminates ad hoc model selection and ensures every candidate is evaluated on identical data splits.

## Exercises

1. **Three-Model Comparison**: Create a `WorkflowSet` with `linear_reg()`, `rand_forest()`, and `boost_tree()` using the same formula. Evaluate on 5-fold CV. Which model has the lowest mean RMSE? Do the confidence intervals overlap?

2. **Recipe Impact**: Compare a bare formula (`"y ~ x1 + x2 + x3"`) against a recipe with `step_normalize()` for the same model. Does normalization help? For which model types does it matter most?

3. **Custom Naming**: Create a `WorkflowSet` using the dict format for both preprocessors and models. Verify that the workflow IDs in `rank_results()` use your custom names.

4. **Parallel Speedup**: Time `fit_resamples()` with `n_jobs=1` and `n_jobs=-1` on a dataset with at least 1,000 rows and 5 workflows. What speedup do you observe?

5. **Metric Sensitivity**: Rank the same set of workflows by RMSE, MAE, and R-squared. Do the rankings agree? Under what conditions might they diverge?
