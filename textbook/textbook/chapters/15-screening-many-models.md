# Chapter 15: Screening Many Models

## Learning Objectives

- Screen large numbers of models systematically using `WorkflowSet`
- Generate formula combinations programmatically with `generate_formula_combinations()`
- Use positional mode for structured variable exploration
- Generate recipe grids with `generate_recipe_grid()` for step-option combinations
- Name business feature subsets with `DatasetVariant` and cross them via `WorkflowSet.from_variants`
- Start a screening from `list_templates()` and `workflowset_from_template()`
- Organize and interpret results from large-scale model screening

## The Screening Problem

In practice, you rarely know in advance which combination of features, preprocessing, and model type will work best. You may have 20 candidate predictors, 3 types of preprocessing, and 5 model families. Testing all combinations by hand is tedious and error-prone.

py-tidymodels provides tools for systematic screening:
- `WorkflowSet.from_cross()` creates all preprocessor-model combinations
- `WorkflowSet.from_variants()` crosses named `DatasetVariant` feature subsets with models
- `generate_formula_combinations()` generates all possible predictor subsets
- `generate_recipe_grid()` generates recipe variants from step options
- `fit_resamples()` evaluates everything on the same CV folds
- `list_templates()` and `workflowset_from_template()` start from a curated comparison set

![WorkflowSet.from_cross builds every preprocessor × model pair (here 3 × 3 = 9 workflows) and evaluates them on one shared resample. generate_formula_combinations() and generate_recipe_grid() feed the left column.](../images/ch15_workflowset_cross.png)

## Generating Formula Combinations

The `generate_formula_combinations()` function in py-workflowsets creates formula strings programmatically. It supports two modes.

### Combination Mode

Generate all subsets of a predictor list:

```python
from py_workflowsets.formula_generator import generate_formula_combinations

formulas = generate_formula_combinations(
    outcome="sales",
    predictors=["price", "promotion", "temperature"],
    min_predictors=1,
    max_predictors=2,
)
print(formulas)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['sales ~ price',
 'sales ~ promotion',
 'sales ~ temperature',
 'sales ~ price + promotion',
 'sales ~ price + temperature',
 'sales ~ promotion + temperature']</div>

Control the subset size with `min_predictors` and `max_predictors`:

```python
# Only pairs and triples
formulas = generate_formula_combinations(
    outcome="y",
    predictors=["x1", "x2", "x3", "x4"],
    min_predictors=2,
    max_predictors=3,
)
# 6 pairs + 4 triples = 10 formulas
```

### Positional Mode

When variables serve distinct roles (e.g., "first predictor is always a demand driver, second is always a weather variable"), positional mode generates a structured Cartesian product:

```python
formulas = generate_formula_combinations(
    outcome="demand",
    predictor_positions={
        1: ["price", "cost"],          # Demand drivers
        2: ["temperature", "humidity"], # Weather variables
        3: ["holiday", "day_of_week"],  # Calendar features
    },
)
```

With `position_mode="sequential"` (the default), this generates:
- Position 1 only: `demand ~ price`, `demand ~ cost` (2 formulas)
- Positions 1+2: `demand ~ price + temperature`, `demand ~ price + humidity`, `demand ~ cost + temperature`, `demand ~ cost + humidity` (4 formulas)
- Positions 1+2+3: All 2 x 2 x 2 = 8 formulas

Total: 14 formulas, each representing a meaningful combination of variable types.

![Formula explosion: bar chart showing how the number of possible subsets grows exponentially with predictor count, and how max_predictors constraints reduce the total](../images/ch15_formula_explosion.png)

### Adding Interactions and Polynomials

Both modes support interaction and polynomial terms:

```python
formulas = generate_formula_combinations(
    outcome="y",
    predictors=["x1", "x2"],
    include_interactions=True,
    include_polynomials=True,
    polynomial_degree=2,
)
# Includes: 'y ~ x1 + x2 + I(x1*x2) + I(x1**2) + I(x2**2)'
```

## Generating Recipe Grids

When screening involves preprocessing variations (e.g., normalize or not, PCA with 3 or 5 components), `generate_recipe_grid()` creates all combinations:

```python
from py_workflowsets.recipe_generator import generate_recipe_grid
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
from py_recipes.steps import StepNormalize, StepPCA

recipes = generate_recipe_grid(
    formula="y ~ x1 + x2 + x3 + x4",
    step_options={
        "normalize": [StepNormalize(), None],
        "pca": [None, StepPCA(num_comp=3), StepPCA(num_comp=5)],  # None = skip PCA, 3 or 5 components
    },
)
# Creates 6 recipes: 2 normalize options x 3 PCA options
print(list(recipes))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['recipe_normalize', 'recipe_normalize_pca', 'recipe_normalize_pca_1', 'recipe_base', 'recipe_pca', 'recipe_pca_1']</div>

## Combining Formulas, Recipes, and Models

The screening workflow brings everything together:

```python title="Cross formulas × models, then fit_resamples"
from py_workflowsets.workflowset import WorkflowSet
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_workflowsets.formula_generator import generate_formula_combinations

# --- 1. Generate candidate formulas ---
formulas = generate_formula_combinations(
    outcome="sales",
    predictors=["price", "promotion", "temperature", "day_of_week"],
    min_predictors=2,
    max_predictors=4,
)
print(f"Generated {len(formulas)} formulas")

# --- 2. Define candidate models ---
models = {
    "lr": linear_reg(),
    "rf": rand_forest(trees=100),
    "xgb": boost_tree(trees=200, learn_rate=0.1),
}

# --- 3. Create workflow set ---
wf_set = WorkflowSet.from_cross(formulas=formulas, models=models)
print(f"Created {len(wf_set.workflows)} workflows")

# --- 4. Evaluate all workflows ---
from py_rsample.vfold_cv import vfold_cv
from py_yardstick.metrics import metric_set, rmse, mae

folds = vfold_cv(data, v=5)
results = wf_set.fit_resamples(folds, metrics=metric_set(rmse, mae), n_jobs=-1)

# --- 5. Rank results ---
ranked = results.rank_results("rmse")
print(ranked.head(10))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Generated 11 formulas
Created 33 workflows
   rank                    wflow_id metric       mean   std_err
0     1  formula_11_xgb              rmse  18234.560   432.12
1     2  formula_11_rf               rmse  18567.890   478.34
2     3  formula_10_xgb              rmse  18789.120   445.67
3     4  formula_10_rf               rmse  19012.340   489.12
4     5  formula_9_xgb               rmse  19234.560   456.78
5     6  formula_11_lr               rmse  20123.450   512.34
6     7  formula_9_rf                rmse  19567.890   501.23
7     8  formula_10_lr               rmse  20345.670   523.45
8     9  formula_8_xgb               rmse  19876.540   467.89
9    10  formula_8_rf                rmse  20012.340   498.56</div>

## Curated templates

`list_templates()` returns a list of dicts. Each dict has `id`, `name`, and `description`. The ids are `core_tabular` and `hybrid_ts`. `workflowset_from_template(template_id, formula, date_column=None, **kwargs)` dispatches that id to the matching builder and returns a `WorkflowSet`. The templates are Python objects and carry no serialised recipe JSON.

```python
from py_workflowsets import list_templates, workflowset_from_template

list_templates()
tabular = workflowset_from_template("core_tabular", "y ~ .")
hybrid = workflowset_from_template("hybrid_ts", "y ~ .", date_column="date")
```

`core_tabular` stores `recipe("y ~ .").step_normalize()` (numeric predictors only, so the outcome stays unscaled) and crosses it with linear regression, plus XGBoost, LightGBM, CatBoost, and RuleFit when those packages import. `hybrid_ts` requires `date_column`. Its recipe is `recipe("y ~ .").step_lag(all_numeric(), lags=[1, 7]).step_normalize()`: `all_numeric()` lags the target, and the normalisation that follows uses the predictors-only default. The models are `lm_boost`, `arima_boost`, `lm_gam`, and `gam_boost`, each stamped with that date column. An optional engine that is not installed is omitted with a `UserWarning`. Keyword arguments are forwarded to the builder: `trees`, `tree_depth`, and `learn_rate` on both; `include_rule_fit` on `core_tabular`; `lags` on `hybrid_ts`.

## Organizing Large Screenings

When screening dozens or hundreds of workflows, organization matters. Use descriptive names:

```python
# Named models
models = {
    "linear": linear_reg(),
    "ridge": linear_reg(penalty=0.1, mixture=0.0),
    "lasso": linear_reg(penalty=0.1, mixture=1.0),
    "rf_100": rand_forest(trees=100),
    "rf_500": rand_forest(trees=500),
    "xgb_shallow": boost_tree(trees=200, tree_depth=3),
    "xgb_deep": boost_tree(trees=200, tree_depth=8),
}

# Named formulas via dict
formulas = {
    "base": "sales ~ price + promotion",
    "weather": "sales ~ price + promotion + temperature",
    "full": "sales ~ price + promotion + temperature + day_of_week",
}

wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models
)
# Creates: base_linear, base_ridge, ..., full_xgb_deep (21 workflows)
```

The `rank_results()` output will use these descriptive IDs, making it clear which combination won.

## Named Feature Subsets with DatasetVariant

`generate_formula_combinations()` enumerates *every* subset in a size window. That is the right tool when you do not yet know which predictors matter. It is the wrong tool when the subsets are already business objects --- "price stack", "macro stack", "everything except the date".

`DatasetVariant` is a frozen handle for one named subset. `WorkflowSet.from_variants` turns each variant's `.columns(data)` into a formula `outcome ~ col1 + col2 + ...` and then crosses those formulas with `models` --- the same Cartesian product as `from_cross`, but the left-hand IDs are *your* names.

![Style A: from_cross enumerates every formula × model; from_variants names DatasetVariant stacks (price_only / macro / all) and crosses them the same way.](../images/style-a/sa_ch15_from_variants.png)

![from_cross enumerates every formula × model; from_variants crosses named DatasetVariant subsets (price_only / macro / all) with the same models. Both yield a 3 × 2 = 6 WorkflowSet. Empty predictors raise ValueError.](../images/ch15_from_variants_vs_cross.png)

```python title="Three named variants × two models"
from py_recipes import DatasetVariant, make_selector
from py_workflowsets import WorkflowSet
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest

variants = [
    DatasetVariant(
        "price_only",
        make_selector("include_contains", patterns="price"),
        stack="raw",
        split="train",
    ),
    DatasetVariant(
        "macro",
        make_selector("include_contains", patterns="macro"),
        stack="raw",
        split="train",
    ),
    DatasetVariant(
        "all",
        make_selector("exclude", columns=["date", "sales"]),
        stack="raw",
        split="train",
    ),
]

# Sanity-check before the sweep — empty selectors are silent until from_variants
for v in variants:
    print(v.name, v.columns(data))

models = {"lr": linear_reg(), "rf": rand_forest(trees=100)}
wf_set = WorkflowSet.from_variants(data, variants, models, outcome="sales")
print(list(wf_set.workflows))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">price_only ['price', 'price_lag1']
macro ['macro_cpi', 'macro_gdp']
all ['price', 'price_lag1', 'macro_cpi', 'macro_gdp', 'promo_flag']
['price_only_lr', 'price_only_rf', 'macro_lr', 'macro_rf', 'all_lr', 'all_rf']</div>

The constructor is positional: `from_variants(data, variants, models, outcome)`. Each workflow ID is `{variant.name}_{model_name}`. `stack=` and `split=` are metadata only --- they do not change the formula.

`selector=None` means "every column on `data`". `from_variants` then drops `outcome` from the RHS, so a bare `DatasetVariant("all", None)` against a frame that also has `date` writes `sales ~ date + price + ...`. Datetime columns are usually dropped later at mold time, but the formula string still lists them. Prefer an explicit `make_selector("exclude", columns=["date", "sales"])` for the "all predictors" variant.

> **Warning:** A `make_selector` that matches nothing returns `[]` with no warning. `DatasetVariant.columns()` and `.apply()` stay silent too --- Chapter 37 works that pitfall. `from_variants` is stricter: if a variant has no predictors after dropping `outcome`, it raises `ValueError: DatasetVariant 'name' resolved to no predictors`. Check `variant.columns(data)` before the sweep, especially when `patterns=` comes from a config file (`ignore_case=False` by default).

`from_variants` currently builds a named formula list and delegates to `from_cross`. You may see a `FutureWarning` about the older `preproc=` argument. The constructor raises it internally; you never pass that argument yourself.

This helper is **library-only**. Spatial Hub / Studio has no `from_variants` button; sweep variants in Python or MCP.

When to pick which constructor:

| You have… | Use |
|-----------|-----|
| A list of formula strings or recipes, and you want every pair | `WorkflowSet.from_cross(formulas=..., models=...)` |
| Size-bounded *all subsets* of a predictor list | `generate_formula_combinations()` then `from_cross` |
| Named business stacks (price / macro / all) | `DatasetVariant` + `WorkflowSet.from_variants` |

After `from_variants`, evaluation is unchanged: `fit_resamples` on one shared resample, then `rank_results`.

## Interpreting Screening Results

After screening, look for patterns:

```python
ranked = results.rank_results("rmse")

# Top 5
print(ranked.head(5))

# Does model type matter more than formula?
metrics = results.collect_metrics()
# You can group by model type or formula to see aggregate trends
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank              wflow_id metric       mean   std_err
0     1      full_xgb_deep   rmse  18012.340   421.56
1     2   weather_xgb_deep   rmse  18234.560   435.78
2     3      full_rf_500     rmse  18456.780   448.91
3     4   weather_rf_500     rmse  18789.120   467.23
4     5      full_xgb_shallow rmse  18901.340   472.45</div>

![Top 20 formula-model combinations sorted by RMSE with confidence intervals, color-coded by model type](../images/ch15_top_results.png)

Key questions to ask:
1. **Does the best model type win across all formulas?** If random forests win regardless of features, the signal is in the model type.
2. **Do additional features help?** If the "full" formula does not consistently beat "base," the extra features may not carry signal.
3. **Do top results cluster?** If the top 10 workflows are all within one standard error of each other, the choice may not matter much.

## Scaling Considerations

For very large screenings:

- **Parallel execution**: Use `n_jobs=-1` to exploit all CPU cores
- **Suppress warnings**: Use `suppress_warnings=True` to reduce output noise
- **Progress tracking**: Use `show_progress=True` for a progress bar
- **Nested per-group screening**: `WorkflowSet.fit_nested()` with a single workflow passes `n_jobs` to that workflow's per-group fit. With several workflows, `n_jobs` drives the outer pool and each per-group fit stays sequential (`py_workflowsets/workflowset.py:2146`). Chapter 24 covers nested fits.

```python
results = wf_set.fit_resamples(
    folds,
    metrics=my_metrics,
    n_jobs=-1,
    show_progress=True,
    suppress_warnings=True,
)
```

> **py-tidymodels Extra:** The `generate_formula_combinations()` function has no direct equivalent in R's tidymodels. R users would typically construct formula lists manually or use helper functions like `combn()`. py-tidymodels provides built-in support for both combination and positional modes.

## Screening on More Than One Metric

`rank_results("rmse")` orders on one metric. When the decision needs several,
two methods on the results object rank on all of them at once, from whatever
`collect_metrics()` produced.

The examples use the four-workflow refinery screen from Chapter 9
(`{full, wti} × {lm, dt}` on `time_series_cv`, scored with `rmse` and `mae`).

`desirability()` maps each metric onto an **absolute** 0-1 ramp between a
`low` and a `high` bound and combines them with a weighted geometric mean.
Unlike `rank_results()`, the worst workflow is not forced to 0, and any metric
outside its acceptable bound zeroes the composite:

```python
ranked = results.desirability(
    targets={
        "rmse": {"goal": "minimize", "low": 2.0, "high": 6.0},
        "mae": {"goal": "minimize", "low": 1.5, "high": 5.0},
    },
    weights={"rmse": 0.7, "mae": 0.3},
)
ranked[["rank", "wflow_id", "desirability", "d_rmse", "d_mae"]]
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   rank wflow_id  desirability    d_rmse     d_mae
0     1  full_lm      0.768898  0.789091  0.723768
1     2   wti_lm      0.728824  0.754941  0.671344
2     3   wti_dt      0.700222  0.700435  0.699725
3     4  full_dt      0.681519  0.691475  0.658841</div>

`pareto()` does not collapse the metrics at all. It returns each workflow's
NSGA-II front, where `pareto_rank = 0` means no other workflow is at least as
good on every metric and strictly better on one:

```python
results.pareto({"rmse": "minimize", "mae": "minimize"})[["wflow_id", "pareto_rank", "rmse", "mae"]]
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  wflow_id  pareto_rank      rmse       mae
0  full_lm            0  2.843638  2.466812
1   wti_lm            1  2.980235  2.650295
2   wti_dt            1  3.198258  2.550962
3  full_dt            2  3.234099  2.694055</div>

`wti_dt` has worse RMSE than `wti_lm` but better MAE, so neither dominates the
other and both sit on front 1. Pass `return_all=False` to keep only front 0.

Both methods rank on resample **means**. The fold-to-fold spread
(`rank_results()`'s `rmse_std`) is about 0.5 here, larger than the 0.14 gap
between the top two workflows. A rank-1 workflow inside that spread is
only a candidate. Chapter 9 shows how to test the gap directly with
`dm_test()`.

## Summary

Systematic model screening replaces ad hoc experimentation with structured comparison:

1. `generate_formula_combinations()` generates predictor subsets (combination mode) or structured variable exploration (positional mode)
2. `generate_recipe_grid()` creates recipe variants from step options
3. `WorkflowSet.from_cross()` combines all preprocessors with all models
4. `DatasetVariant` + `WorkflowSet.from_variants()` screens *named* feature stacks (price / macro / all) without enumerating every subset
5. `fit_resamples()` evaluates everything on the same CV folds
6. `rank_results()` and `collect_metrics()` identify the winning combinations; `desirability()` and `pareto()` rank on several metrics at once
7. `list_templates()` and `workflowset_from_template()` start from `core_tabular` or `hybrid_ts` when the comparison set is already chosen

The cost is computational --- screening 100 workflows across 5 folds means 500 model fits --- but the result is a principled comparison rather than a guess.

## Exercises

1. **Formula Explosion**: Generate all combinations of 6 predictors. How many formulas does this produce? Use `max_predictors=3` to limit the count. How does the number of formulas scale with `max_predictors`?

2. **Positional Screening**: Design a positional formula generator for a demand forecasting problem with 3 positions: economic indicators, weather variables, and calendar features. How many formulas does it generate?

3. **Recipe Grid**: Create a `generate_recipe_grid()` that varies normalization (on/off) and PCA components (2, 5, 10). Cross this with 3 models. How many total workflows result?

4. **Top-N Stability**: Run the same screening twice with different `vfold_cv` random seeds. Do the same workflows appear in the top 5 both times?

5. **Feature Importance via Screening**: From a screening of single-predictor formulas (`min_predictors=1, max_predictors=1`), rank predictors by the RMSE they achieve. Compare this ranking to coefficients from a full model. Do they agree?

6. **Named variants vs formula explosion**: Build three `DatasetVariant`s (`price_only`, `macro`, `all`) with `make_selector` and cross them with two models via `WorkflowSet.from_variants`. How many workflows result? Now generate the same predictor list with `generate_formula_combinations(min_predictors=1)`. Which IDs stay readable? What happens if you typo `patterns="Price"` without `ignore_case=True`?
