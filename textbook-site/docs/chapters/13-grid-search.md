# Chapter 21: Grid Search

## Learning Objectives

- Use `tune_grid()` to search over a parameter grid via cross-validation
- Generate regular and random grids with `grid_regular()` and `grid_random()`
- Use `tune_random()` as a single-call convenience for random search
- Analyze tuning results with `show_best()`, `select_best()`, and `select_by_one_std_err()`
- Finalize a workflow by replacing `tune()` placeholders with the best parameters

## How Grid Search Works

Grid search is the simplest tuning strategy: define a set of parameter combinations, evaluate each on cross-validation folds, and pick the best. Its strength is exhaustiveness --- every candidate is tested. Its weakness is cost --- the number of evaluations grows exponentially with the number of parameters.

py-tidymodels implements grid search through the `tune_grid()` function.

```mermaid
graph LR
    G[Define Grid<br/>penalty × mixture] --> CV[Evaluate Each<br/>on CV Folds]
    CV --> AGG[Aggregate<br/>Mean ± SE]
    AGG --> BEST[Select Best<br/>Configuration]
    BEST --> REFIT[Refit on<br/>Full Training]
    style G fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style BEST fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

## Building a Tunable Workflow

Start by creating a workflow where tunable parameters use the `tune()` placeholder:

The snippets in this chapter run in order on one synthetic table: 300 rows, three predictors and `y = 1 + 2*x1 - x2 + 0.5*x3 + noise` (seed 42), with the first 240 rows as `train_data` and the last 60 as `test_data`. Replace `data` with your own frame to reuse them.

```python
import numpy as np
import pandas as pd

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
rng = np.random.default_rng(42)
n = 300
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 1.0 + 2.0 * data["x1"] - 1.0 * data["x2"] + 0.5 * data["x3"] + rng.normal(scale=0.5, size=n)
train_data, test_data = data.iloc[:240], data.iloc[240:]
```

```python
from py_tune.tune import tune
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
```

## Generating Parameter Grids

### Regular Grids

A regular grid evaluates evenly spaced values across each parameter's range:

```python
from py_tune.tune import grid_regular

param_info = {
    "penalty": {"range": (0.001, 1.0), "trans": "log"},
    "mixture": {"range": (0.0, 1.0)},
}

grid = grid_regular(param_info, levels=5)
print(grid)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     penalty  mixture     .config
0   0.001000     0.00  config_001
1   0.001000     0.25  config_002
2   0.001000     0.50  config_003
3   0.001000     0.75  config_004
4   0.001000     1.00  config_005
5   0.005623     0.00  config_006
6   0.005623     0.25  config_007
7   0.005623     0.50  config_008
8   0.005623     0.75  config_009
9   0.005623     1.00  config_010
10  0.031623     0.00  config_011
11  0.031623     0.25  config_012
12  0.031623     0.50  config_013
13  0.031623     0.75  config_014
14  0.031623     1.00  config_015
15  0.177828     0.00  config_016
16  0.177828     0.25  config_017
17  0.177828     0.50  config_018
18  0.177828     0.75  config_019
19  0.177828     1.00  config_020
20  1.000000     0.00  config_021
21  1.000000     0.25  config_022
22  1.000000     0.50  config_023
23  1.000000     0.75  config_024
24  1.000000     1.00  config_025</div>

With 2 parameters and 5 levels each, this produces 25 combinations (5 x 5). The `"trans": "log"` specification ensures penalty values are spaced evenly on the log scale (e.g., 0.001, 0.01, 0.1, ...) rather than the linear scale.

### Random Grids

A random grid samples combinations randomly from the parameter space:

```python
from py_tune.tune import grid_random

grid = grid_random(param_info, size=20, seed=42)
print(grid)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     penalty   mixture     .config
0   0.209830  0.758088  config_001
1   0.020732  0.354526  config_002
2   0.376525  0.970698  config_003
3   0.123624  0.893121  config_004
4   0.001917  0.778383  config_005
5   0.845020  0.194639  config_006
6   0.192052  0.466721  config_007
7   0.228136  0.043804  config_008
8   0.002423  0.154289  config_009
9   0.022447  0.683049  config_010
10  0.012954  0.744762  config_011
11  0.602969  0.967510  config_012
12  0.085427  0.325825  config_013
13  0.293958  0.370460  config_014
14  0.021392  0.469556  config_015
15  0.004805  0.189471  config_016
16  0.046106  0.129922  config_017
17  0.001554  0.475705  config_018
18  0.304014  0.226909  config_019
19  0.078522  0.669814  config_020</div>

Random grids are more efficient than regular grids in high dimensions. With 4 parameters and 5 levels, a regular grid has 625 combinations. A random grid of 50 points covers the space more uniformly than you might expect --- this is a consequence of the curse of dimensionality working in your favor.

![Regular vs Random Grid: Regular grid (left) shows 25 evenly spaced points in a 5x5 grid for penalty x mixture. Random grid (right) shows 20 randomly scattered points covering more of the parameter space per evaluation.](../images/ch13_grid_comparison.png)

![Grid search heatmap of RMSE across penalty and mixture values, with the best configuration circled and 1-SE region highlighted](../images/ch13_grid_heatmap.png)

## Running `tune_grid()`

The `tune_grid()` function evaluates each grid point across all CV folds:

```python
from py_tune.tune import tune_grid
from py_rsample.vfold_cv import vfold_cv
from py_yardstick.metrics import metric_set, rmse, mae

folds = vfold_cv(data, v=5)
my_metrics = metric_set(rmse, mae)

results = tune_grid(
    wf,
    resamples=folds,
    param_info=param_info,
    grid=5,               # 5 levels per parameter (regular grid)
    metrics=my_metrics,
    verbose=True,
)
```

The `grid` parameter accepts either:
- An **integer**: generates a regular grid with that many levels per parameter
- A **DataFrame**: uses the provided grid directly (from `grid_regular()` or `grid_random()`)

**Integer tunables.** A grid value for an integer parameter reaches the model as an `int`. Integral floats such as `1.0` become `1`, and numpy integers are converted too; non-integral values are passed unchanged. The cast applies to recipe fields whose name is in the integer set, so `step_pca(num_comp=tune())` is safe on a float grid. sklearn's PCA rejects `n_components=1.0`, which is the failure this prevents. Sources: `py_tune/tune.py` `INT_PARAMS` (line 91, `num_comp` at line 135), `_param_is_int`, `_coerce_integral`, and the recipe-field cast in `_update_workflow_params` (lines 1859-1863).

For parallel execution:

```python
results = tune_grid(
    wf,
    resamples=folds,
    param_info=param_info,
    grid=grid,           # pass a pre-built DataFrame
    metrics=my_metrics,
    n_jobs=-1,
    verbose=True,
)
```

## The `tune_random()` Convenience

For random search, `tune_random()` combines `grid_random()` and `tune_grid()` into a single call:

```python
from py_tune.tune import tune_random

results = tune_random(
    wf,
    resamples=folds,
    param_info=param_info,
    size=20,             # 20 random combinations
    metrics=my_metrics,
    seed=42,
    n_jobs=-1,
)
```

This is equivalent to generating a random grid and passing it to `tune_grid()`, but requires less code.

> **R Equivalent:** `tune_random()` mirrors the combination of `grid_latin_hypercube(size = 20)` piped into `tune_grid()` in R's tune package. py-tidymodels provides a single-call wrapper for convenience.

## Analyzing Results

### `show_best()`

View the top-performing configurations:

```python
best_configs = results.show_best("rmse", n=5, maximize=False)
print(best_configs)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      .config      mean   penalty   mixture
0  config_016  0.496340  0.004805  0.189471
1  config_009  0.496377  0.002423  0.154289
2  config_018  0.496427  0.001554  0.475705
3  config_005  0.496436  0.001917  0.778383
4  config_011  0.496665  0.012954  0.744762</div>

The `maximize` parameter is critical:
- `maximize=False` for error metrics (RMSE, MAE) --- lower is better
- `maximize=True` for performance metrics (R-squared) --- higher is better

The returned DataFrame includes the `.config` identifier, the mean metric value, and the parameter values for each configuration.

### `select_best()`

Extract the single best parameter set as a dictionary:

```python
best_params = results.select_best("rmse", maximize=False)
print(best_params)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'penalty': 0.00480525196915746, 'mixture': 0.1894713590842857}</div>

Note that `select_best()` returns a **dictionary**, not a DataFrame. This dictionary can be used directly to finalize a model specification.

### `select_by_one_std_err()`

The one-standard-error rule selects the simplest model within one standard error of the best. This is a more conservative selection strategy that guards against overfitting:

```python
conservative_params = results.select_by_one_std_err("rmse", maximize=False)
print(conservative_params)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'penalty': 0.0015540026974329244, 'mixture': 0.47570492622593374}</div>

The idea is that if a simpler model performs nearly as well (within the noise of the CV estimates), you should prefer it.

![Grid search results sorted by RMSE, with the best configuration highlighted in red, configurations within 1-SE in purple, and the threshold line shown](../images/ch13_best_config.png)

## Finalizing the Workflow

Once you have the best parameters, replace the `tune()` placeholders and refit on the full training data:

```python
best_params = results.select_best("rmse", maximize=False)

# Create a new spec with the best parameters
final_spec = linear_reg(
    penalty=best_params["penalty"],
    mixture=best_params["mixture"]
)

# Build and fit the final workflow
final_wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(final_spec)
final_fit = final_wf.fit(train_data).evaluate(test_data)

# Evaluate on held-out test set
outputs, coefficients, stats = final_fit.extract_outputs()
print(stats[stats["split"] == "test"][["metric", "value"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">       metric      value
8        rmse   0.571569
9         mae   0.461775
10       mape  81.594333
11      smape  41.407783
12  r_squared   0.938443
13        mda  89.830508</div>

## A Complete Grid Search Example

```python
import pandas as pd
from py_tune.tune import tune, tune_grid, grid_regular
from py_workflows.workflow import workflow
from py_parsnip.models.boost_tree import boost_tree
from py_rsample.vfold_cv import vfold_cv
from py_yardstick.metrics import metric_set, rmse, mae, r_squared

# --- 1. Tunable workflow ---
spec = boost_tree(
    trees=tune(),
    learn_rate=tune(),
    tree_depth=tune(),
)
wf = workflow().add_formula("y ~ .").add_model(spec)

# --- 2. Parameter space ---
param_info = {
    "trees": {"range": (50, 500), "type": "int"},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "tree_depth": {"range": (3, 10), "type": "int"},
}

# --- 3. Resamples and metrics ---
folds = vfold_cv(data, v=5)
my_metrics = metric_set(rmse, mae, r_squared)

# --- 4. Grid search ---
results = tune_grid(
    wf,
    resamples=folds,
    param_info=param_info,
    grid=5,
    metrics=my_metrics,
    n_jobs=-1,
    verbose=False,
)

# --- 5. Analyze results ---
print(results.show_best("rmse", n=5, maximize=False))

# --- 6. Select best and finalize ---
best = results.select_best("rmse", maximize=False)
final_spec = boost_tree(
    trees=best["trees"],
    learn_rate=best["learn_rate"],
    tree_depth=best["tree_depth"],
)
final_wf = workflow().add_formula("y ~ .").add_model(final_spec)
final_fit = final_wf.fit(train_data)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      .config      mean  trees  learn_rate  tree_depth
0  config_041  0.637348    162    0.072084           3
1  config_066  0.638820    275    0.072084           3
2  config_111  0.641397    500    0.017321           3
3  config_091  0.642425    388    0.072084           3
4  config_116  0.645906    500    0.072084           3</div>

## When Grid Search Falls Short

Grid search works well for 1-3 parameters with moderate ranges. It struggles when:

- **Many parameters**: 5 parameters with 5 levels each = 3,125 combinations, each evaluated across 5 CV folds = 15,625 model fits
- **Expensive models**: Deep learning or large gradient boosting ensembles can take minutes per fit
- **Continuous spaces**: A grid necessarily misses values between grid points

For these situations, the iterative search methods in Chapter 22 (Bayesian optimization, simulated annealing, racing) are more efficient.

## Finalize, list, and weight

`tunable` lists the arguments a spec, recipe, step, or workflow can tune (`name`, `call_info`, `source`, `component`, `component_id`). `finalize_model` returns a new spec with those arguments set from a dict or a one-row table. Recipe keys are ignored. `fit_best` is `select_best` → `finalize_workflow` → `fit` on the data the resamples were drawn from. It does not score an assessment split.

`add_resample_weights` attaches one non-negative weight per resample. The weights are normalized to sum to 1. Read them back with `extract_resample_weights`. The attribute on the rset is named `.resample_weights` (the leading dot is part of the name). See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import (
    add_resample_weights,
    extract_resample_weights,
    fit_best,
    finalize_model,
    tune,
    tunable,
    tune_grid,
)
from py_workflows import workflow

spec = linear_reg(penalty=tune(), mixture=0.0)
print(tunable(spec)["name"].tolist())
print(finalize_model(spec, {"penalty": 0.1}).args["penalty"])
frame = pd.DataFrame({"x": list(range(30)), "y": [float(i) for i in range(30)]})
folds = add_resample_weights(vfold_cv(frame, v=3, seed=1), [1.0, 2.0, 3.0])
print([round(weight, 4) for weight in extract_resample_weights(folds)])
results = tune_grid(
    workflow().add_formula("y ~ x").add_model(spec),
    resamples=folds,
    param_info={"penalty": {"range": (0.01, 1.0)}},
    grid=2,
)
print(fit_best(results, metric="rmse").fit.spec.args["penalty"])
```

`tunable` lists `penalty` and `mixture`. The finalized penalty is `0.1`. The normalized weights are `0.1667`, `0.3333`, `0.5`. `fit_best` returns a `WorkflowFit` whose penalty is `0.01`, the better end of that two-point grid on this line.

## Last fit

`last_fit(workflow, split)` fits on the analysis rows and scores only the assessment rows. `split` is one `RSplit` (`initial_split` / `initial_time_split`) or an `InitialValidationSplit`. A resampling object with more than one split is rejected.

On a three-way split, `add_validation_set=False` (the default) drops the validation rows before the fit. `add_validation_set=True` puts training and validation, in that order, into the analysis set and still scores only the test rows. A two-way split ignores the flag. `validation_set()` has already dropped the test rows, so it cannot be combined with `add_validation_set=True`.

<!-- wave-e-example -->
```python
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import initial_time_split, initial_validation_time_split
from py_tune import last_fit
from py_workflows import workflow

frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=20, freq="D"),
    "x": list(range(20)),
    "y": [2 * i + 1 for i in range(20)],
})
wf = workflow().add_formula("y ~ x").add_model(linear_reg())
done = last_fit(wf, initial_time_split(frame, prop=0.8, date_column="date"))
print(done.collect_metrics()["metric"].tolist(), done.analysis_n, done.assessment_n)
three = initial_validation_time_split(frame, prop=(0.5, 0.25), date_column="date")
print(last_fit(wf, three).analysis_n, last_fit(wf, three).assessment_n)
print(
    last_fit(wf, three, add_validation_set=True).analysis_n,
    last_fit(wf, three, add_validation_set=True).assessment_n,
)
```

The metric names are `rmse`, `mae`, `r_squared`. The two-way fit uses 16 analysis rows and 4 assessment rows. Dropping the validation rows uses 10 analysis rows and 5 test rows. Putting the validation rows back uses 15 analysis rows and the same 5 test rows. The three-way constructor is [Chapter 5](05-spending-our-data.md#three-way-splits).

## Summary

Grid search is the workhorse of hyperparameter tuning:

1. Mark parameters with `tune()` in the model specification
2. Define parameter ranges in a `param_info` dictionary
3. Generate grids with `grid_regular()` (exhaustive) or `grid_random()` (sampled)
4. Evaluate with `tune_grid()` or the convenience `tune_random()`
5. Analyze with `show_best(maximize=False)` for error metrics
6. Select with `select_best()` (returns a dict) or `select_by_one_std_err()` (conservative)
7. Finalize by creating a new spec with the best parameters and refitting

## Exercises

1. **Regular vs. Random**: For a `boost_tree` with 3 tunable parameters, compare a regular grid (`grid=5`, giving 125 combinations) against `tune_random(size=50)`. Does the random search find a configuration with lower RMSE than the regular grid, despite evaluating fewer candidates?

2. **One Standard Error Rule**: Run `tune_grid()` on a regularized `linear_reg(penalty=tune(), mixture=tune())`. Compare the parameters from `select_best()` and `select_by_one_std_err()`. Which selects a higher penalty (more regularization)?

3. **Grid Resolution**: Tune `rand_forest(trees=tune(), min_n=tune())` with grid levels of 3, 5, and 10. Plot the best RMSE against grid resolution. At what point does finer resolution stop helping?

4. **Log Scale Impact**: Tune `linear_reg(penalty=tune())` with `"trans": "log"` and without (default `"identity"`). Compare the grid points generated by `grid_regular(levels=5)` in each case. Why does log scale matter for regularization penalties?

5. **Metric Disagreement**: Tune a `boost_tree` and call `select_best()` with both `"rmse"` and `"mae"`. Do they select the same configuration? Why might they disagree?
