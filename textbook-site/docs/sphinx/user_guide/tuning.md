# Hyperparameter Tuning

This guide covers hyperparameter optimization including grid search, racing methods, simulated annealing, and Bayesian optimization.

## Available Methods

py-tidymodels provides 8 tuning methods:

1. **tune_grid()** - Exhaustive grid search
2. **fit_resamples()** - Evaluate without tuning
3. **tune_random()** - Random hyperparameter search (faster alternative to full grid)
4. **tune_race_anova()** - Statistical racing with ANOVA elimination (50-80% faster)
5. **tune_race_win_loss()** - Bradley-Terry racing model (robust to outliers)
6. **tune_sim_anneal()** - Simulated annealing optimization (continuous spaces)
7. **tune_bayes()** - Gaussian Process Bayesian optimization (expensive evaluations)

## Quick Start

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import finalize_workflow, grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, r_squared, rmse

rng = np.random.default_rng(0)
n = 36
frame = pd.DataFrame({
    "y": 5 + np.arange(n) * 0.1 + rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
train = frame.iloc[:28]
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
grid = grid_regular(
    {
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    },
    levels=2,
)
folds = vfold_cv(train, v=3)
results = tune_grid(
    wf,
    resamples=folds,
    grid=grid,
    metrics=metric_set(rmse, r_squared),
)
best = results.select_best("rmse", maximize=False)
print(best)
final_fit = finalize_workflow(wf, best).fit(train)
print(final_fit.extract_outputs()[2].query("metric == 'rmse'"))
```

## Random Search

`tune_random()` draws a random grid and evaluates it with `tune_grid()`. Each `param_info` entry needs a `range`. The workflow marks the same names with `tune()`.

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree
from py_rsample import vfold_cv
from py_tune import tune, tune_random
from py_workflows import workflow
from py_yardstick import metric_set, r_squared, rmse

rng = np.random.default_rng(1)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf = (
    workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(boost_tree(trees=tune(), min_n=tune(), learn_rate=tune()))
)
results = tune_random(
    workflow=wf,
    resamples=vfold_cv(frame, v=2),
    param_info={
        "trees": {"type": "int", "range": (8, 16)},
        "min_n": {"type": "int", "range": (2, 6)},
        "learn_rate": {"type": "float", "range": (0.05, 0.2)},
    },
    size=3,
    seed=1,
    metrics=metric_set(rmse, r_squared),
)
print(results.show_best(metric="rmse", n=3))
```

## Grid Types

### Regular Grid

```python
from py_tune import grid_regular

grid = grid_regular(
    {
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
        "tree_depth": {"range": (2, 4)},
    },
    levels=2,
)
print(grid)
print(len(grid))
```

### Random Grid

```python
from py_tune import grid_random

grid = grid_random(
    {
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
        "tree_depth": {"range": (2, 4)},
    },
    size=8,
    seed=123,
)
print(grid)
```

## Analyzing Results

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(2)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf = (
    workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(linear_reg(penalty=tune(), mixture=tune()))
)
grid = grid_regular(
    {
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    },
    levels=2,
)
results = tune_grid(
    wf,
    resamples=vfold_cv(frame, v=3),
    grid=grid,
    metrics=metric_set(rmse),
)
print(results.show_best("rmse", n=3, maximize=False))
best_params = results.select_best("rmse", maximize=False)
simple_params = results.select_by_one_std_err(
    "rmse",
    maximize=False,
    order_by="penalty",
    desc=True,
)
print(best_params)
print(simple_params)
```

## Time Series Tuning

`time_series_cv` takes `initial`, `assess`, and `slice_limit`. A string such as `"12 months"` is a period length. This run caps the design at two folds and tunes a linear penalty so the search stays small.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_tune import grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

rng = np.random.default_rng(3)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 30 + np.arange(n) * 0.3 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 5, n),
})
wf = workflow().add_formula("sales ~ price").add_model(linear_reg(penalty=tune()))
folds = time_series_cv(
    data,
    date_column="date",
    initial="12 months",
    assess="3 months",
    cumulative=True,
    slice_limit=2,
)
grid = grid_regular({"penalty": {"range": (0.01, 1.0), "trans": "log"}}, levels=2)
metrics = metric_set(rmse, mae)
results = tune_grid(wf, resamples=folds, grid=grid, metrics=metrics)
print(results.select_best("rmse", maximize=False))
```

## Advanced Tuning Methods

### Racing Methods

`control_race` randomizes fold order with `randomize=True`.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_race, grid_regular, tune, tune_race_anova, tune_race_win_loss
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(4)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf = (
    workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(linear_reg(penalty=tune(), mixture=tune()))
)
folds = vfold_cv(frame, v=4)
grid = grid_regular(
    {
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    },
    levels=2,
)
ctrl = control_race(burn_in=2, alpha=0.05, randomize=True)
anova = tune_race_anova(
    wf, resamples=folds, grid=grid, metrics=metric_set(rmse), control=ctrl
)
win_loss = tune_race_win_loss(
    wf, resamples=folds, grid=grid, metrics=metric_set(rmse), control=ctrl
)
print(anova.select_best("rmse", maximize=False))
print(win_loss.select_best("rmse", maximize=False))
```

### Simulated Annealing

`tune_sim_anneal` has no `iter` argument. The search length is `SimAnnealControl.max_iter`, and a restart is `restart_after`.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import SimAnnealControl, tune, tune_sim_anneal
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(5)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=tune()))
folds = vfold_cv(frame, v=2)
ctrl = SimAnnealControl(
    initial_temp=1.0,
    cooling_schedule="exponential",
    cooling_rate=0.95,
    max_iter=4,
    restart_after=2,
    no_improve=3,
)
results = tune_sim_anneal(
    wf,
    resamples=folds,
    param_info={"penalty": {"range": (0.01, 1.0), "trans": "log"}},
    metrics=metric_set(rmse),
    control=ctrl,
    seed=5,
)
print(results.select_best("rmse", maximize=False))
```

### Bayesian Optimization

`tune_bayes` has no `iter` argument. Put the search length on `BayesControl`. `BayesControl` has no `uncertain` argument; exploration is `kappa` (UCB) and `xi` (EI and PI).

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import BayesControl, tune, tune_bayes
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(6)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf = (
    workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(linear_reg(penalty=tune(), mixture=tune()))
)
ctrl = BayesControl(
    n_initial=2,
    n_iter=2,
    acquisition="ei",
    kappa=2.576,
    xi=0.01,
    no_improve=2,
)
results = tune_bayes(
    wf,
    resamples=vfold_cv(frame, v=3),
    param_info={
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    },
    metrics=metric_set(rmse),
    control=ctrl,
    seed=6,
)
print(results.select_best("rmse", maximize=False))
```

### Parallel Processing

`n_jobs=-1` uses every core. This example passes `n_jobs=1` so the fence stays on one worker.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_race, grid_regular, tune, tune_grid, tune_race_anova
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(7)
n = 36
frame = pd.DataFrame({
    "y": rng.normal(0, 1, n),
    "x1": rng.normal(0, 1, n),
    "x2": rng.normal(0, 1, n),
})
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=tune()))
folds = vfold_cv(frame, v=4)
grid = grid_regular({"penalty": {"range": (0.01, 1.0), "trans": "log"}}, levels=2)
metrics = metric_set(rmse)
print(tune_grid(wf, resamples=folds, grid=grid, metrics=metrics, n_jobs=1).select_best("rmse"))
print(
    tune_race_anova(
        wf,
        resamples=folds,
        grid=grid,
        metrics=metrics,
        n_jobs=1,
        control=control_race(burn_in=2, randomize=True),
    ).select_best("rmse")
)
```

## When to Use Which Method

| Method | Best For | Trade-offs |
| --- | --- | --- |
| tune_grid | Small grids, all combinations needed | Exhaustive, slowest |
| tune_random | Large grids, quick exploration | May miss the best config |
| tune_race_anova | Large grids, fast elimination | Early folds can drop a good config |
| tune_race_win_loss | Large grids, robust to outliers | More conservative than ANOVA |
| tune_sim_anneal | Continuous spaces, local search | Can stop in a local optimum |
| tune_bayes | Expensive evaluations, few iterations | Overhead on a tiny grid |

## Best Practices

1. Use `time_series_cv` for ordered data and `vfold_cv` for exchangeable rows
2. Put `"trans": "log"` on penalty-like ranges
3. Start with `levels=2` or `levels=3`, then refine around the best region
4. Read more than one metric before you keep a model
5. Score the chosen workflow on a holdout the resamples never used
6. Race a grid once it is larger than a few dozen configurations
7. Use Bayesian optimization when each fit is expensive
8. Pass `n_jobs=-1` when the resample itself is the slow part

## See Also

* [tune](../api/tune.md) - Complete API reference
* [time series](time_series.md) - Time series specific tuning
* [hyperparameter tuning](../examples/hyperparameter_tuning.md) - More examples
