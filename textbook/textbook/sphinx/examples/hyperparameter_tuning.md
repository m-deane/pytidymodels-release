# Hyperparameter Tuning Examples

Small, runnable searches. Each block fits a penalised linear model on 40 rows.
Raise the grid, the fold count, and the iteration caps for a real problem.
[Chapter 94](../../chapters/94-tuning-controls-and-selection-steps.md) covers
selection rules. The quickstart
[Complete Tuning Reference](../../quickstart/COMPLETE_TUNING_REFERENCE.md)
is the longer catalogue.

## Grid Search

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import finalize_workflow, grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

rng = np.random.default_rng(0)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 40)})
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ x").add_model(spec)
grid = grid_regular(
    {
        "penalty": {"values": [0.01, 0.1]},
        "mixture": {"values": [0.0, 1.0]},
    }
)
folds = vfold_cv(train, v=2)
results = tune_grid(wf, folds, grid, metric_set(rmse, mae))
best = results.select_best("rmse")
final_fit = finalize_workflow(wf, best).fit(train)
print(best["penalty"], round(float(results.show_best("rmse", n=1)["mean"].iloc[0]), 4))
```

## Racing (ANOVA)

Racing drops poor configurations after a burn-in. `num_ties` is how many
near-ties to keep, not a count of eliminated rows. `TuneResults` has no
`num_eliminated` attribute; `show_best` is the ranking.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_race, grid_regular, tune, tune_race_anova
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 40)})
wf = (
    workflow()
    .add_formula("y ~ x")
    .add_model(linear_reg(penalty=tune(), mixture=tune()))
)
grid = grid_regular(
    {
        "penalty": {"values": [0.01, 0.1]},
        "mixture": {"values": [0.0, 1.0]},
    }
)
folds = vfold_cv(train, v=3)
results = tune_race_anova(
    wf,
    resamples=folds,
    grid=grid,
    metrics=metric_set(rmse),
    control=control_race(burn_in=2, num_ties=2, alpha=0.05),
)
print(results.select_best("rmse")["penalty"])
```

## Win/Loss Racing

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_race, grid_regular, tune, tune_race_win_loss
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(1)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 40)})
wf = (
    workflow()
    .add_formula("y ~ x")
    .add_model(linear_reg(penalty=tune(), mixture=tune()))
)
grid = grid_regular({"penalty": {"values": [0.01, 0.1]}, "mixture": {"values": [0.0]}})
results = tune_race_win_loss(
    wf,
    resamples=vfold_cv(train, v=4),
    grid=grid,
    metrics=metric_set(rmse),
    control=control_race(burn_in=2),
)
print(results.select_best("rmse")["penalty"])
```

## Simulated Annealing

`tune_sim_anneal` takes the iteration count on `control_sim_anneal(max_iter=)`,
not as `iter=`, and it requires `param_info`. `cooling_rate` is the cooling
multiplier. `restart_after` is the stall count that triggers a restart.
There is no `autoplot()` on the result; `show_best` is the table.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_sim_anneal, tune, tune_sim_anneal
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(2)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 40)})
wf = workflow().add_formula("y ~ x").add_model(linear_reg(penalty=tune(), mixture=0.0))
results = tune_sim_anneal(
    wf,
    resamples=vfold_cv(train, v=2),
    param_info={"penalty": {"range": (0.01, 1.0), "trans": "log"}},
    metrics=metric_set(rmse),
    control=control_sim_anneal(cooling_rate=0.5, restart_after=2, max_iter=2),
)
print(results.show_best("rmse", n=1)["mean"].iloc[0])
```

## Bayesian Optimization

`control_bayes` takes `n_iter`. `acquisition` is `"ei"`, `"pi"`, or `"ucb"`.
`tune_bayes` requires `param_info`. There is no `show_notes()` method.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_bayes, tune, tune_bayes
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(3)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 40)})
wf = (
    workflow()
    .add_formula("y ~ x")
    .add_model(linear_reg(penalty=tune(), mixture=0.0))
)
results = tune_bayes(
    wf,
    resamples=vfold_cv(train, v=2),
    param_info={"penalty": {"range": (0.01, 1.0), "trans": "log"}},
    metrics=metric_set(rmse),
    control=control_bayes(acquisition="ei", kappa=2.0, n_initial=2, n_iter=2),
    seed=0,
)
print(results.select_best("rmse")["penalty"])
```

## Parallel Tuning

`n_jobs` is the worker count. `1` stays in this process.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(4)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 40)})
wf = (
    workflow()
    .add_formula("y ~ x")
    .add_model(linear_reg(penalty=tune(), mixture=0.0))
)
grid = grid_regular({"penalty": {"values": [0.01, 0.1]}})
results = tune_grid(
    wf,
    resamples=vfold_cv(train, v=2),
    grid=grid,
    metrics=metric_set(rmse),
    n_jobs=1,
)
print(len(results.show_best("rmse", n=5)))
```

## Selecting Best Model

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(5)
x = np.linspace(0.0, 1.0, 40)
train = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 40)})
wf = (
    workflow()
    .add_formula("y ~ x")
    .add_model(linear_reg(penalty=tune(), mixture=0.0))
)
grid = grid_regular({"penalty": {"values": [0.01, 0.1, 1.0]}})
results = tune_grid(wf, vfold_cv(train, v=2), grid, metric_set(rmse))
best = results.select_best("rmse")
within = results.select_by_one_std_err("rmse")
top = results.show_best("rmse", n=3)
print(best["penalty"], within["penalty"], len(top))
```

## See Also

* [Complete Tuning Reference](../../quickstart/COMPLETE_TUNING_REFERENCE.md)
* [tuning](../user_guide/tuning.md)
* [tune](../api/tune.md)
