# Chapter 120: Reading an optimise result

`OptimizeResult` holds the chosen inputs and the search that produced them. Four readers turn that object into tables. `tidy` is baseline against recommended. `glance` is one row about the run. `augment` is one row per candidate, with `.best` on the row that was returned. `path_table` is the horizon, one row per step. Chapter 110 introduced the fields. This page is the column layout on a scalar search, a path and a nested fit.

## Learning Objectives

- Call `tidy`, `glance` and `augment` and name the columns
- Build `path_table` from an `optimize_path` result and see a scalar result refuse it
- Read a stacked nested result: the top line is missing, and `augment` marks one `.best` row per group

```mermaid
flowchart TD
    R["OptimizeResult"] --> T["tidy: baseline vs recommended"]
    R --> G["glance: one row about the run"]
    R --> A["augment: one row per candidate, .best marked"]
    R --> P["path_table: one row per step"]
    P -.->|"needs best_path from a horizon search"| X["Scalar result raises"]
```

*The four readers and the result shape each one needs.*

## A scalar search

`y = 2x + z` on 40 rows. Maximising `x` on `[0, 10]` from a baseline of 1 lands on 10. `linprog` logs two rows.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_optimize import optimize_inputs, optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow

x = np.linspace(0.0, 10.0, 40)
z = np.sin(np.arange(40.0))
frame = pd.DataFrame({"y": 2.0 * x + z, "x": x, "z": z})
fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
scalar = optimize_inputs(fit, {"x": 1.0, "z": 0.5}, {"x": (0.0, 10.0)}, seed=1)
print(scalar.tidy().to_string(index=False))
print(scalar.glance().round(4).to_string(index=False))
print(scalar.augment().round(4).to_string(index=False))
try:
    scalar.path_table()
except ValueError as err:
    print("path_table:", err)
```

```text
variable  baseline  recommended
       x       1.0         10.0
 method  predicted  baseline_predicted  improvement  n_evals  converged  solver_success  n_warnings
linprog       20.5                 2.5         18.0        2       True            True           1
 .eval    x  .pred  .objective  .violation  .feasible  .best
     0  1.0    2.5         2.5         0.0       True  False
     1 10.0   20.5        20.5         0.0       True   True
path_table: path_table() needs a horizon search: best_path is not set on this result. Run optimize_path, or optimize_desirability with new_data=.
```

`tidy` has `variable`, `baseline`, `recommended`. `glance` has `method`, `predicted`, `baseline_predicted`, `improvement`, `n_evals`, `converged`, `solver_success` and `n_warnings`. `augment` renames the history columns to `.eval`, `.pred`, `.objective`, `.violation`, `.feasible` and adds `.best`. One row has `.best` True. `path_table` raises because `best_path` is unset.

## A horizon

Same fit, three future rows. `tidy` uses the path labels `x[t=0]`, `x[t=1]`, `x[t=2]`. `path_table` has `.step`, the decision column and `.pred`. Summing `.pred` with the default `reduce="sum"` returns `predicted`.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_optimize import optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow

x = np.linspace(0.0, 10.0, 40)
z = np.sin(np.arange(40.0))
frame = pd.DataFrame({"y": 2.0 * x + z, "x": x, "z": z})
fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
future = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [0.1, 0.2, 0.3]})
path = optimize_path(fit, future, {"x": (0.0, 10.0)}, seed=1)
table = path.path_table()
print(path.tidy().round(4).to_string(index=False))
print(table.round(4).to_string(index=False))
print("sum", round(float(table[".pred"].sum()), 4), "predicted", round(float(path.predicted), 4))
```

```text
variable  baseline  recommended
  x[t=0]       1.0         10.0
  x[t=1]       2.0         10.0
  x[t=2]       3.0         10.0
 .step    x  .pred
     0 10.0   20.1
     1 10.0   20.2
     2 10.0   20.3
sum 60.6 predicted 60.6
```

![A line of predicted y across three steps, with the baseline path below it and the recommended x held at the upper bound on every step.](../images/ch108_horizon_path.png)

Figure: each step's `.pred` is the value `path_table` stored from the search. The sum of those points is `predicted`.

## One .best row per group

A nested fit of two stores, 40 rows each. Omitting `group` stacks every store. `predicted` on the result is NaN, because a mean of the two outcomes would mix them. `tidy` grows a `group` column. `augment` marks one `.best` row for each store.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_optimize import optimize_inputs
from py_parsnip import linear_reg
from py_workflows import workflow

frames = []
for store, slope in (("A", 2.0), ("B", 1.0)):
    spend = np.linspace(0.0, 10.0, 40)
    frames.append(pd.DataFrame({"store": store, "y": slope * spend, "spend": spend}))
nested = (workflow().add_formula("y ~ spend").add_model(linear_reg())
          .fit_nested(pd.concat(frames, ignore_index=True), group_col="store", min_group_size=30))
stacked = optimize_inputs(nested, {"spend": 1.0}, {"spend": (0.0, 10.0)}, seed=1)
print("predicted", stacked.predicted)
print(stacked.tidy().round(4).to_string(index=False))
marked = stacked.augment()
print("best rows", int(marked[".best"].sum()), "groups", marked.loc[marked[".best"], "group"].tolist())
```

```text
predicted nan
group variable  baseline  recommended
    A    spend       1.0         10.0
    B    spend       1.0         10.0
best rows 2 groups ['A', 'B']
```

`optimize_shared` marks a single `.best` row for the joint candidate. Chapter 121 is the shared budget. Chapter 117 is the per-site baseline.

## Summary

- `tidy` is one row per decision variable. A path labels them `name[t=k]`. A stack adds `group`.
- `glance` is one row. `n_warnings` is `len(warnings)`.
- `augment` marks `.best` once on a scalar or path result, and once per group on a stack.
- `path_table` needs `best_path`. Summing `.pred` with the search's `reduce` recovers `predicted` when `reduce` is `"sum"`.

## Exercises

1. On the scalar result, check that `glance()["n_evals"]` equals `len(augment())`.
2. Change the path to `reduce="mean"` and compare `predicted` with `path_table()[".pred"].mean()`.
3. Pass `group="A"` to `optimize_inputs` on the nested fit. Does `tidy` still have a `group` column?
