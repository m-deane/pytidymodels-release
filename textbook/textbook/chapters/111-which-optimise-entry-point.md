# Chapter 127: Which entry point to call

Five public callables do the searching. `optimize_inputs` is one row. `optimize_path` is a horizon. `optimize_desirability` is a composite of several fits. `optimize_shared` is one budget across the groups of a nested fit. `opt_spec(...).fit()` picks one of those four from what you stored on the spec. The matrix below is the one in the `py_optimize` docstring. A cell names the argument that opens the feature, or says the call raises `ValueError`.

Chapter 119 is the longer list of what a search refuses and what a predicted optimum does not mean. The rows here are the clashes between entry points.

The optimisation quickstart, once it is in the book, is `../quickstart/OPTIMISATION_QUICKSTART.md`.

## Learning Objectives

- Pick an entry point from the shape of the problem
- See `opt_spec(...).fit()` land on `optimize_inputs`, `optimize_path` or `optimize_desirability`
- Read a shared-budget result: the top line is NaN and `by_group` holds each store

## The matrix

| | Nested group | Horizon | Raw-path series | Desirability | Shared budget |
|---|---|---|---|---|---|
| `optimize_inputs` | `group=` for one group, or omit it to stack every group | no, one baseline row | refused, use `optimize_path` | no, use `optimize_desirability` | no |
| `optimize_path` | `group=` required, groups are not stacked | always, via `new_data` | `scorer="forecast"` or `roll_forward=True` | no | no |
| `optimize_desirability` | `group=` required | `new_data=` | `scorer` or `roll_forward` per response, with `new_data=` | yes | no |
| `optimize_shared` | required, every group shares the budget | no, one baseline row | refused | not available | yes |

`opt_spec` returns a frozen `OptSpec`. `set_objective("desirability")` calls `optimize_desirability`. `add_constraint(..., shared=True)` calls `optimize_shared`. `new_data=` calls `optimize_path`. Otherwise `fit()` calls `optimize_inputs`. A shared constraint together with desirability is refused at `fit()`.

`set_args` carries `group`, `fixed`, `expected_signs`, `reduce`, `weights`, `scorer`, `roll_forward`, `history`, `quantile`, `alpha` and `conf_level`. Chapter 126 is what happens when the route does not take the name.

## Three specs, three routes

One linear fit. The scalar spec has a baseline. The path spec has `new_data` and no baseline. The desirability spec names the same fit twice, once to push `y` up and once to hold it near a target, which is enough to show the route.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_optimize import opt_spec
from py_parsnip import linear_reg
from py_workflows import workflow

x = np.linspace(0, 5, 40)
frame = pd.DataFrame({"y": 1.0 + 2.0 * x, "x": x})
fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
base = {"x": 1.0}
bounds = {"x": (0.0, 5.0)}
scalar = opt_spec(fit, baseline=base, decision_vars=bounds).set_engine("auto").fit()
future = pd.DataFrame({"x": [1.0, 1.0, 1.0]})
path = opt_spec(fit, decision_vars=bounds, new_data=future).fit()
desire = (opt_spec(fit, baseline=base, decision_vars=bounds)
          .set_objective("desirability",
                         desirabilities={"high": {"goal": "maximize", "low": 0, "high": 12},
                                         "near": {"goal": "target", "low": 0, "high": 12, "target": 6}},
                         fits={"high": fit, "near": fit})
          .set_engine("auto", max_evals=40)
          .fit())
print("scalar", scalar.method, scalar.best_path is None, round(float(scalar.predicted), 4))
print("path", path.method, path.best_path is not None, list(path.path_table().columns))
print("desire", round(float(desire.predicted), 4), {k: round(float(v), 4) for k, v in desire.responses.items()})
```

```text
scalar linprog True 11.0
path linprog True ['.step', 'x', '.pred']
desire 0.7071 {'high': 6.0, 'near': 6.0}
```

`best_path is None` is the scalar route. A path result has a `path_table`. Desirability fills `responses` with one reduced value per name.

![Three boxes: a baseline row goes to optimize_inputs, a future frame goes to optimize_path, and several fits go to optimize_desirability. A shared constraint on a nested fit goes to optimize_shared.](../images/ch111_four_entries.png)

Figure: start from the object you already have. A baseline row, a future frame, several fits, or one budget across groups.

## A shared budget

Two stores, one cap on the sum of `spend`. `predicted` on the result is NaN. `by_group` has each store's own prediction. Chapter 121 works this on the refinery panel. The block here is the smallest frame that still fits (`min_group_size=30`).

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_optimize import optimize_shared
from py_parsnip import linear_reg
from py_workflows import workflow

frames = []
for store, slope in (("A", 2.0), ("B", 1.0)):
    spend = np.linspace(0.0, 10.0, 40)
    frames.append(pd.DataFrame({"store": store, "y": slope * spend, "spend": spend}))
nested = (workflow().add_formula("y ~ spend").add_model(linear_reg())
          .fit_nested(pd.concat(frames, ignore_index=True), group_col="store", min_group_size=30))
shared = optimize_shared(
    nested, {"spend": 1.0}, {"spend": (0.0, 10.0)},
    shared_constraints=[{"coef": {"spend": 1.0}, "ub": 12.0}],
    seed=1,
)
print("predicted", shared.predicted, "method", shared.method, "converged", shared.converged)
print(shared.by_group.round(4).to_string(index=False))
print("spend sum", round(sum(row["spend"] for row in shared.best_inputs.values()), 4))
```

```text
predicted nan method linprog converged True
group variable  value  predicted  baseline_predicted  improvement
    A    spend   10.0       20.0                 2.0         18.0
    B    spend    2.0        2.0                 1.0          1.0
spend sum 12.0
```

The spend sum has to sit at or under 12. Store A has the steeper slope, so the split should give A more of the budget than B. If you need a fairness rule on top of that split, it is not in this result. `optimize_shared` maximises the unweighted mean and records that mean in `history`.

Forecast scoring and `roll_forward` are Chapter 121. Pass them with `set_args(scorer="forecast")` or `set_args(roll_forward=True)` on a spec that has `new_data`.

## Summary

- One baseline row is `optimize_inputs`. A future frame is `optimize_path`. Several responses are `optimize_desirability`. One nested budget is `optimize_shared`.
- `opt_spec(...).fit()` uses that same order: desirability, then a shared constraint, then `new_data`, then `optimize_inputs`.
- A shared result's top line is NaN. Read `by_group`.
- Chapter 119 is where to go when the call runs and you still should not treat the point as a causal decision.

## Exercises

1. Drop `new_data` from the path spec and add `baseline=`. Which route runs, and is `best_path` set?
2. Add `add_constraint({...}, shared=True)` to the desirability spec. What does `fit()` raise?
3. Lower the shared cap from 12 to 6 and compare the two stores' recommended spend.
