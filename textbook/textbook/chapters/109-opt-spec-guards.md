# Chapter 126: Guards on the opt_spec grammar

`OptSpec` is frozen. Each verb returns a new spec, and the spec keeps its own copies of the baseline, the levers and the constraints. `fit()` picks one entry point and checks that `set_args` only passed names that entry point accepts. Chapter 125 is the happy path. This page is the refusals.

## Learning Objectives

- Add one lever at a time with `add_decision`, and see a repeated name raise
- Pass `fixed` through `set_args`, and see `reduce` raise on a scalar route
- See a shared constraint refused when the objective is desirability
- Change the dict you passed in, and see the spec keep the original bounds

## Copies, and one lever at a time

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_optimize import opt_spec
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(7)
x = np.linspace(0, 5, 30)
frame = pd.DataFrame({"y": 3 + 2 * x, "x": x, "z": 1.0})
fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
bounds = {"x": (0.0, 5.0)}
spec = opt_spec(fit, baseline={"x": 1.0, "z": 0.0}, decision_vars=bounds)
bounds["x"] = (9.0, 9.0)
print("spec bounds", spec.decision_vars["x"])
grown = spec.add_decision("z", (-1.0, 1.0))
print("grown", list(grown.decision_vars))
try:
    grown.add_decision("z", (0.0, 2.0))
except ValueError as err:
    print("repeat:", err)
try:
    spec.set_args(method="slsqp")
except ValueError as err:
    print("owner:", err)
```

```text
spec bounds (0.0, 5.0)
grown ['x', 'z']
repeat: decision variable 'z' is already in the spec. Each variable is added once; start a new spec to change its bounds.
owner: set_args does not take 'method': use set_engine().
```

`add_decision` checks the bounds with the same parser as `decision_vars`, so a bad bound raises at the verb. `set_args(method=...)` raises at the call, because `method` belongs to `set_engine`.

## set_args meets the route

`fixed` is a legal `optimize_inputs` argument, so this spec fits. `reduce` is legal on `optimize_path` and on `optimize_desirability`, so a scalar spec accepts the verb and refuses at `fit()`.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_optimize import opt_spec
from py_parsnip import linear_reg
from py_workflows import workflow

x = np.linspace(0, 5, 30)
frame = pd.DataFrame({"y": 3 + 2 * x, "x": x, "z": 1.0})
fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
base = {"x": 1.0, "z": 0.0}
held = (opt_spec(fit, baseline=base)
        .add_decision("x", (0.0, 5.0))
        .set_args(fixed={"z": 0.0})
        .set_engine("slsqp", max_evals=20)
        .fit())
print(held.best_inputs, round(float(held.predicted), 4), held.method)
try:
    (opt_spec(fit, baseline=base)
     .add_decision("x", (0.0, 5.0))
     .set_args(reduce="sum")
     .fit())
except ValueError as err:
    print("reduce:", err)
try:
    (opt_spec(fit, baseline=base, decision_vars={"x": (0.0, 5.0)})
     .set_objective("desirability",
                    desirabilities={"y": {"goal": "maximize", "low": 0, "high": 20}},
                    fits={"y": fit})
     .add_constraint({"coef": {"x": 1.0}, "ub": 4.0}, shared=True)
     .fit())
except ValueError as err:
    print("shared:", err)
```

```text
{'x': 5.0} 13.0 slsqp
reduce: optimize_inputs does not take 'reduce' (set with set_args). This spec routes to optimize_inputs, which takes: group, fixed, expected_signs.
shared: a shared constraint cannot be combined with set_objective('desirability'): optimize_desirability has no shared budget. Drop add_constraint(..., shared=True) or use another objective.
```

The shared-constraint message names both sides of the clash: drop `shared=True`, or pick another objective. Desirability has no shared budget. Chapter 118 is the composite. Chapter 121 is `optimize_shared` on a nested fit.

![fit() checks desirability, then a shared constraint, then new_data, and otherwise calls optimize_inputs. A shared constraint together with desirability stops.](../images/ch109_fit_routes.png)

Figure: the first matching rule wins. The desirability-plus-shared pair stops before any of the four calls.

## Summary

- The spec copies dicts, lists and frames. Editing the caller's dict afterwards leaves the spec alone.
- `add_decision` appends one lever. A name already stored raises `ValueError`.
- `set_args` accepts `group`, `fixed`, `expected_signs`, `reduce`, `weights`, `scorer`, `roll_forward`, `history`, `quantile`, `alpha` and `conf_level`.
- A keyword that has its own verb raises at `set_args`. A keyword the routed function does not take raises at `fit()`.

## Exercises

1. Call `set_args(baseline={"x": 0})` on a fresh spec. Which verb does the message name?
2. Build a spec with `new_data` of two rows and `set_args(reduce="last")`. Does `fit()` accept `reduce` on that route?
3. After `add_constraint({"coef": {"x": 1}, "ub": 3})`, mutate your constraint dict and print `spec.constraints`. Did the spec change?
