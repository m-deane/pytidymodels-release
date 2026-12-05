# Chapter 115: Choosing slsqp, tree_milp, optuna or cma

`method="auto"` already chooses among a monotone bound, a linear program, a tree encoding and differential evolution. Chapter 113 is that dispatch. Five more names sit on the same argument: `slsqp`, `trust_constr`, `tree_milp`, `optuna` and `cma`. They run on a scalar `optimize_inputs` search. A horizon path refuses them.

`slsqp` and `trust_constr` are SciPy's local solvers, started at the baseline. `tree_milp` is the leaf encoding `auto` uses for an eligible tree, and you can name it yourself. `optuna` and `cma` are searches from the `[optimize]` extra (`pip install -e ".[optimize]"`). Without that extra, naming them raises `ImportError`.

## Learning Objectives

- Read `list_engines()` and match `kind` and `applies_to` to a fit
- Compare `auto`, `slsqp`, `trust_constr`, `tree_milp`, `optuna` and `cma` on a line, a tree and a GAM
- See `slsqp` refuse a tree, and `trust_constr` stop at the baseline on that same tree
- Keep `optuna` and `cma` for a surface the local solver is a poor match for, and give them a budget

## The registry

`list_engines()` lives in `py_optimize.engines`. It is not in `py_optimize.__all__`. `available` is whether this process can call the solver. `extra` is empty when SciPy is enough.

```python
from py_optimize.engines import list_engines
print(list_engines()[["engine", "kind", "applies_to", "extra", "available"]].to_string(index=False))
```

```text
                engine     kind         applies_to    extra  available
                  auto dispatch                any                True
differential_evolution   search                any                True
               linprog    exact             linear                True
                  milp    exact     linear_integer                True
                 slsqp    local             smooth                True
          trust_constr    local             smooth                True
             tree_milp    exact piecewise_constant                True
                optuna   search                any optimize       True
                   cma   search                any optimize       True
```

`applies_to` describes the surface the row was built for. `slsqp` says `smooth`, and it will still run on a `linear_reg` fit. `tree_milp` says `piecewise_constant`, and it raises on a linear fit. The next block is what the call actually does.

## One problem, three fits

The data are synthetic, seed 2026, 80 rows. The generator peaks near `x = 0.4` and `z = -0.2`. Each fit is `y ~ x + z`. The levers are `x` in `[-2, 2]` and `z` in `[-1, 1]`, the baseline is the origin, and every named solver gets `seed=2026` and `max_evals=40`.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, decision_tree, gen_additive_mod
from py_workflows import workflow
from py_optimize import optimize_inputs

rng = np.random.default_rng(2026)
n = 80
x = np.linspace(-2, 2, n)
z = rng.uniform(-1, 1, n)
y = 10 - (x - 0.4) ** 2 - 0.5 * (z + 0.2) ** 2 + rng.normal(0, 0.05, n)
data = pd.DataFrame({"y": y, "x": x, "z": z})
base = {"x": 0.0, "z": 0.0}
dv = {"x": (-2.0, 2.0), "z": (-1.0, 1.0)}

def fit_of(spec):
    return workflow().add_formula("y ~ x + z").add_model(spec).fit(data)

fits = {
    "linear": fit_of(linear_reg()),
    "tree": fit_of(decision_tree(tree_depth=3, min_n=5)),
    "gam": fit_of(gen_additive_mod(adjust_deg_free=8)),
}
methods = ["auto", "slsqp", "trust_constr", "tree_milp", "optuna", "cma"]
print("model  method                  reported                     x       z      pred   n  conv")
for name, fit in fits.items():
    for method in methods:
        try:
            result = optimize_inputs(fit, base, dv, method=method, seed=2026, max_evals=40)
            print(f"{name:6} {method:22} {result.method:28} {result.best_inputs['x']:7.3f} "
                  f"{result.best_inputs['z']:7.3f} {result.predicted:8.4f} {result.n_evals:3d} {result.converged}")
        except ValueError as err:
            print(f"{name:6} {method:22} ValueError: {err}")
```

```text
model  method                  reported                     x       z      pred   n  conv
linear auto                   linprog                        2.000  -1.000  10.2311   2 True
linear slsqp                  slsqp                          2.000  -1.000  10.2311   9 True
linear trust_constr           trust_constr                   2.000  -1.000  10.2310  21 True
linear tree_milp              ValueError: linear_reg/sklearn is not an eligible tree_milp model
linear optuna                 optuna                         1.993  -0.990  10.2222  40 True
linear cma                    cma                            1.999  -0.470  10.0507  40 True
tree   auto                   tree_milp                      0.000   0.000   9.4340   2 True
tree   slsqp                  ValueError: method='slsqp' cannot optimise a piecewise-constant fit: the finite-difference gradient is zero inside a cell. Use method='tree_milp' or method='differential_evolution'.
tree   trust_constr           trust_constr                   0.000   0.000   9.4340   3 True
tree   tree_milp              tree_milp                      0.000   0.000   9.4340   2 True
tree   optuna                 optuna                         0.000   0.000   9.4340  40 True
tree   cma                    cma                           -0.324  -1.000   9.4340   6 True
gam    auto                   differential_evolution+polish   0.405  -0.197  10.0075  89 False
gam    slsqp                  slsqp                          0.405  -0.197  10.0075  16 True
gam    trust_constr           trust_constr                   0.405  -0.197  10.0075  33 True
gam    tree_milp              ValueError: gen_additive_mod/pygam is not an eligible tree_milp model
gam    optuna                 optuna                         0.513  -0.256   9.9946  40 True
gam    cma                    cma                            0.402  -0.201  10.0075  40 True
```

On the linear fit, `auto` is `linprog` and stops at the corner `x = 2`, `z = -1`, prediction 10.2311, in 2 evaluations. `slsqp` lands on the same point in 9. `optuna` is close (10.2222) and spends the whole budget of 40. `cma` spends 40 as well and stops at `z = -0.470`, prediction 10.0507. A short CMA budget is a poor tool for a problem `linprog` finishes in 2 rows.

On the tree, `auto` is `tree_milp` and returns the baseline, prediction 9.4340, in 2 rows. `slsqp` raises, because a finite-difference gradient is 0 inside a leaf. `trust_constr` does not raise. It reports success at the same baseline after 3 evaluations. A local solver that "converges" on a staircase can mean it never left the cell it started in.

On the GAM, `auto` is differential evolution: the same point as `slsqp` (`x = 0.405`, prediction 10.0075) but 89 evaluations and `converged` False. `slsqp` uses 16 evaluations and `converged` True. That is the case for naming `slsqp`. `cma` matches the prediction to 4 decimals. `optuna` at this budget is a little short, 9.9946.

![Bars of logged evaluations for auto, slsqp, trust_constr, optuna and cma on the linear fit and the GAM. slsqp is the short bar on the GAM. cma and optuna sit at the budget of 40.](../images/ch106_eval_counts.png)

Figure: look at the GAM group. `slsqp` is the short bar that still reached the peak. `auto` is the long one.

![Four columns: a straight line goes to linprog, a smooth curve goes to slsqp, an eligible tree goes to tree_milp, and a categorical or path problem stays on auto or differential evolution.](../images/ch106_when_to_use.png)

Figure: pick the column that matches the fit in front of you. The path column is the refusal below.

## A path, and a category

These two calls are outside the scalar continuous case. Both raise before a search starts.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import optimize_inputs, optimize_path

rng = np.random.default_rng(2026)
n = 40
x = np.linspace(-2, 2, n)
y = 1.5 * x + rng.normal(0, 0.05, n)
data = pd.DataFrame({"y": y, "x": x, "z": 0.0})
fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)
future = pd.DataFrame({"x": [0.0, 0.0], "z": [0.0, 0.0]})
try:
    optimize_path(fit, future, {"x": (-2.0, 2.0)}, method="slsqp", seed=2026, max_evals=20)
except ValueError as err:
    print("path:", err)
try:
    optimize_inputs(fit, {"x": 0.0, "z": 0.0}, {"x": (-2.0, 2.0), "z": [0, 1]}, method="cma", seed=2026)
except ValueError as err:
    print("category:", err)
```

```text
path: method='slsqp' is only available for a scalar optimize_inputs search
category: method='cma' does not encode a categorical decision
```

`tree_milp` has the same scalar limit, and it also refuses a categorical lever, a callable constraint, `objective="target"`, a transformed column, more than 20,000 leaves, or a solve that runs past 30 seconds. Those caps are `MAX_LEAVES` and `TIME_LIMIT_S` in `py_optimize/solvers/tree_milp.py`.

## Which name

| Fit in front of you | Name |
|---|---|
| `linear_reg`, straight in the levers | `auto` (you will see `linprog` or `milp`) |
| Smooth and scalar: a GAM, a polynomial | `slsqp`, with `trust_constr` as the other local solver |
| Eligible tree or forest, numeric levers, maximize or minimize | `auto` or `tree_milp` |
| A staircase you still want searched, or a budget you want to spend in Optuna | `optuna` or `differential_evolution` |
| Continuous levers, and you have the extra, and `slsqp` is the wrong shape | `cma` |
| A horizon, or a categorical lever | `auto` or `differential_evolution` |

`optuna` and `cma` report `converged` True when they finish the budget. Read `predicted` against a second solver before you treat that flag as "this is the peak". On the linear fit above, `cma` was 0.18 below `linprog`.

## Summary

- `list_engines()` has 9 rows. `optuna` and `cma` are the rows whose `extra` is `optimize`.
- On this GAM, `slsqp` matched differential evolution (10.0075) in 16 evaluations against 89, and only `slsqp` had `converged` True.
- `slsqp` raises on a piecewise-constant fit. `trust_constr` returned the baseline and `converged` True.
- `tree_milp` solved the tree in 2 evaluations and raised on `linear_reg` and on the GAM.
- A path refuses `slsqp`. `cma` refuses a categorical lever.

## Exercises

1. Raise `max_evals` to 200 on the linear fit for `cma` only. Does `z` reach `-1`, and how many evaluations does it log?
2. Fit `rand_forest(trees=30)` on the same frame and run `method="auto"` and `method="tree_milp"`. Do the two `best_inputs` agree?
3. Add `"differential_evolution"` to `methods` on the GAM. Compare `n_evals` and `converged` with the `slsqp` row.
