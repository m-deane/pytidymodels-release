# Chapter 114: What kind of surface the fit has

`auto` has to decide before it searches. `surface_kind` is the label it can read off the spec: `linear`, `smooth`, `piecewise_constant` or `unknown`. Chapter 113 showed the dispatch. This page is the label, and what `optimize_inputs(..., method="auto")` then reports on one lever.

## Learning Objectives

- Call `surface_kind` on a spec and on a fitted workflow
- Match `linear_reg` to `linear`, a pygam `gen_additive_mod` to `smooth`, and a tree to `piecewise_constant`
- Read the `method` `auto` reports for each of those three fits

## The four labels

`surface_kind` is in `py_optimize.engines`. A spec is enough. A fitted workflow is read through the spec stored on it. Anything else, including `svm_rbf`, is `unknown`.

```python
from py_parsnip import linear_reg, decision_tree, gen_additive_mod, rand_forest, svm_rbf
from py_optimize.engines import surface_kind

print("linear_reg", surface_kind(linear_reg()))
print("decision_tree", surface_kind(decision_tree()))
print("rand_forest", surface_kind(rand_forest()))
print("gen_additive_mod", surface_kind(gen_additive_mod()))
print("svm_rbf", surface_kind(svm_rbf()))
print("object", surface_kind(object()))
```

```text
linear_reg linear
decision_tree piecewise_constant
rand_forest piecewise_constant
gen_additive_mod smooth
svm_rbf unknown
object unknown
```

`gen_additive_mod` is `smooth` only for the `pygam` engine, which is the default. A tree ensemble (`rand_forest`, `extra_trees`, `bag_tree`, and `boost_tree`) is `piecewise_constant` from the spec alone, before any fit.

## What auto does with the label

The frame is synthetic, seed 2026. `y` bends in `x`. The lever is `x` only, so a straight-line fit runs to a bound and the GAM can sit near the bend. `max_evals=40` keeps the search short.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, decision_tree, gen_additive_mod
from py_workflows import workflow
from py_optimize import optimize_inputs
from py_optimize.engines import surface_kind

rng = np.random.default_rng(2026)
n = 60
x = np.linspace(-2, 2, n)
z = rng.uniform(-1, 1, n)
y = 10 - (x - 0.4) ** 2 + 0.3 * z
data = pd.DataFrame({"y": y, "x": x, "z": z})
base = {"x": 0.0, "z": 0.0}
dv = {"x": (-2.0, 2.0)}

def one(label, spec):
    fit = workflow().add_formula("y ~ x + z").add_model(spec).fit(data)
    result = optimize_inputs(fit, base, dv, method="auto", seed=2026, max_evals=40)
    print(label, surface_kind(fit), result.method, round(float(result.best_inputs["x"]), 3),
          round(float(result.predicted), 4), result.n_evals, result.converged)

one("linear", linear_reg())
one("tree", decision_tree(tree_depth=3, min_n=5))
one("gam", gen_additive_mod(adjust_deg_free=8))
```

```text
linear linear linprog 2.0 10.061 2 True
tree piecewise_constant tree_milp 0.0 9.6283 2 True
gam smooth differential_evolution+polish 0.402 10.0002 93 False
```

`linear_reg` stays `linear` even when the data bend, because the spec is a straight line. `auto` reports `linprog`. The tree reports `tree_milp`. The GAM reports a search: `surface_kind` says `smooth`, and `auto` does not switch to `slsqp` on that label. Name `slsqp` yourself when you want the local solver. Chapter 115 is that comparison.

![Three curves of predicted y against x: a straight line with a star at a bound, a staircase with a star on a flat step, and a smooth hump with a star near the peak.](../images/ch107_three_surfaces.png)

Figure: the star is the `auto` answer. The line's star sits on a bound. The tree's star sits on a step. The GAM's star sits on the hump, and that one was a search.

A transformed column changes the tree route. `tree_milp` refuses a lever that is not a raw feature of the encoded trees, and `auto` then falls through to the search. Chapter 113's log recipe is the same idea on a linear fit: the slopes disagree, so the linear program steps aside.

## Summary

- `surface_kind` returns `linear`, `smooth`, `piecewise_constant` or `unknown`.
- The label is read from the parsnip spec. A quadratic formula on `linear_reg` is still `linear`.
- `auto` solves an eligible tree with `tree_milp` and a straight `linear_reg` with `linprog` or `milp`. A GAM stays on the search until you pass `method="slsqp"`.

## Exercises

1. Call `surface_kind` on `boost_tree()` and on `gen_additive_mod(engine="pygam")`. Which two strings come back?
2. On the GAM fit, run `method="slsqp"` beside `method="auto"` with `max_evals=40`. Compare `n_evals` and `converged`.
3. Add `I(x**2)` to the linear formula and run `method="auto"` on `x`. Which `method` string comes back, and which `surface_kind`?
