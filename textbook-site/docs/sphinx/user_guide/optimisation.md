# Prescriptive optimisation

`py_optimize` searches the inputs of a model that is already fitted. It does not refit. Every candidate row is scored with `fit.predict()`, so a fitted recipe is applied as it was at training time.

```python
from py_optimize import optimize_inputs

result = optimize_inputs(
    fit,
    baseline={"price": 10, "promo": 0, "temp": 18},
    decision_vars={"price": (5, 15), "promo": [0, 1]},
    objective="maximize",
    seed=1,
)
result.best_inputs
result.predicted
result.history
```

`decision_vars` maps a raw column to a continuous bound `(low, high)`, an integer bound `(low, high, "integer")`, or a list of categorical levels. `baseline` is one row, as a dict or a one-row data frame. Linear constraints use `{"coef": {...}, "lb": ..., "ub": ...}`. A callable constraint `g(row) <= 0` is accepted from Python. The dashboard and the MCP tools do not accept a callable.

## Which entry point

| Call | Use it when |
| --- | --- |
| `optimize_inputs` | One baseline row. Pass `group=` for one series of a nested fit, or omit it to stack every series. |
| `optimize_path` | A horizon frame in `new_data`. Read `path_table()`. |
| `optimize_desirability` | One Derringer-Suich ramp per fitted response. `group=`, `scorer=` and `roll_forward=` take one value or a dict keyed by response. |
| `optimize_shared` | One budget across every group of a nested fit. There is no desirability argument. |
| `opt_spec(...).fit()` | The same four, chosen from what the spec stores. |

`set_objective("desirability")` selects the composite. `add_constraint(..., shared=True)` selects the shared budget. `new_data=` selects the path. Anything else is `optimize_inputs`. A shared constraint together with desirability raises `ValueError` at `fit()`.

`set_args` carries `group`, `fixed`, `expected_signs`, `reduce`, `weights`, `scorer`, `roll_forward`, `history`, `quantile`, `alpha` and `conf_level`. An unknown name raises at the call. A name the routed function does not take raises at `fit()`.

```python
from py_optimize import opt_spec

result = (
    opt_spec(fit, baseline={"price": 10})
    .add_decision("price", (5, 15))
    .set_objective("maximize")
    .add_constraint({"coef": {"price": 1}, "ub": 12})
    .set_args(fixed={"promo": 0})
    .set_engine("differential_evolution", seed=1, max_evals=40)
    .fit()
)
result.tidy()
result.glance()
result.augment()
```

## Reading the result

`tidy()` is baseline against recommended, one row per decision variable. A path labels them `name[t=k]`. A stack adds `group`.

`glance()` is one row: `method`, `predicted`, `baseline_predicted`, `improvement`, `n_evals`, `converged`, `solver_success`, `n_warnings`.

`augment()` is one row per candidate. `.best` is true on the returned row. A stack marks one `.best` row per group. A shared budget marks one joint row.

`path_table()` is the horizon, one row per step. A scalar result raises `ValueError`.

On a stacked nested result, `predicted` is NaN. Read `by_group`.

## Solvers

`method="auto"` tries `tree_milp` for an eligible tree, then a monotone bound, then `linprog` or `milp`, then differential evolution with a local polish. The same `seed` returns the same `best_inputs`.

`slsqp` and `trust_constr` are SciPy local solvers for a smooth scalar search. `slsqp` raises on a piecewise-constant fit, because the finite-difference gradient is 0 inside a leaf. `tree_milp` stops with `ValueError` above 20,000 leaves or 30 seconds. `optuna` and `cma` are the `[optimize]` extra (`pip install -e ".[optimize]"`). Those five names are refused on a path.

`surface_kind(fit)` in `py_optimize.engines` returns `linear`, `smooth`, `piecewise_constant` or `unknown`. `auto` does not switch a GAM to `slsqp`. Pass `method="slsqp"` when you want that local solver.

Pass `expected_signs={"price": -1}` when a predictor should move in one direction. A recommendation that raises a negative-sign predictor is flagged in `result.sign_check`.

The outcome, and a lag created from the outcome, cannot be a decision variable. A raw-path time series model is rejected on `optimize_inputs`. Score it with `optimize_path` and `scorer="forecast"` or `roll_forward=True`.

## Dashboard and MCP

The Optimise panel posts the selected bounds to `POST /api/optimize`. The MCP tools are `optimize_inputs` and `list_optimize_engines`. The tool caps `max_evals` at 400, `n_starts` at 32 and `horizon` at 10000. A `new_data` list, or `horizon` greater than 1, calls `optimize_path`.

Chapters 110 and 111 to 119, 121, 122 and 125, then 106 to 111, are the worked version of this page. The optimisation quickstart path is `../quickstart/OPTIMISATION_QUICKSTART.md`.

The Optimise tab (`/dashboard/optimise`) runs `optimize_inputs` only: one row, one scalar objective, per-predictor bounds, integer and categorical inputs, and one upper-bound constraint on a single input. It warns when the predicted outcome lies outside the range the run has observed and when most searched inputs end on a bound. Horizon plans, desirability, shared budgets and the `opt_spec` verbs are library-only. Textbook chapter 132 walks the tab control by control with a captured run.

Hands-on pages on the bundled `refinery_margins` file: textbook chapters 129 (a first search), 200 (explore the surface first), 201 (audit an answer), 202 (the dashboard tab) and 203 (desirability and horizon plans).
