# Search inputs on a fitted model

`optimize_inputs` calls `predict` on a fit you already have, and it leaves that fit unchanged. This page is the short path. The long path is [Chapter 110](../chapters/50-prescriptive-optimisation.md), the verb API is [Chapter 125](../chapters/99-the-opt-spec-verb-api.md), and a horizon search is [Chapter 121](../chapters/84-optimising-a-decision-path.md).

## Goal

Choose `price` and `promo` inside bounds so predicted sales is as high as `price + promo <= 4` allows.

## Five-minute path

1. Fit `sales ~ price + promo` with `linear_reg`.
2. Pass a feasible baseline, bounds, one linear constraint, and the sign of each slope.
3. Read `tidy()` for the chosen inputs and `glance()` for the prediction.

## Working example

The rows are built as `sales = 20 - 1.5 * price + 2 * promo`, with `price` and `promo` drawn independently (`Generator(2026)`, 60 rows). A straight line through collinear columns cannot tell those two slopes apart, so the draws are independent on purpose.

```python
import numpy as np
import pandas as pd
from py_optimize import optimize_inputs
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(2026)
price = rng.uniform(1.0, 8.0, 60)
promo = rng.uniform(0.0, 5.0, 60)
data = pd.DataFrame(
    {
        "price": price,
        "promo": promo,
        "sales": 20.0 - 1.5 * price + 2.0 * promo,
    }
)
fit = workflow().add_formula("sales ~ price + promo").add_model(linear_reg()).fit(data)
result = optimize_inputs(
    fit,
    baseline={"price": 2.0, "promo": 1.0},
    decision_vars={"price": (1.0, 8.0), "promo": (0.0, 5.0)},
    constraints={"coef": {"price": 1.0, "promo": 1.0}, "ub": 4.0},
    expected_signs={"price": -1, "promo": 1},
    objective="maximize",
    seed=2026,
)
print(result.tidy().to_string(index=False))
print(result.glance().to_string(index=False))
```

That call prints:

```
variable  baseline  recommended
   price       2.0          1.0
   promo       1.0          3.0
 method  predicted  baseline_predicted  improvement  n_evals  converged  solver_success  n_warnings
linprog       24.5                19.0          5.5        2       True            True           0
```

Price sits on its floor (1). Promo takes the rest of the budget (3). Predicted sales moves from 19 to 24.5. `glance` reports `linprog` because `method="auto"` saw a linear fit. `n_evals` is 2: the baseline and the solution. `n_warnings` is 0.

![Four steps: fit, bounds, predict, tidy. The footnote is the constraint price + promo <= 4.](../images/quickstart/qs_optimise_flow.png)

Price is on the floor of its bound, and promo fills what the constraint has left.

## Four arguments that change the answer

**objective.** `"maximize"` pushes the prediction up. `"minimize"` pushes it down. `"target"` aims at a number you pass as `target=`. On a hit, `converged` is true.

**decision_vars.** Each name maps to `(low, high)`. The names have to be columns the formula already uses. The baseline row has to carry every other column `predict` needs.

**constraints.** A dict `{"coef": {"price": 1, "promo": 1}, "ub": 4}` means `price + promo <= 4`. Use `lb` for a floor. A callable is feasible when `g(row) <= 0`.

**method.** Leave it as `"auto"` until you have a reason to name a solver. On this fit, auto selects `linprog`.

`expected_signs` is optional. `{"price": -1, "promo": 1}` says sales should fall in price and rise in promo. The example passes it. If you leave it out, the result stores this warning and still searches:

```
No expected signs were provided; optimisation used bounds and constraints only.
```

## Errors, with the message

`group=` on a single workflow fit:

```
ValueError: group= was passed but the fit has no per-group models. Omit group for a single workflow fit.
```

A solver name the registry does not have:

```
ValueError: method must be one of ('auto', 'differential_evolution', 'linprog', 'milp', 'slsqp', 'trust_constr', 'tree_milp', 'optuna', 'cma'), got 'nope'.
```

A baseline that breaks the constraint is stored on `result.warnings`, and `improvement` is then measured from that infeasible row. With `price=4`, `promo=1` and the same `ub=4` the text is:

```
The baseline row violates the constraints (total violation 1), so improvement is measured from an infeasible baseline.
```

`optuna` and `cma` need the `optimize` extra. They are in the method list. This example does not call them.

## Where to go next

Same search, built one verb at a time (`opt_spec`, `add_decision`, `add_constraint`, `set_objective`, `fit`): [Chapter 125](../chapters/99-the-opt-spec-verb-api.md).

A path over a horizon, including a shared budget: [Chapter 121](../chapters/84-optimising-a-decision-path.md).

What the search is allowed to change, and what it will refuse: [Chapter 110](../chapters/50-prescriptive-optimisation.md).

A first search on the bundled `refinery_margins` file, with the same fit the dashboard's Optimise tab uses: [Chapter 129](../chapters/199-first-optimisation-on-refinery-margins.md).

What to look at before you search (correlation, joint support, sensitivity): [Chapter 130](../chapters/200-explore-the-surface-before-optimising.md).

What to check on an answer before acting on it (goal met, outcome range, inputs on bounds, expected signs, a second model, decision stability): [Chapter 131](../chapters/201-checking-an-optimise-answer.md).

The dashboard's Optimise tab, control by control, with a captured result: [Chapter 132](../chapters/202-the-optimise-tab-in-the-dashboard.md). Desirability and horizon plans on the same file: [Chapter 133](../chapters/203-desirability-and-paths-on-refinery-margins.md).

