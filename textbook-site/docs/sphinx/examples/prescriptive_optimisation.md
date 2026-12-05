# Prescriptive optimisation

A shop sets a price and a promotion. Demand is given. The fitted model is quadratic in promotion, so the response has a peak, and a linear constraint keeps promotion at or below `2 * price - 4`. `opt_spec` states that search. `fit()` calls `predict`. It does not refit.

Chapter 125 is the verb reference: [Building an optimisation step by step with opt_spec](../../chapters/99-the-opt-spec-verb-api.md). Chapter 115 is why this page names `slsqp` instead of leaving the engine on `auto`.

```python
import numpy as np
import pandas as pd
from py_optimize import opt_spec
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(2026)
n = 80
price = np.linspace(8, 14, n)
promo = rng.uniform(0, 30, n)
demand = rng.normal(100, 8, n)
sales = (40 + 0.8 * demand - 4.0 * price + 1.5 * promo - 0.03 * promo ** 2
         + rng.normal(0, 1.5, n))
train = pd.DataFrame({"sales": sales, "demand": demand, "price": price, "promo": promo})
fit = (workflow().add_formula("sales ~ demand + price + promo + I(promo**2)")
       .add_model(linear_reg()).fit(train))
base = {"demand": 100.0, "price": 11.0, "promo": 10.0}
spec = (opt_spec(fit, baseline=base)
        .add_decision("price", (8.0, 14.0))
        .add_decision("promo", (0.0, 30.0))
        .set_objective("maximize")
        .add_constraint({"coef": {"promo": 1.0, "price": -2.0}, "ub": -4.0})
        .set_engine("slsqp", seed=2026, max_evals=40))
result = spec.fit()
print(result.method, result.n_evals, result.converged)
print(result.tidy().round(4).to_string(index=False))
print(result.glance().round(4).to_string(index=False))
print("best row", int(result.augment()[".best"].sum()), "of", len(result.augment()))
auto = spec.set_engine("auto", seed=2026, max_evals=80).fit()
print("auto", auto.method, round(float(auto.predicted), 4), auto.n_evals, auto.converged)
print("slsqp", round(float(result.predicted), 4))
```

```text
slsqp 12 True
variable  baseline  recommended
   price      11.0          8.0
   promo      10.0         12.0
method  predicted  baseline_predicted  improvement  n_evals  converged  solver_success  n_warnings
 slsqp    102.104             88.2289      13.8751       12       True            True           1
best row 1 of 12
auto differential_evolution+polish 102.0873 179 False
slsqp 102.104
```

`tidy` says drop the price from 11 to 8 and raise promotion from 10 to 12. At a price of 8 the constraint is `promo <= 12`, so the recommendation sits on that line. `glance` records 12 evaluations and `converged` True. `augment` marks one `.best` row out of those 12.

`auto` cannot use a linear program here, because `I(promo**2)` bends the prediction. It searches, logs 179 evaluations, and stops 0.017 below the `slsqp` prediction with `converged` False. Same seed, different engine, and the local solver is the one that reports success.

`set_engine` replaces the engine fields. The second call does not keep `max_evals=40` from the first. Chapter 126 is the rest of those guards. `path_table()` would raise on this result: there is no horizon.

The same calls on the bundled `refinery_margins` file, plus a checklist for judging an answer (outcome range, inputs on a bound, expected signs, a second model), are in textbook chapters 129 to 133.
