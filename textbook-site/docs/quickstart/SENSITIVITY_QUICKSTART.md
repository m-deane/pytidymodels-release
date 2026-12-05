# How a fit moves when you shuffle one column

`WorkflowFit.sensitivity` perturbs inputs and records how the prediction changes. The default method is `"pfi"`: shuffle one column, score the drop, repeat. The fit is not retrained. The long treatment starts at [Chapter 134](../chapters/34-sensitivity-analysis.md).

## Goal

On a fit of `y ~ x1 + x2 + x3`, check that `x1` ranks first and `x3` ranks last. The rows were built as `y = 5*x1 + 2*x2 + noise`, so `x3` has nothing to do.

## Five-minute path

1. Fit a linear workflow.
2. Call `sensitivity(..., method="pfi", n_repeats=8, random_state=2026)`.
3. Read `result.scores` sorted by `rank`.

## Working example

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(2026)
n = 80
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
x3 = rng.normal(size=n)
y = 5 * x1 + 2 * x2 + rng.normal(scale=0.3, size=n)
frame = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})
fit = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg()).fit(frame)
result = fit.sensitivity(frame, method="pfi", n_repeats=8, random_state=2026)
cols = ["feature", "importance", "importance_std", "rank"]
print(result.scores[cols].to_string(index=False))
```

That call prints:

```
feature  importance  importance_std  rank
     x1    1.661306        0.104567     1
     x2    0.322009        0.039114     2
     x3    0.000016        0.000025     3
```

`x1` is rank 1. `x3` is rank 3 and its importance is about 0. `importance_std` on a `pfi` result is the spread across the 8 repeats.

![Four steps: fit, shuffle one column, score the drop, rank. x1 then x2.](../images/quickstart/qs_sensitivity_flow.png)

The rank column is the thing to read. `x1` is first because shuffling it hurts the fit more than shuffling `x2`.

## Four arguments that change the table

**method.** `"pfi"` is the default. The same fit also accepts `"pdp"`, `"ice"`, `"ale"`, `"oat"`, `"tornado"`, `"elasticity"`, `"morris"`, `"pdp_2d"`, `"ale_2d"` and `"h_statistic"`. Curves land in `result.curves` for the methods that draw one. This page only runs `pfi`.

**n_repeats.** How many shuffles each column gets. The example uses 8.

**random_state.** Fixes the shuffles. `2026` is the value behind the table above.

**variables.** A list of column names. Omit it and every resolvable column is scored.

`pfi` perturbs the baked matrix (`perturb="baked"`) unless you pass `perturb=`. Pass `perturb="raw"` when a lag or a rolling column has to stay consistent with the raw series. [Chapter 142](../chapters/69-sensitivity-recipes-time-series-limits.md) is the limit of that idea.

## Errors, with the message

A method name that is not in the registry:

```
SensitivityError: Method 'shap' is not supported in this phase. Supported methods: ['ale', 'ale_2d', 'elasticity', 'h_statistic', 'ice', 'morris', 'oat', 'pdp', 'pdp_2d', 'pfi', 'tornado']
```

A keyword the method does not take (`neighbours=3` on `pfi`):

```
SensitivityError: Unknown keyword argument(s) for method 'pfi': ['neighbours']. Allowed: ['feature_level', 'grid_resolution', 'groups', 'metric', 'n_bins', 'n_trajectories', 'rollup', 'shock_pct'].
```

`n_repeats` and `random_state` are accepted on `pfi`. They are not in that Allowed list because the check runs after those two have been taken off the keyword bag.

## Where to go next

What each method is measuring: [Chapter 134](../chapters/34-sensitivity-analysis.md).

Partial dependence, ICE and ALE: [Chapter 136](../chapters/63-sensitivity-effect-curves.md).

One-at-a-time shocks, tornado charts and elasticities: [Chapter 137](../chapters/64-sensitivity-shocks-and-scenarios.md).
