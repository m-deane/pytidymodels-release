# Chapter 112: Linear and callable constraints

Chapter 111 gave each lever its own range. Throughput sits between 170 and 240 kb/d, heavy share between 5% and 55% of crude intake, and the search can pick any mix inside those boxes.

Real plants don't work in boxes. The crude tanks hold a fixed total, so more heavy crude means less of something else. The coker downstream can take only so many barrels of heavy residue a day, and that limit depends on 2 levers at once: how much crude you run and how heavy it is.

This chapter is about writing those limits down so the search respects them. You'll write two kinds.

A **linear constraint** is a weighted sum of columns that has to stay between a floor and a ceiling. A **callable constraint** is any Python function of the row that has to come out at zero or below.

## Learning Objectives

- Write a linear constraint dict with `coef`, `lb` and `ub`, including one that names a context column
- Express a nonlinear plant limit as a callable `g(row) <= 0`
- Explain how bounds, linear constraints and callables are each enforced (projection, exact LP, penalty)
- Read `feasible` and `violation` in `history` and the infeasible-result warning
- Diagnose constraint spec errors from their messages

## Plant limits in plain terms

If you're the planner, here's what changes.

Without constraints, the search answers "what would the model like?". With them, it answers "what would the model like, among the plans the plant can run?". The second answer is usually a smaller improvement, and it's the only one worth taking to the morning meeting.

You hand constraints to `optimize_inputs` through one argument, `constraints=`. It takes a single constraint or a list of them, and every one in the list has to hold.

```mermaid
flowchart TD
    A["constraints= list"] --> B{"Entry type"}
    B -->|"dict with coef, lb, ub"| C["Linear constraint"]
    B -->|"g(row) <= 0"| D["Callable constraint"]
    C --> E{"linear_reg fit, affine prediction?"}
    E -->|"yes"| F["Exact linprog or milp"]
    E -->|"no"| G["Search with penalty"]
    D --> G
    F --> H["history logs violation per row"]
    G --> H
```

*Linear dicts keep the exact solver available. A callable always sends the problem to search.*

The data are the shared refinery scenario for this Part. They're **synthetic**: generated in code from a seeded random number generator so the method can be shown end to end. No number in this chapter describes a real refinery or a real market.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import optimize_inputs, optimize_desirability

rng = np.random.default_rng(2026)
n = 360
refinery = np.repeat(["north", "coast", "inland"], n // 3)
crack = rng.normal(18.0, 3.0, n)            # 3-2-1 crack spread, $/bbl (context)
diff = rng.normal(6.0, 1.5, n)              # light-heavy crude differential, $/bbl (context)
heavy_share = np.clip(0.30 - 0.03 * (crack - 18.0) + rng.normal(0, 0.05, n), 0.05, 0.55)
light_share = rng.uniform(0.20, 0.40, n)
throughput = rng.uniform(170.0, 240.0, n)   # kb/d through the crude unit
cargoes = rng.integers(2, 9, n)             # spot crude cargoes bought per month
unit_mode = rng.choice(["max_gasoline", "max_distillate"], n)
heavy_gain = pd.Series(refinery).map({"north": 4.0, "coast": 6.0, "inland": 1.5}).to_numpy()
distillate = (unit_mode == "max_distillate").astype(float)
margin = (2.0 + 0.55 * crack + 0.35 * diff * heavy_share / 0.3 + heavy_gain * heavy_share
          + 1.5 * light_share + 0.03 * throughput - 0.0015 * (throughput - 215.0) ** 2
          - 0.12 * cargoes + 0.8 * distillate + rng.normal(0, 0.4, n))   # $/bbl
sulphur = (6.0 + 28.0 * heavy_share + 0.015 * throughput + 1.5 * distillate
           + rng.normal(0, 0.5, n))                                     # ppm in diesel pool
refinery_data = pd.DataFrame({
    "refinery": refinery, "margin": margin, "sulphur": sulphur, "crack": crack,
    "diff": diff, "heavy_share": heavy_share, "light_share": light_share,
    "throughput": throughput, "cargoes": cargoes, "unit_mode": unit_mode})

formula = ("margin ~ crack + diff + heavy_share + light_share + throughput"
           " + cargoes + unit_mode")
margin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(refinery_data)
baseline = {"crack": 18.0, "diff": 6.0, "heavy_share": 0.30, "light_share": 0.30,
            "throughput": 200.0, "cargoes": 5, "unit_mode": "max_gasoline"}
print(refinery_data.shape)
print(round(margin_fit.predict(pd.DataFrame([baseline]))[".pred"].iloc[0], 3))
```

```text
(360, 10)
19.994
```

The baseline month runs 200 kb/d with 30% heavy crude and 30% light crude. The fit predicts a margin of 19.994 $/bbl for it.

## The crude slate budget

Crude intake comes in 3 grades: heavy, light, and a medium sour grade that fills whatever is left. The medium grade is bought on a term contract, and the refinery has to take at least 30% of intake from it. So heavy and light together can't pass 70%.

That's a linear constraint. Its `coef` dict gives a weight for each column, and `ub` is the ceiling on the weighted sum:

```python
dv_slate = {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40), "throughput": (170.0, 240.0)}
slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}   # medium sour is the rest

def show(res):
    print({k: round(v, 3) for k, v in res.best_inputs.items()})
    print("predicted", round(res.predicted, 3), "| improvement", round(res.improvement, 3),
          "|", res.method, "| n_evals", res.n_evals, "| converged", res.converged)

free = optimize_inputs(margin_fit, baseline, dv_slate)
budget = optimize_inputs(margin_fit, baseline, dv_slate, constraints=slate)
show(free)
show(budget)
```

```text
{'heavy_share': 0.55, 'light_share': 0.4, 'throughput': 240.0}
predicted 25.306 | improvement 5.312 | linprog | n_evals 2 | converged True
{'heavy_share': 0.5, 'light_share': 0.2, 'throughput': 240.0}
predicted 24.11 | improvement 4.116 | linprog | n_evals 2 | converged True
```

Without the budget, every lever runs to the top of its range: 55% heavy plus 40% light is 95% of intake, which leaves 5% for a grade the contract says must be at least 30%. The plan can't be run. With the budget, heavy stays high and light drops to its floor, and the predicted margin falls by about 1.2 $/bbl.

The figure below shows the budget as a line across the heavy and light plane.

![Filled contour map of predicted margin at 240 kb/d over heavy share and light share. A red line marks heavy plus light equal to 0.70 and the hatched region beyond it is infeasible. The baseline sits inside; the unconstrained answer at 0.55 heavy and 0.40 light lies in the infeasible region; the budgeted answer at 0.50 heavy and 0.20 light sits on the line.](../images/ch57_slate_feasible_region.png)

Why does heavy win the shared 70%? Look at the slopes:

```python
coefs = margin_fit.extract_outputs()[1].set_index("variable")["coefficient"]
print(coefs[["heavy_share", "light_share", "throughput"]].round(3))
```

```text
variable
heavy_share    10.298
light_share     3.405
throughput      0.060
Name: coefficient, dtype: float64
```

A full unit of heavy share is worth 10.298 $/bbl in the fit, and a full unit of light is worth 3.405. Each percentage point of the budget buys about 0.103 $/bbl spent on heavy and 0.034 spent on light. So the solver gives light its 20% floor and hands the remaining 50 points to heavy, which happens to sit just under heavy's own ceiling of 55%.

For the modeller, this is a linear program. The fit is `linear_reg`, so the predicted margin is affine in the levers:

$$\hat{y}(x) = \beta_0 + \beta_h x_h + \beta_\ell x_\ell + \beta_t x_t + \text{(terms held at baseline)}$$

and the search solves

$$\max_x \; \hat{y}(x) \quad \text{s.t.} \quad x_h + x_\ell \le 0.70, \quad 0.05 \le x_h \le 0.55, \quad 0.20 \le x_\ell \le 0.40, \quad 170 \le x_t \le 240.$$

`method` reads `linprog` because the library measured the slopes with `predict()`, found them constant, and passed the problem to SciPy's `linprog`. `n_evals` is 2 because it counts the rows logged to `history`, one at the baseline and one at the answer; the slope probes aren't logged. Chapter 113 covers how that check works.

### Negative weights and floors

A weight can be negative, which lets you write a limit on the gap between two columns. Say the gasoline pool needs at least as much light crude as heavy crude. That's `light_share - heavy_share >= 0`, or with the signs flipped, `heavy_share - light_share <= 0`:

```python
sweet = {"coef": {"heavy_share": 1.0, "light_share": -1.0}, "ub": 0.0}
show(optimize_inputs(margin_fit, baseline, dv_slate, constraints=sweet))
```

```text
{'heavy_share': 0.4, 'light_share': 0.4, 'throughput': 240.0}
predicted 23.761 | improvement 3.767 | linprog | n_evals 2 | converged True
```

Heavy can't pass light, light can't pass 40%, so both stop at 40%. You could also write it with `"lb": 0.0` and the weights reversed; `lb` is the floor on the weighted sum, `ub` the ceiling, and you can set either or both.

## Stacking a throughput cap

A list of constraints means all of them. Suppose the crude unit's furnace is due for a clean and the engineers want it held at 225 kb/d this month. A constraint with a single column is a bound in disguise, and it stacks with the budget:

```python
furnace = {"coef": {"throughput": 1.0}, "ub": 225.0}
show(optimize_inputs(margin_fit, baseline, dv_slate, constraints=[slate, furnace]))
```

```text
{'heavy_share': 0.5, 'light_share': 0.2, 'throughput': 225.0}
predicted 23.211 | improvement 3.217 | linprog | n_evals 2 | converged True
```

The slate answer doesn't move, and throughput stops at 225. The cost of the cap is the throughput slope times 15 kb/d: 0.0599 × 15 ≈ 0.90 $/bbl, which matches 24.110 - 23.211.

> **Tip:** For a one-off cap like this, tightening the lever's own range to `(170.0, 225.0)` does the same job. Use a constraint when the cap is a separate business rule you want to switch on and off without touching `decision_vars`.

### Constraints that name a context column

A linear constraint can name a column you aren't searching. The search reads it from the baseline (or from `fixed=`, if you pinned it there) and moves its contribution onto the constant side.

Here's an artificial case that makes the arithmetic visible. Add 0.01 × `diff` to the budget and raise the ceiling by the same amount. With `diff` held at 6.0, that's 0.06 on each side:

```python
with_diff = {"coef": {"heavy_share": 1.0, "light_share": 1.0, "diff": 0.01}, "ub": 0.76}
show(optimize_inputs(margin_fit, baseline, dv_slate, constraints=with_diff))
```

```text
{'heavy_share': 0.5, 'light_share': 0.2, 'throughput': 240.0}
predicted 24.11 | improvement 4.116 | linprog | n_evals 2 | converged True
```

Same answer as the plain budget, still solved by `linprog`. In practice you'd use this for limits that scale with the market, such as a heavy-crude allowance that loosens when the light-heavy differential widens. Change `diff` with `fixed=` and the effective ceiling moves with it.

## The coker as a callable

The coker processes the heavy residue left after distillation. Its limit is in barrels a day of heavy crude, which is heavy share times throughput. Call it 60 kb/d of heavy crude.

That's a product of two levers, and no `coef` dict can write a product.

So you write it as a function. A callable constraint takes the candidate row as a dict and returns a number; the row is feasible when the number is zero or below:

$$g(x) = x_h \cdot x_t - 60 \le 0$$

```python
coker = lambda row: row["heavy_share"] * row["throughput"] - 60.0   # heavy crude kb/d <= 60
print(coker(baseline))

coked = optimize_inputs(margin_fit, baseline, dv_slate, constraints=[slate, coker], seed=11)
show(coked)
best = coked.best_inputs
print("heavy kb/d at the answer:", round(best["heavy_share"] * best["throughput"], 3))
```

```text
0.0
{'heavy_share': 0.25, 'light_share': 0.4, 'throughput': 240.0}
predicted 22.216 | improvement 2.223 | differential_evolution+polish | n_evals 341 | converged False
heavy kb/d at the answer: 59.998
```

The baseline sits right on the limit (30% of 200 kb/d is 60 kb/d). The answer trades: throughput goes to 240, so heavy share has to come down to 25% to keep heavy crude at 60 kb/d, and the 15 points freed from heavy go to light, which reaches its 40% ceiling. The margin gain shrinks from 4.116 to 2.223 $/bbl.

The figure below draws the coker limit and where the search ended up.

![Filled contour map of predicted margin over heavy share and throughput with light share at 0.40. A curved red line marks heavy share times throughput equal to 60 kb/d; the hatched region beyond it is infeasible. The baseline sits on the curve and the callable-constrained answer sits at 0.25 heavy and 240 kb/d, also on the curve.](../images/ch57_coker_curve.png)

Three things changed in the output, and each one comes from the callable.

`method` reads `differential_evolution+polish`. The library takes the exact linear path only when there are no callable constraints, because it can't read the shape of a Python function. So the search ran SciPy's differential evolution and then a local polish.

`n_evals` is 341, up from 2. Every candidate the evolutionary search tried is one `predict()` call.

`converged` is `False`. On this path it's the evolution's own success flag (`py_optimize/search.py:520`), which is false when the population hasn't settled within the iteration budget. A 5-fold budget doesn't change the answer:

```python
bigger = optimize_inputs(margin_fit, baseline, dv_slate, constraints=[slate, coker],
                         seed=11, max_evals=1000)
show(bigger)
```

```text
{'heavy_share': 0.25, 'light_share': 0.4, 'throughput': 240.0}
predicted 22.216 | improvement 2.223 | differential_evolution+polish | n_evals 1133 | converged False
```

The same point to 3 decimals, with 1133 evaluations and still `converged=False`. The most likely reason is that the answer sits on the edge of a penalty, where the objective jumps, so the population never quite agrees on the last few decimals. Read `converged=False` as "check this" and then check it: the heavy kb/d sits at the limit, and a bigger budget lands on the same row.

The figure below sets the five answers from this chapter side by side. Each added limit lowers the best margin, and the 25.306 plan with no limits is the one the plant can't run.

![Horizontal bars of predicted margin: no limits 25.306, slate budget 24.110, heavy at most light 23.761, slate plus furnace cap 23.211 and slate plus coker limit 22.216 dollars per barrel, each labelled with its gain over the 19.994 baseline.](../images/ch57_constraint_cost.png)

### How the penalty works

Inside the search, each candidate gets a **violation**: the sum of how far it breaks each constraint. For a linear constraint that's the distance past `lb` or `ub`. For a callable it's `g(row)` when that is positive, and zero otherwise.

A callable that returns `NaN` or infinity counts as a violation of 1,000,000 (`py_optimize/constraints.py:81-82`).

Differential evolution minimises

$$-\text{score}(x) + 10^6 \cdot \text{violation}(x)$$

(`py_optimize/search.py:415`). A row that breaks the coker by 1 kb/d pays a million, so no plausible margin gain makes it worth it. And bounds are a third mechanism: every candidate vector is projected back inside each lever's range before it's scored, so a lever never leaves its box.

| Limit | How you write it | How the search enforces it |
|---|---|---|
| Lever range | `decision_vars` | projection onto the range |
| Linear | `{"coef": ..., "lb": ..., "ub": ...}` | exact LP rows when the fit is affine, penalty otherwise |
| Callable | `g(row) <= 0` | penalty, and forces the evolutionary search |

### Linearise when you can

The coker is a product only because both factors are levers. If the plan fixes throughput at 240 kb/d, the coker becomes `240 × heavy_share <= 60`, which is linear. Here are both versions with throughput held by `fixed=`:

```python
dv_shares = {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40)}
coker_240 = {"coef": {"heavy_share": 240.0}, "ub": 60.0}
as_dict = optimize_inputs(margin_fit, baseline, dv_shares, constraints=[slate, coker_240],
                          fixed={"throughput": 240.0})
as_fn = optimize_inputs(margin_fit, baseline, dv_shares, constraints=[slate, coker],
                        fixed={"throughput": 240.0}, seed=11)
show(as_dict)
show(as_fn)
print("baseline_predicted", round(as_dict.baseline_predicted, 3))
print(as_dict.warnings[0])
```

```text
{'heavy_share': 0.25, 'light_share': 0.4}
predicted 22.216 | improvement -0.174 | linprog | n_evals 2 | converged True
{'heavy_share': 0.25, 'light_share': 0.4}
predicted 22.216 | improvement -0.174 | differential_evolution+polish | n_evals 300 | converged False
baseline_predicted 22.391
The baseline row violates the constraints (total violation 12), so improvement is measured from an infeasible baseline.
```

Same row, 2 evaluations against 300, and the linear version reports `converged=True` where the callable version reports `False`. If a limit is linear in the levers you're searching, write it as a dict.

Look at the improvement, though. It's negative.

With `fixed={"throughput": 240.0}` the baseline row is scored at 240 kb/d and 30% heavy, which is 72 kb/d of heavy crude, 12 past the coker limit.

The baseline breaks the constraint and scores higher than any feasible plan, so the best the search can do is a loss. The library checks the baseline row against the constraints, and the first warning says the improvement is measured from an infeasible baseline.

> **Warning:** `baseline_predicted` and `improvement` are measured from the baseline row as given, feasible or not. The warning flags an infeasible baseline but doesn't change the numbers. When a constraint is new, read the warnings before you report the improvement.

## Reading feasibility in history

Every row the search scores lands in `history`, with two columns about constraints. `violation` is the summed breach for that row, and `feasible` is true when the violation is at most 1e-7 and the prediction is finite.

```python
hist = coked.history
print(hist.columns.tolist())
print(hist["feasible"].value_counts())
cols = ["eval", "feasible", "violation", "predicted", "heavy_share", "light_share", "throughput"]
print(hist.sort_values("violation", ascending=False)[cols].head(3).round(3).to_string(index=False))
print(hist[hist["feasible"]].sort_values("predicted", ascending=False)[cols].head(3)
      .round(3).to_string(index=False))
```

```text
['eval', 'feasible', 'violation', 'predicted', 'objective', 'heavy_share', 'light_share', 'throughput']
feasible
True     248
False     93
Name: count, dtype: int64
 eval  feasible  violation  predicted  heavy_share  light_share  throughput
  201     False     71.634     25.239         0.55          0.4     238.881
  198     False     71.634     25.239         0.55          0.4     238.881
  200     False     71.634     25.239         0.55          0.4     238.881
 eval  feasible  violation  predicted  heavy_share  light_share  throughput
  335      True        0.0     22.216         0.25          0.4       240.0
  338      True        0.0     22.216         0.25          0.4       240.0
  340      True        0.0     22.216         0.25          0.4       240.0
```

About a quarter of the coker search was spent on rows the plant couldn't run. The worst of them is the unconstrained answer again, 55% heavy at nearly full throughput, which breaks the budget by 0.25 and the coker by about 71.4 kb/d. Its predicted margin of 25.239 is higher than anything feasible, and that's the point of the penalty: the search saw it and threw it away.

The library picks the answer from the feasible rows only, when there are any, and among those takes the highest objective (`py_optimize/search.py:346-360`). The infeasible rows stay in `history` so you can see what the limits cost.

Plotting every row in `history` shows where the penalty did its work.

![Scatter of the 341 evaluations of the callable-constrained search in the heavy share and throughput plane: 248 feasible rows in green and 93 infeasible rows in red, split by the dashed coker limit curve, with the returned answer marked by a star at the top of the feasible side.](../images/ch57_search_history_feasibility.png)

> **Tip:** The gap between the best infeasible prediction and the best feasible one is a rough price for the constraints taken together. It's rough because the search spent most of its budget near the answer and sampled the infeasible corner only lightly.

## When nothing is feasible

Now set a limit no plan can meet. Heavy has a floor of 5% and light a floor of 20%, so their sum can't go below 25%. Ask for at most 10%:

```python
tight = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.10}
stuck = optimize_inputs(margin_fit, baseline, dv_slate, constraints=tight, seed=3)
show(stuck)
for w in stuck.warnings:
    print("-", w)
print("any feasible row:", stuck.history["feasible"].any())
```

```text
{'heavy_share': 0.05, 'light_share': 0.2, 'throughput': 240.0}
predicted 19.476 | improvement -0.518 | differential_evolution+polish | n_evals 273 | converged False
- The baseline row violates the constraints (total violation 0.5), so improvement is measured from an infeasible baseline.
- The linear constraints admit no point inside the bounds, so the exact linear program has no solution.
- No expected signs were provided; optimisation used bounds and constraints only.
- No feasible candidate was evaluated; the returned row is the least violating point and converged is False.
any feasible row: False
```

The run doesn't raise. It returns a row, with `converged=False` and a warning that says no feasible candidate was evaluated.

That warning is the line to act on. A plan that breaks a hard limit is not a plan.

The first warning says the baseline breaks the limit too, by 0.5, so `improvement` is measured from a plan that can't run either. The second names the cause of the fallback: no point inside the lever ranges meets the limit, so the exact linear program has no solution and the evolutionary search ran instead.

The last warning says the returned row is the least violating point. Check that against `history`:

```python
row = stuck.best_inputs
print("returned row violation:", round(row["heavy_share"] + row["light_share"] - 0.10, 4))
print("smallest violation in history:", round(stuck.history["violation"].min(), 4))
least = stuck.history.loc[stuck.history["violation"].idxmin()]
print(least[["violation", "predicted", "heavy_share", "light_share"]].astype(float).round(3).to_dict())
```

```text
returned row violation: 0.15
smallest violation in history: 0.15
{'violation': 0.15, 'predicted': 18.313, 'heavy_share': 0.05, 'light_share': 0.2}
```

They match. The returned row sits at the 2 floors, 5% heavy and 20% light, and breaks the limit by 0.15, the smallest violation in `history`. When no row is feasible, the library sorts the infeasible rows by violation first and objective second (`py_optimize/search.py:358-359`), so it returns the row closest to meeting the limit.

So on an infeasible problem, ignore `improvement` and read the violation of `best_inputs`: 0.15 tells you how far the limit would have to move before any plan exists.

The figure below shows all 273 rows of that run. The violation never reaches zero, and the answer is the corner nearest the limit.

![Left: violation of each of the 273 evaluations, with a running minimum that flattens at 0.15, well above the dashed feasible line at zero. Right: the evaluations in the heavy share and light share plane coloured by violation, with the returned row at the 0.05 and 0.20 floors.](../images/ch57_infeasible_violation.png)

Forcing the exact solver says "no solution" directly:

```python
try:
    optimize_inputs(margin_fit, baseline, dv_slate, constraints=tight, method="linprog")
except ValueError as err:
    print(err)
```

```text
method='linprog' does not apply: The linear constraints admit no point inside the bounds, so the exact linear program has no solution.
```

The message names the empty feasible set. If you see it, add up your floors and ceilings before you suspect the model.

> **Note:** A callable that returns `NaN` makes every row infeasible in the same way, since each evaluation picks up the 1,000,000 violation. A callable that raises stops the run. A misspelt key raises `KeyError`, and any other exception, `ValueError` included, reaches you from the first row it fails on, which is the baseline when the callable fails everywhere. Test a new callable on the baseline before you search.

## Spec errors

Linear constraint dicts are checked before any prediction runs. Here are 5 broken ones:

```python
bad_specs = [
    {"coef": {"heavy_share": 1.0}},
    {"coef": {}, "ub": 0.7},
    {"coef": {"heavy_share": 1.0}, "lb": 0.6, "ub": 0.5},
    {"coef": {"sulfur_cap": 1.0}, "ub": 10.0},
    ("heavy_share", "<=", 0.5),
]
for spec in bad_specs:
    try:
        optimize_inputs(margin_fit, baseline, dv_slate, constraints=spec)
    except ValueError as err:
        print(err)
```

```text
linear constraint needs 'lb', 'ub', or both
linear constraint 'coef' must name at least one column
linear constraint has lb > ub (0.6 > 0.5)
linear constraint references columns that are not decision variables or baseline columns: ['sulfur_cap']
each constraint must be a callable g(row) <= 0 or a dict {'coef': {...}, 'lb': ..., 'ub': ...}
```

In order: a constraint with neither `lb` nor `ub` has nothing to enforce; an empty `coef` names no column; `lb` above `ub` can never hold; `sulfur_cap` isn't a lever, a baseline column or a `fixed` column; and a tuple is read as a list of constraints, whose first item, the string `"heavy_share"`, is neither a function nor a dict.

The last one catches people who expect a string mini-language. There isn't one. Write the dict.

Callables get no such check. The library can't inspect a function before calling it, so a callable's mistakes show up during the search, as in the note above.

> **Coming from R?** R users who've set up a linear program with `lpSolve` or `ROI` will know the matrix form `A x <= b`. Each `coef` dict here is one row of `A`, keyed by column name, and `lb`/`ub` are the two sides of `b`. Callables play the role of the nonlinear constraint functions you'd pass to `nloptr`.

## Summary

- A linear constraint is `{"coef": {column: weight}, "lb": ..., "ub": ...}` with at least one of `lb` and `ub`. Weights can be negative, and a column can be a context column held at the baseline or by `fixed=`.
- A callable constraint is a function of the row dict that must return 0 or below. Use it for products and ratios that no weighted sum can express.
- Lever ranges are enforced by projection. Linear constraints go into the exact LP when the fit is affine and into the penalty otherwise. Any callable sends the whole problem to the evolutionary search.
- On the coker run, `converged=False` came from the evolution's own flag. The answer sat on the limit and didn't move with 5 times the budget.
- If a limit is linear in the levers you're searching, write it as a dict: the coker at fixed throughput solved in 2 evaluations instead of 300.
- The baseline is checked against constraints. A baseline that breaks a new limit gives a negative `improvement` and a warning that says so.
- When nothing is feasible, the warning is reliable and the returned row is the least violating one. Its `violation` shows how far the limit is from reachable.

Chapter 113 opens up the choice between `linprog`, `milp` and the evolutionary search, and shows why the coker run left the exact path.

## Exercises

1. Add a floor to the slate budget, `"lb": 0.65`, and search with `objective="minimize"`. Which constraint binds now, and does the method change?
2. The coker limit rises to 66 kb/d after a turnaround. Rerun the callable search with `seed=11` and compare the heavy share and the margin with the 60 kb/d answer. How much margin is each extra kb/d of coker capacity worth here?
3. Write the coker as a ratio callable, `row["heavy_share"] - 60.0 / row["throughput"]`. Does the search return the same row? Compare `n_evals` and the violation values in `history` with the product form, and explain why the violations are on a different scale.
4. Use `fixed={"diff": 9.0}` with the `with_diff` constraint. What is the effective ceiling on heavy plus light, and how does the answer change?
5. Build a constraint set with no feasible row from the furnace cap and a throughput floor (`"lb"`) above it. Read the warnings, then find the smallest violation in `history` and say what it means for the plant.
6. Write a helper `check(baseline, constraints)` that returns the violation of the baseline row for a list of dict and callable constraints. Run it before each search in this chapter and say which baselines were infeasible.
