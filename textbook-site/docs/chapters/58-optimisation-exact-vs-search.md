# Chapter 113: Exact solvers and search

Every run in the last 3 chapters printed a `method` field. Sometimes it said `linprog`, sometimes `milp`, and the coker run in Chapter 112 said `differential_evolution+polish` and took 341 evaluations where the others took 2.

That field tells you how the answer was found. And how it was found decides how much you can trust it.

For the planner, the short version is this. When the model is a straight line in every lever, the library solves the problem exactly: it reads the slopes, works out the best corner, and checks it with 2 predictions.

When the model bends, or the fit is a smooth GAM, there's no straight-line corner to read, so the library searches. A search spends a budget, can stop early, and reports whether the solver thought it had finished. An eligible tree is a third case: `auto` encodes its leaves and solves that program. Chapter 115 is the named solvers. Chapter 114 is how `surface_kind` labels the fit.

This chapter shows you how `method="auto"` makes that call, what moves it from one path to the other, and which 3 knobs (`n_starts`, `max_evals`, `seed`) control the search when it runs.

## Learning Objectives

- State the rules `method="auto"` follows: monotone bound, then linprog or milp, then differential evolution with polish
- Show the affine check at work on a linear formula, a quadratic term, a normalising recipe and a log recipe
- Compare a `linear_reg` fit with tree models and read a `tree_milp` result, including a tree that returns the baseline
- Set `n_starts`, `max_evals` and `seed`, and say what `converged` means for each path
- Force a method and read its refusal

## Two ways to find the best row

The data are the shared refinery scenario for this Part. They're **synthetic**: generated in code from a seeded random number generator so the method can be shown end to end. No number in this chapter describes a real refinery or a real market.

```python
# FENCE-58-01
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-01", globals())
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

The baseline month runs the crude unit at 200 kb/d and the fit predicts 19.994 $/bbl. The generator behind the data has margin peaking near 225 kb/d. `margin_fit` can't see that peak: it has one straight-line term in throughput.

So here are the two ways to find the best throughput.

**Exact.** If the prediction is `a + b * throughput`, the best throughput is whichever end of the range the sign of `b` points to. You need the slope, the bounds and nothing else. With several levers and linear constraints this becomes a linear program, which SciPy's `linprog` (or `milp`, for whole numbers) solves to optimality.

**Search.** If the prediction bends, the best point can sit anywhere inside the range. The library runs SciPy's `differential_evolution`: a population of candidate rows that breeds new candidates each generation and keeps the better ones.

Then a local "polish" tightens the winner: L-BFGS-B first, then a Nelder-Mead pass whose point is kept when it scores at least as well. Every candidate costs 1 call to `predict()`.

## How auto decides

`method="auto"` walks 4 rules in order and takes the first that applies. I've read them out of `py_optimize/optimize.py` and `py_optimize/linear_exact.py`:

| Step | Applies when | `method` reported |
|---|---|---|
| 1. Tree encoding | scalar search, objective maximize or minimize, an eligible tree or tree ensemble (`decision_tree`, `rand_forest`, `extra_trees`, `bag_tree`, or `boost_tree` on xgboost, lightgbm or catboost), no callable constraint, no categorical lever, no transformed column, at most 20,000 leaves and a solve inside 30 seconds | `tree_milp` |
| 2. Monotone bound | exactly 1 free continuous lever, no constraints, objective maximize or minimize, and a nonzero expected sign for that lever that the fit agrees with at the lower bound, the midpoint and the upper bound | `monotone_bound` |
| 3. Exact linear program | fit is `linear_reg`, objective maximize or minimize, no callable constraints, no lever pinned to one value (`low == high`, or a single level), categorical combinations at most 32, and the slopes measured at 2 interior points agree | `linprog`, `milp` or `enumeration` |
| 4. Search | everything else | `differential_evolution+polish`, `enumeration`, or `enumeration+differential_evolution+polish` |

```mermaid
flowchart TD
    S["method = auto"] --> A{"Eligible tree, scalar, no callable?"}
    A -->|"yes"| T["tree_milp"]
    A -->|"no"| B{"One free lever, nonzero expected sign, fit agrees?"}
    B -->|"yes"| M["monotone_bound"]
    B -->|"no"| C{"linear_reg, no callable, affine check passes?"}
    C -->|"yes"| L["linprog, milp or enumeration"]
    C -->|"no"| D["differential_evolution+polish or enumeration"]
```

*The four rules of the table above, tried top to bottom; the first that applies wins.*

Step 2 uses `expected_signs`, which Chapter 116 owns, and it probes the fit before it trusts the sign. This chapter leaves signs out, so step 2 never fires here.

Step 3 has one test that does most of the work: the affine check. The library doesn't read the formula or the coefficients. It calls `predict()`.

For each lever it moves the row a small step (5% of the range) at the 25% point of the range and again at the 75% point, and compares the 2 slopes. If they match within a tight tolerance (`1e-5` absolute plus `1e-4` relative), the prediction is treated as a straight line in that lever.

That design has a nice property. It doesn't care how the column reaches the model. A recipe step, a formula transform, a dummy encoding: if the end-to-end prediction is a straight line, the exact path runs.

> **Note:** "Affine" means a straight line with an intercept, `a + b * x`. A pure linear function has no `a`. The library's warning text uses the precise word.

## A curved throughput response

Add a squared throughput term so the fit can bend, then search the same lever on both fits:

```python
# FENCE-58-02
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-02", globals())
quad_fit = workflow().add_formula(formula + " + I(throughput**2)") \
    .add_model(linear_reg()).fit(refinery_data)
coefs = quad_fit.extract_outputs()[1].set_index("variable")["coefficient"]
print(coefs[["throughput", "I(throughput ** 2)"]].round(5))

lever = {"throughput": (170.0, 240.0)}
for name, fit in [("linear", margin_fit), ("quadratic", quad_fit)]:
    res = optimize_inputs(fit, baseline, lever, seed=1)
    print(name, res.method, round(res.best_inputs["throughput"], 3),
          round(res.predicted, 4), res.n_evals, res.converged)
    for w in res.warnings:
        print("   ", w)
```

```text
variable
throughput            0.65528
I(throughput ** 2)   -0.00145
Name: coefficient, dtype: float64
linear linprog 240.0 22.3906 2 True
    No expected signs were provided; optimisation used bounds and constraints only.
quadratic differential_evolution+polish 225.719 21.5214 151 True
    The fitted prediction is not affine in the decision variables, so method='auto' used the heuristic search.
    No expected signs were provided; optimisation used bounds and constraints only.
```

The linear fit goes to `linprog`, takes 2 evaluations (the baseline row and the solved corner) and answers 240 kb/d. That's the top of the box: a positive slope always runs to the upper bound.

The quadratic fit is still `linear_reg`, and it's linear in its coefficients. But it's curved in throughput, so the affine check fails and `auto` hands it to the search.

The warning says why. The search lands at 225.719 kb/d after 151 evaluations.

You can check that answer on paper. A parabola `b1 * x + b2 * x^2` peaks at `x = -b1 / (2 * b2)`:

```python
# FENCE-58-03
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-03", globals())
b1, b2 = coefs["throughput"], coefs["I(throughput ** 2)"]
print(round(-b1 / (2 * b2), 3))
```

```text
225.719
```

The search and the algebra agree to 3 decimal places. (Use the unrounded coefficients for this: 0.65528 / (2 x 0.00145) gives 225.96, because the second coefficient lost digits when it was rounded for printing.)

And the generator's true peak is 225, so the curved fit's answer is also the better one. The 240 kb/d corner from the straight line is where you end up when the model can't bend.

Chapter 119 comes back to what that costs once the box runs past the data.

> **Tip:** When the search and an exact answer are both available, as here, run both once. Agreement to the third decimal is a cheap check that the budget was big enough.

## The affine check by hand

Here's the same test the library runs, written out. Measure the slope over a 3.5 kb/d step (5% of the 70 kb/d range) at 187.5 kb/d and at 222.5 kb/d, the 25% and 75% points:

```python
# FENCE-58-04
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-04", globals())
def slope_at(fit, x, step=3.5):
    rows = pd.DataFrame([dict(baseline, throughput=x), dict(baseline, throughput=x + step)])
    pred = fit.predict(rows)[".pred"].to_numpy()
    return (pred[1] - pred[0]) / step

for name, fit in [("linear", margin_fit), ("quadratic", quad_fit)]:
    print(name, round(slope_at(fit, 187.5), 5), round(slope_at(fit, 222.5), 5))
```

```text
linear 0.05993 0.05993
quadratic 0.10587 0.00426
```

The linear fit gives 0.05993 at both points: about 6 cents a barrel per extra kb/d. The quadratic fit gives 0.10587 low down and 0.00426 near the top. Those differ by far more than the tolerance, so the problem goes to search.

The figure below shows the two slopes the check compares.

![Grouped bars of the slope of predicted margin at the 25 percent and 75 percent points of the throughput range. The linear fit has 0.05993 at both; the quadratic fit has 0.10587 at the lower point and 0.00426 at the upper point.](../images/ch58_affine_check_slopes.png)

A modeller might ask why the check samples 2 points and not the whole range. Two points is the cheapest test that catches curvature.

It can be fooled by a function that happens to have the same slope at exactly those 2 points and bends elsewhere (a cubic with a symmetric wiggle, say). For `linear_reg` formulas built from the usual transforms that's rare, and the check costs 2 `predict()` calls plus 2 more per lever.

## Recipes that keep or break linearity

A recipe sits between the raw columns and the model. Some steps keep the prediction a straight line in the raw lever; others don't. The affine check doesn't need to know which is which, because it measures.

```python
# FENCE-58-05
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-05", globals())
from py_recipes import recipe

train = refinery_data.drop(columns=["refinery", "sulphur"])
recipes = {
    "normalize": recipe(train, formula).step_normalize(["throughput", "crack"]),
    "log": recipe(train, formula).step_log(["throughput"], inplace=True),
}
for name, rec in recipes.items():
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    res = optimize_inputs(fit, baseline, lever, seed=1)
    print(f"{name:9s} {res.method:30s} {res.best_inputs['throughput']:.3f} "
          f"{res.predicted:.4f} {res.n_evals} {res.converged}")
```

```text
normalize linprog                        240.000 22.3906 2 True
log       differential_evolution+polish  240.000 22.3151 247 False
```

`step_normalize` subtracts a mean and divides by a standard deviation. A straight line of a straight line is still a straight line, so the prediction in raw throughput is affine and the exact path gives the same 240 kb/d and 22.3906 as the plain formula.

`step_log` (with `inplace=True`, so the model sees log throughput in place of throughput) bends it. The search runs and finds 240 kb/d again, because log is increasing and the slope on log throughput is positive. But it spent 247 evaluations, and `converged` is `False`.

Here `False` means SciPy's differential evolution used every generation it was given without meeting its own stopping tolerance. The answer can still be right, and here it is. The polish step still pushed the winner onto the bound.

> **Warning:** A `converged` of `False` on the search path is a statement about the solver's stopping rule. Read `history` before you act on it, and rerun with a bigger `max_evals` if the best rows are still moving.

## Trees and forests

Tree models are step functions. The linear program never measures their slopes, because that path requires `model_type == "linear_reg"`. `auto` tries the leaf encoding first. Here's a 200-tree random forest and a depth-4 decision tree on the same lever:

```python
# FENCE-58-06
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-06", globals())
from py_parsnip import rand_forest, decision_tree

forest_fit = workflow().add_formula(formula) \
    .add_model(rand_forest(trees=200).set_mode("regression")).fit(refinery_data)
tree_fit = workflow().add_formula(formula) \
    .add_model(decision_tree(tree_depth=4).set_mode("regression")).fit(refinery_data)
for name, fit in [("forest", forest_fit), ("tree", tree_fit)]:
    res = optimize_inputs(fit, baseline, lever, seed=1)
    print(name, res.method, round(res.best_inputs["throughput"], 3),
          round(res.predicted, 4), res.n_evals, res.converged)
```

```text
forest tree_milp 225.669 21.2956 2 True
tree tree_milp 200.0 19.5959 2 True
```

The forest's answer is 225.669 kb/d, in 2 evaluations. It's averaging 200 step functions, each fitted to a bootstrap sample, and that average traces the hump in the generator closely enough to put the best leaf inside the range. Nothing in the forest was told about curvature. `tree_milp` picks the leaf; `predict()` scores the point.

The depth-4 tree also reports `tree_milp`, and it returns 200 kb/d, the baseline. Score a grid and see what the tree predicts:

```python
# FENCE-58-07
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-07", globals())
grid = pd.DataFrame([dict(baseline, throughput=t) for t in np.arange(170.0, 240.1, 10.0)])
grid["predicted"] = tree_fit.predict(grid)[".pred"].to_numpy()
print(grid[["throughput", "predicted"]].round(3).to_string(index=False))

hist = optimize_inputs(tree_fit, baseline, lever, seed=1).history
print(hist.groupby(hist["predicted"].round(3))["throughput"].agg(["min", "max", "count"]).round(1))
```

```text
 throughput  predicted
      170.0     18.171
      180.0     19.311
      190.0     19.596
      200.0     19.596
      210.0     19.596
      220.0     19.596
      230.0     19.596
      240.0     19.596
             min    max  count
predicted                     
19.596     189.7  200.0      2
```

The tree is flat at 19.596 from about 190 kb/d to the top of the range. `tree_milp` logged 2 rows, both on that plateau: the baseline at 200 kb/d and one other feasible point at 189.7. They tie. The reported row is the baseline, evaluation 0.

So the tree's answer is "no throughput in this range beats 200 kb/d". That's a fair report of what this tree believes. Whether you believe the tree is a modelling question: a depth-4 tree has at most 16 leaves to spend on 7 predictors, and the grid shows only 3 distinct predictions along this baseline's path through throughput.

The figure below puts all four fits side by side with the answer each one returned.

![Four small panels of predicted margin against throughput: the straight line with its linprog corner at 240 kb/d; the quadratic curve peaking at 225.7 kb/d; the random forest solved by tree_milp near 225.7 kb/d in 2 evaluations; and the depth 4 tree as a staircase whose tree_milp answer is the baseline at 200 kb/d. Each legend gives the method and the number of evaluations.](../images/ch58_four_fits_optima.png)

> **Coming from R?** In R you'd usually write this loop yourself, with `optim()` wrapped around `predict()`. The search path here is the same idea with the bounds, integer handling and logging done for you.

## Budget and seed

These 3 arguments only matter on the search path. The exact path ignores them.

- `n_starts` (default 8) is passed to SciPy as `popsize`. SciPy multiplies it by the number of levers to get the population.
- `max_evals` (default 200) sets the number of generations: `maxiter = max_evals // (n_starts * n_levers) - 1`, with a floor of 1.
- `seed` (default `None`) seeds the evolution.

For the one-lever problem that gives 24 generations of 8 candidates by default.

The design doc calls `max_evals` a target. It budgets the evolution and no generation is cut short, so it isn't a hard cap; the baseline row and the polish step evaluate on top of it, and SciPy adds its initial population. Here are 5 settings on `quad_fit`:

```python
# FENCE-58-08
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-08", globals())
runs = {"seed 1": dict(seed=1), "seed 2": dict(seed=2),
        "n_starts 4, max_evals 60": dict(n_starts=4, max_evals=60, seed=1),
        "max_evals 1000": dict(max_evals=1000, seed=1),
        "n_starts 20": dict(n_starts=20, seed=1)}
rows = []
for label, kw in runs.items():
    res = optimize_inputs(quad_fit, baseline, lever, **kw)
    rows.append({"run": label, "throughput": round(res.best_inputs["throughput"], 3),
                 "predicted": round(res.predicted, 4), "n_evals": res.n_evals,
                 "converged": res.converged})
print(pd.DataFrame(rows).to_string(index=False))
```

```text
                     run  throughput  predicted  n_evals  converged
                  seed 1     225.719    21.5214      151       True
                  seed 2     225.719    21.5214      167       True
n_starts 4, max_evals 60     225.719    21.5214      122       True
          max_evals 1000     225.719    21.5214      151       True
             n_starts 20     225.719    21.5214      247      False
```

Every run lands on 225.719 kb/d. A one-lever parabola is an easy problem, and the polish alone would finish it from almost any start.

Read the other columns. `max_evals=1000` used 151 evaluations, the same as the default, because the population settled and SciPy stopped on its tolerance before the generation cap. `n_starts=4, max_evals=60` used 122, about double its budget: the polish evaluations don't shrink with the budget. And `n_starts=20` reports `converged` `False`. With 20 candidates and 200 evaluations, `maxiter` drops to 9, and 9 generations wasn't enough for the population to settle, even though the polish took the winner to the right place.

So a bigger population isn't free. For a fixed `max_evals`, it trades generations for breadth. Raise both together if the problem has several bumps.

The figure below shows the table. The bars are the evaluations each run logged, and the label gives the throughput it returned.

![Bars of logged evaluations for five quadratic-fit search settings: seed 1 151, seed 2 167, n_starts 4 with max_evals 60 122, max_evals 1000 151 and n_starts 20 247. The last is red for converged False. Every bar returns 225.719 kb/d.](../images/ch58_budget_settings.png)

Then the seed:

```python
# FENCE-58-09
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-09", globals())
a = optimize_inputs(quad_fit, baseline, lever).best_inputs["throughput"]
b = optimize_inputs(quad_fit, baseline, lever).best_inputs["throughput"]
c = optimize_inputs(quad_fit, baseline, lever, seed=1).best_inputs["throughput"]
d = optimize_inputs(quad_fit, baseline, lever, seed=1).best_inputs["throughput"]
print(a == b, c == d)
print(abs(a - b) < 1e-3)
```

```text
False True
True
```

Two unseeded runs disagree in the fifth decimal place or beyond. Two runs with `seed=1` give the same number to the last bit.

For a report, a model card or a test, always pass a seed. The plant doesn't care about the fifth decimal of a kb/d, but a reviewer comparing 2 runs of your notebook will.

> **Tip:** On a hard problem, changing the seed is a cheap check. If seeds 1, 2 and 3 disagree on the recommended inputs by more than you'd round to, the budget is too small or the surface has several peaks of similar height.

The figure below shows where the 151 logged evaluations of the quadratic search fell.

![The fitted quadratic curve with the 151 logged evaluations of the differential evolution search as orange dots, sparse on the left and crowded around the peak, and a star at the answer of 225.719 kb/d.](../images/ch58_search_evaluations.png)

## What converged means on each path

`converged` reads the same in every result, but it's computed from different things. From `py_optimize/optimize.py`:

| Path | `converged` is `True` when |
|---|---|
| `linprog`, `milp` | the solver reported success and the solved row is feasible |
| `enumeration`, `monotone_bound` | always, unless the returned row breaks a constraint (the work is finite) |
| `differential_evolution+polish` | SciPy's differential evolution reported success and the returned row is feasible |
| `enumeration+differential_evolution+polish` | every inner differential evolution reported success and the returned row is feasible |
| any path, `objective="target"` | the prediction is within 1e-6 (relative) of the target and the returned row is feasible, whatever the solver reported |

The last row deserves a note. When categories are enumerated and a short evolution runs inside each one, `converged` is `True` only if every one of those evolutions reported success.

One short evolution that runs out of budget is enough to make it `False`. You'll see that in the next section.

The solver's own verdict is kept on the result as `solver_success`. For every objective except a target the two agree. For a target, `converged` asks whether the goal was met, so a search that lands on the target to 9 decimals is `converged` even when its evolution ran out of budget, and one that stops short of the target isn't.

## Forcing a method

`method` takes 9 names: `"auto"`, `"differential_evolution"`, `"linprog"`, `"milp"`, `"slsqp"`, `"trust_constr"`, `"tree_milp"`, `"optuna"` and `"cma"`. The last 5 run on a scalar `optimize_inputs` search. A horizon call (`optimize_path`, or `new_data` / `horizon` greater than 1) also rejects `method="milp"`. The message says the horizon solver is continuous and names `linprog`. Chapter 115 compares the scalar solvers. Chapter 148 prints the horizon refusal. Forcing a method is mostly useful for checking one path against the other. Here's the linear fit forced through the search:

```python
# FENCE-58-10
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-10", globals())
res = optimize_inputs(margin_fit, baseline, lever, method="differential_evolution", seed=1)
print(res.method, round(res.best_inputs["throughput"], 4), round(res.predicted, 4),
      res.n_evals, res.converged)
```

```text
differential_evolution+polish 240.0 22.3906 247 False
```

Same answer as `linprog`, 247 evaluations in place of 2, and `converged` is `False` under the default budget. The exact path is the better tool for this problem by every measure.

Now the 3-lever problem from Chapter 111, with integer cargoes and the unit mode as a category:

```python
# FENCE-58-11
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-11", globals())
mixed = {"throughput": (170.0, 240.0), "cargoes": (2, 8, "integer"),
         "unit_mode": ["max_gasoline", "max_distillate"]}
for m in ["auto", "differential_evolution"]:
    res = optimize_inputs(margin_fit, baseline, mixed, method=m, seed=7)
    print(res.method, res.best_inputs, round(res.predicted, 4), res.n_evals, res.converged)
```

```text
milp {'throughput': 240.0, 'cargoes': 2, 'unit_mode': 'max_distillate'} 23.6524 2 True
enumeration+differential_evolution+polish {'throughput': 240.0, 'cargoes': 2, 'unit_mode': 'max_distillate'} 23.6524 999 False
```

Both paths agree on the answer. The exact path solved one mixed-integer program per unit mode, 2 in all, and logged 2 rows. The forced search took 999 evaluations, 5 times the default `max_evals`, and reports `converged` `False` because at least one inner evolution ran out of budget before SciPy called it done.

Here's where they went. An integer lever whose range holds 32 values or fewer is enumerated, just like a category (`CATEGORICAL_ENUM_CAP = 32` in `py_optimize/search.py`). Cargoes 2 to 8 is 7 values, times 2 modes, so 14 combinations.

Each combination gets its own evolution over throughput, with a budget of `max(n_starts, max_evals // 14)` = 14 evaluations, which floors at 1 generation. Then each one is polished. Fourteen small searches with their own polish add up to 999.

That's the budget trap with categories: `max_evals` is spent per combination, and the polish cost is paid 14 times. If the product of levels goes above 32, the enumeration stops and the levels are encoded as integers inside one evolution, with the warning "Categorical combinations exceed the enumeration cap (32); levels are integer-encoded inside differential evolution."

### Refusals

Forcing an exact method on a problem it can't solve raises a `ValueError` with the reason. So does a bad argument:

```python
# FENCE-58-12
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-12", globals())
attempts = {
    "milp on a continuous lever": dict(fit=margin_fit, decision_vars=lever, method="milp"),
    "linprog on the curve": dict(fit=quad_fit, decision_vars=lever, method="linprog"),
    "unknown method": dict(fit=margin_fit, decision_vars=lever, method="simplex"),
    "float seed": dict(fit=margin_fit, decision_vars=lever, seed=1.5),
    "zero starts": dict(fit=margin_fit, decision_vars=lever, n_starts=0),
}
for label, kw in attempts.items():
    try:
        optimize_inputs(baseline=baseline, **kw)
    except ValueError as err:
        print(f"{label}: {err}")
```

```text
milp on a continuous lever: method='milp' does not apply to this problem (the exact solver would use 'linprog').
linprog on the curve: method='linprog' does not apply: it needs a linear_reg fit, objective 'minimize' or 'maximize', no callable constraints, and a prediction that is affine in the decision variables
unknown method: method must be one of ('auto', 'differential_evolution', 'linprog', 'milp', 'slsqp', 'trust_constr', 'tree_milp', 'optuna', 'cma'), got 'simplex'. method='auto' selects linprog or milp when the fitted prediction is affine in the decision variables.
float seed: seed must be an int or None, got 1.5
zero starts: n_starts must be an integer >= 1, got 0
```

The `milp` refusal is strict: the problem is solvable exactly, just by the other solver, and the message names it.

The `linprog` refusal lists every condition the exact path needs. The exact solver leaves no note for any of these cases, so the message can't name the one that failed. Here it's the last one, the affine check.

One forced method is allowed to report something else. A problem with only categorical levers on a linear fit is scored by trying each level, and `method="linprog"` accepts that:

```python
# FENCE-58-13
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-13", globals())
res = optimize_inputs(margin_fit, baseline,
                      {"unit_mode": ["max_gasoline", "max_distillate"]}, method="linprog")
print(res.method, res.best_inputs, round(res.predicted, 4))
```

```text
enumeration {'unit_mode': 'max_distillate'} 20.8976
```

### A pinned lever

The exact path leaves a note when it declines for a reason it knows. A lever whose bounds are equal is one of them:

```python
# FENCE-58-14
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-14", globals())
pinned = {"throughput": (170.0, 240.0), "cargoes": (5, 5, "integer")}
res = optimize_inputs(margin_fit, baseline, pinned, seed=1)
print(res.method, res.best_inputs, round(res.predicted, 4), res.n_evals, res.converged)
print(res.warnings[0])
```

```text
differential_evolution+polish {'throughput': 240.0, 'cargoes': 5} 22.3906 241 False
Decision variable(s) ['cargoes'] have a single allowed value, so the exact linear program does not apply. Pass them in fixed= instead to keep the exact solver.
```

The fit is affine in both levers. The exact path declined because `cargoes` has `low == high` (`py_optimize/linear_exact.py` hands the whole problem to the search when any lever is pinned like this), and the warning names the lever and the fix.

An infeasible linear problem from Chapter 112 gets its own note too, saying no point inside the bounds meets the constraints. The not-affine warning is kept for the case where no note applies, which on a `linear_reg` fit means the slope check failed.

As the warning says, put a lever you want held at one value in `fixed=` and the exact path comes back:

```python
# FENCE-58-15
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/58-optimisation-exact-vs-search.md", "FENCE-58-15", globals())
res = optimize_inputs(margin_fit, baseline, lever, fixed={"cargoes": 5})
print(res.method, res.best_inputs, round(res.predicted, 4), res.n_evals, res.converged)
```

```text
linprog {'throughput': 240.0} 22.3906 2 True
```

The figure below collects the evaluation counts from this chapter. `linprog`, `milp` and `tree_milp` log 2 rows. The search paths log 151 or more.

![Horizontal bars on a log scale of logged evaluations: linear fit 2, linear with step_normalize 2, step_log 247, quadratic 151, random forest 2, decision tree 2, linear forced search 247, three levers on auto 2, three levers forced search 999 and pinned cargoes 241. Exact paths are green and search paths are orange.](../images/ch58_evaluation_cost.png)

## Choosing in practice

For the planner, the rules of thumb fit in one list:

- A `linear_reg` workflow with straight-line terms and linear constraints gets the exact answer. You'll see `linprog` or `milp` and `n_evals` of 2.
- An eligible tree or forest on a scalar maximize or minimize is `tree_milp`, also 2 logged rows in the runs above.
- A curve, a log, a product of 2 levers, a callable constraint, or a GAM goes to search unless you name `slsqp` or `trust_constr` on a smooth scalar problem. Pass a seed and read `converged`.
- A search that reports `converged` `False` needs a look at `history`, then a rerun with a bigger `max_evals`.
- An exact answer on a linear fit is a corner of the box you drew. It's only as good as the bounds and the straight line.

That last point is why the quadratic fit matters here. The exact solver is exact about the model, and the model's straight line put the answer at 240 kb/d. The curved model, searched approximately, found 225.719, which is much closer to where the generator's margin peaks.

## Summary

- `method="auto"` tries a tree-leaf encoding first, then a monotone bound (one continuous lever with a declared sign and no constraints), then an exact linear program, then differential evolution with a local polish.
- The linear program needs a `linear_reg` fit, maximize or minimize, no callable constraints, no lever with equal bounds, and matching slopes at the 25% and 75% points of each lever's range. It checks `predict()`, so affine recipe steps such as `step_normalize` keep it and `step_log` or `I(x**2)` don't.
- An eligible tree or forest is `tree_milp`. The depth-4 tree still returned the baseline, because that point sits on the best flat stretch and ties keep the earliest row.
- `n_starts` sets the population, `max_evals` sets the generations through `max_evals // (n_starts * n_levers) - 1`, and the baseline row, the initial population and the polish add evaluations on top. Categories and short integer ranges are enumerated up to 32 combinations, each with its own search.
- `converged` reports the solver's success flag on the search path, including every inner evolution after enumeration, and is always `True` for pure enumeration with a feasible row. For `objective="target"` it reports whether the prediction is within 1e-6 (relative) of the target, and `solver_success` keeps the solver's own flag. Same `seed`, same answer; no seed, small differences between runs.
- Forced exact methods refuse problems they don't fit. A pinned lever or an empty feasible set gets its own note instead of the not-affine warning.

Chapter 116 brings in `expected_signs`: what the physics says each lever should do, how `sign_check` flags a move that disagrees, and the monotone bound that step 1 of the rules above uses.

## Exercises

1. Add `I(throughput**2)` and `I(heavy_share**2)` to the formula and search `heavy_share` and `throughput` together. Which `method` runs? Compare the answer with the vertex of each parabola, holding the other lever at its result.
2. Fit `margin ~ ... + crack:throughput` (an interaction with a context column) and search throughput alone. Does the exact path still run? Explain from the affine check, then change `crack` in the baseline and check again.
3. On `quad_fit`, run seeds 1 to 10 with `n_starts=2, max_evals=20`. How many distinct recommended throughputs do you get when you round to 2 decimals? How many runs report `converged` `True`?
4. Raise `tree_depth` to 8 and repeat the tree search. Does the tree still return the baseline? Score the same 10 kb/d grid to explain the answer.
5. Build a categorical lever with enough levels to break the enumeration cap (for example, combine `unit_mode` with an integer lever over a range of 20 values) and pass `method="differential_evolution"`. Read the warning and the `method`, then run the same problem with `method="auto"` and explain why the cap never comes up there, and compare `n_evals` with the 14-combination run above.
6. Write a helper that runs `optimize_inputs` twice, once with `method="auto"` and once with `method="differential_evolution"`, and reports the gap in `predicted`. Use it on `margin_fit`, `quad_fit` and `forest_fit`, and explain each gap.
