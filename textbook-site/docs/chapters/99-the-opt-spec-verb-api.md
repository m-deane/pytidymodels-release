# Chapter 125: Building an optimisation step by step with opt_spec

Chapter 110 (Choosing inputs for a fitted model) asked the prescriptive question: you have a fitted model and may choose some of its inputs, so which values, inside limits, give the best predicted outcome? It answered with one function call, `optimize_inputs`, and Chapters 111, 112, 113, 116, 117, 118 and 119 added arguments to that call.

`py_optimize` has a second way to state the same problem. `opt_spec(fit, ...)` starts a specification. `set_objective`, `add_decision`, `add_constraint`, `set_args` and `set_engine` each add one piece. `fit()` runs the search, and `tidy()` / `glance()` / `augment()` read the result. It is the pattern parsnip uses for models, applied to a search. Nothing new is solved: `fit()` calls the function entry points you already know.

Use the verb API when a problem is built up in stages, when several variants share a base (same levers, different limits or solvers), or when you want the problem to be an object you can pass around before running it. Use the functions when one call says it all.

## Learning Objectives

- Start a search with `opt_spec` and explain what the frozen `OptSpec` holds
- Use `set_objective`, `add_decision`, `add_constraint`, `set_args` and `set_engine` with their real parameters, and know what each one resets
- List the solver names with `list_engines()` and pick one for a linear, a curved and a horizon problem
- Show that a spec and `optimize_inputs` return the same answer for the same problem
- Read `tidy()`, `glance()` and `augment()` on the result
- Recognise what an infeasible problem returns, and which mistakes raise and which only warn

## Spec, verbs, fit, read

The table sets the two grammars side by side. The right-hand column is the subject of this chapter.

| Stage | A model (parsnip) | A search (`py_optimize`) |
|---|---|---|
| Start a specification | `linear_reg()` | `opt_spec(fit, baseline=..., decision_vars=...)` |
| Add to it; each verb returns a new object | `.set_engine("sklearn")`, `.set_args(...)` | `.set_objective(...)`, `.add_decision(...)`, `.add_constraint(...)`, `.set_args(...)`, `.set_engine(...)` |
| Run it | `.fit(data, formula)` | `.fit()` |
| Read the result as tables | `fit.extract_outputs()` | `result.tidy()`, `result.glance()`, `result.augment()` |

Two differences matter. `OptSpec.fit()` takes no arguments, because the fitted model, the baseline and the levers are already in the spec. And `set_engine` on an `OptSpec` picks the *solver* that searches the levers. It does not touch the model engine of the stored fit.

The vocabulary is Chapter 110's. A *decision variable* (or lever) is an input the search may change. The *baseline* is the row the search starts from; every column that is not a lever keeps its baseline value and is *context*. The *objective* is what to do with the prediction.

## A fitted model to search

A shop sets a price and a promotion budget each week. Demand and staffing are given. The data are synthetic and seeded. Sales rise with promotion at a falling rate: the generator has a `promo ** 2` term, so the true response peaks at a promotion of 20. The block fits two workflows on the same data. `shop_fit` is linear in every column. `curved_fit` adds `I(promo**2)` and so can see the peak.

```python
# FENCE-99-01
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-01", globals())
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import opt_spec, OptSpec, optimize_inputs

rng = np.random.default_rng(99)
n = 240
shop = pd.DataFrame({"demand": rng.normal(100, 10, n), "price": rng.uniform(8, 14, n),
                     "promo": rng.uniform(0, 30, n), "staff": rng.integers(2, 9, n)})
shop["sales"] = (40 + 0.9 * shop["demand"] - 6.0 * shop["price"] + 1.6 * shop["promo"]
                 - 0.04 * shop["promo"] ** 2 + 2.5 * shop["staff"] + rng.normal(0, 3, n))
shop_fit = (workflow().add_formula("sales ~ demand + price + promo + staff")
            .add_model(linear_reg()).fit(shop))
curved_fit = (workflow().add_formula("sales ~ demand + price + promo + I(promo**2) + staff")
              .add_model(linear_reg()).fit(shop))
baseline = {"demand": 100.0, "price": 11.0, "promo": 10.0, "staff": 5}
levers = {"price": (8.0, 14.0), "promo": (0.0, 30.0)}
coefs = shop_fit.extract_outputs()[1].set_index("variable")["coefficient"]
print(coefs.round(4).to_dict())
print(round(shop_fit.predict(pd.DataFrame([baseline]))[".pred"].iloc[0], 4))
```

```text
{'Intercept': 48.6676, 'demand': 0.8805, 'price': -6.0184, 'promo': 0.3407, 'staff': 2.5896}
86.868
```

The linear fit says a unit of price costs about 6 sales and a unit of promotion adds about 0.34. The baseline week predicts 86.868.

## Starting a spec with opt_spec

```python
# FENCE-99-02
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-02", globals())
import inspect
from py_optimize import OptimizeResult
print("opt_spec", inspect.signature(opt_spec))
for verb in ["set_objective", "add_decision", "add_constraint", "set_args", "set_engine", "fit"]:
    print(verb, inspect.signature(getattr(OptSpec, verb)))
for reader in ["tidy", "glance", "augment"]:
    print(reader, inspect.signature(getattr(OptimizeResult, reader)))
spec = opt_spec(shop_fit, baseline=baseline, decision_vars=levers)
print(type(spec).__name__, OptSpec.__dataclass_params__.frozen)
print(spec.objective, spec.target, spec.engine, spec.constraints, spec.shared_constraints)
print(spec.seed, spec.max_evals, spec.n_starts)
```

```text
opt_spec (fit: 'Any', *, baseline: 'Any' = None, decision_vars: 'Optional[Mapping[str, Any]]' = None, new_data: 'Any' = None) -> 'OptSpec'
set_objective (self, objective: 'str', *, target: 'Optional[float]' = None, desirabilities: 'Optional[Mapping[str, Any]]' = None, fits: 'Optional[Mapping[str, Any]]' = None) -> "'OptSpec'"
add_decision (self, name: 'str', bounds: 'Any') -> "'OptSpec'"
add_constraint (self, constraint: 'Any', *, shared: 'bool' = False) -> "'OptSpec'"
set_args (self, **kwargs: 'Any') -> "'OptSpec'"
set_engine (self, engine: 'str', *, seed: 'Optional[int]' = None, max_evals: 'Optional[int]' = None, n_starts: 'Optional[int]' = None) -> "'OptSpec'"
fit (self) -> 'OptimizeResult'
tidy (self) -> 'pd.DataFrame'
glance (self) -> 'pd.DataFrame'
augment (self) -> 'pd.DataFrame'
OptSpec True
maximize None auto () ()
None None None
```

These are the signatures the next sections use: the constructor, the five verbs and `fit` on `OptSpec`, and the three readers on `OptimizeResult`. In `opt_spec`, `fit` is the fitted workflow and is the only positional argument. `baseline` is a dict or a one-row DataFrame. `decision_vars` maps each lever to its bounds in any form Chapter 111 covers: `(low, high)`, `(low, high, "integer")`, a list of levels, or a dict. `new_data` is a horizon frame, used instead of `baseline` when the search is over a path (see "A horizon through the same verbs" below).

`opt_spec` validates nothing and runs nothing. It returns an `OptSpec`, a frozen dataclass, whose fields the last three lines print. A fresh spec already has an objective, `"maximize"`, and an engine, `"auto"`. So the shortest complete program is `opt_spec(...).fit()`. Because the spec is frozen, you cannot assign to a field (`spec.engine = "slsqp"` raises `FrozenInstanceError`, shown in the errors section); you call a verb and keep what it returns.

> **Warning:** Don't `print(spec)`. The dataclass repr includes the whole fitted workflow, training data and all. Print the fields you want.

## set_objective

`objective` is one of `"maximize"`, `"minimize"`, `"target"` or `"desirability"`. `"target"` needs `target=`, the prediction to aim for. `"desirability"` needs `desirabilities=` and `fits=` and hands the problem to `optimize_desirability` (Chapter 118); this chapter does not repeat that material.

```python
# FENCE-99-03
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-03", globals())
low = spec.set_objective("minimize").fit()
hit = spec.set_objective("target", target=100.0).set_engine("auto", seed=7).fit()
for name, res in [("minimize", low), ("target", hit)]:
    print(name, res.method, {k: round(v, 3) for k, v in res.best_inputs.items()},
          round(res.predicted, 4), res.converged)
print(spec.objective, spec.set_objective("target", target=100.0).set_objective("minimize").target)
```

```text
minimize linprog {'price': 14.0, 'promo': 0.0} 65.4059 True
target differential_evolution+polish {'price': 9.08, 'promo': 14.631} 100.0 True
maximize None
```

Minimising is exact on a linear fit: the highest price and no promotion. A target of 100 sales is reached by a search, since many lever pairs give 100; `converged` is `True` because the prediction is within `1e-06` of the target (`py_optimize.search.TARGET_TOLERANCE`). The last line shows two things. `spec` itself still says `"maximize"`: the verbs built new specs and left it alone. And `set_objective` replaces all of its fields each time, so calling it again without `target=` clears the target.

![Bar chart of predicted sales for the baseline (86.87 at price 11, promo 10) and for the recommendations under three objectives: minimize gives 65.41 at price 14 and promo 0, target gives 100.00 at price 9.08 and promo 14.63, and maximize gives 111.74 at price 8 and promo 30. A dashed line marks the target of 100.](../images/ch99_objectives.png)

Figure: the three results from the spec above next to the baseline prediction. Each bar is labelled with the lever values and the method that `fit()` used.

## add_constraint

Each call appends one constraint; call it once per limit. The accepted forms are the ones `optimize_inputs(constraints=...)` takes, covered in Chapter 112:

| Form | Meaning |
|---|---|
| `{"coef": {col: weight, ...}, "lb": ..., "ub": ...}` | linear: `lb <= sum(weight * row[col]) <= ub`; give `lb`, `ub` or both |
| a callable `g(row)` | feasible when `g(row) <= 0`; `row` is a dict of the candidate row |
| `{"type": "ramp", "column": ..., "max_delta": ...}` | path only: step-to-step change in one column |
| `{"type": "cumulative", "column": ..., "lb": ..., "ub": ...}` | path only: bound on the column's sum over the horizon |

The annotation says `Mapping`, but a callable is stored and passed through like a dict. `shared=True` puts the constraint in `shared_constraints` instead, a budget that all groups of a nested fit draw on; `fit()` then calls `optimize_shared` (Chapter 117 covers nested fits).

The shop's rule is that promotion may not exceed twice the price minus 4, written `promo - 2 * price <= -4`.

```python
# FENCE-99-04
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-04", globals())
rule = {"coef": {"promo": 1.0, "price": -2.0}, "ub": -4.0}
ruled = spec.add_constraint(rule)
print(len(spec.constraints), len(ruled.constraints))
free_result = spec.fit()
ruled_result = ruled.fit()
print(free_result.best_inputs, round(free_result.predicted, 4))
print(ruled_result.best_inputs, round(ruled_result.predicted, 4))
capped = spec.add_constraint(lambda row: row["promo"] * row["price"] - 120.0)
capped_result = capped.set_engine("slsqp").fit()
print(capped_result.method, {k: round(v, 4) for k, v in capped_result.best_inputs.items()},
      round(capped_result.predicted, 4), capped_result.converged)
```

```text
0 1
{'price': 8.0, 'promo': 30.0} 111.7368
{'price': 8.0, 'promo': 12.0} 105.6046
slsqp {'price': 8.0, 'promo': 15.0} 106.6266 True
```

Without the rule the search goes to the corner: lowest price, full promotion. With it, a price of 8 allows a promotion of 12 at most, and predicted sales fall from 111.737 to 105.605. One base spec gave both runs.

![Contour map of predicted sales over price from 8 to 14 and promo from 0 to 30, darkest at low price and high promo. A solid line marks the dict rule promo - 2 price <= -4 and a dashed curve marks the callable promo x price <= 120. Stars mark the recommendation with no constraint at price 8 and promo 30, with the dict rule at promo 12, and with the callable at promo 15. A dot marks the baseline at price 11 and promo 10.](../images/ch99_constraints.png)

Figure: `shop_fit` predictions over the two levers, with the three recommendations from the code above. Each constrained answer lies on its own boundary at the lowest price.

The last run uses a callable for a limit that isn't linear: spend, `promo * price`, capped at 120. A callable constraint rules out the exact linear program, which is why that run names a solver. Naming it is the next verb.

## set_engine

`engine` is a solver name. `list_engines()` returns the registered names; it lives in `py_optimize.engines` and is not exported from the package top level. The frame also has an `available` column, left out here because it depends on what is installed. The table after the output says how to choose.

```python
# FENCE-99-05
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-05", globals())
from py_optimize.engines import list_engines
print(list_engines()[["engine", "kind", "applies_to", "extra"]])
```

```text
                   engine      kind          applies_to     extra
0                    auto  dispatch                 any          
1  differential_evolution    search                 any          
2                 linprog     exact              linear          
3                    milp     exact      linear_integer          
4                   slsqp     local              smooth          
5            trust_constr     local              smooth          
6               tree_milp     exact  piecewise_constant          
7                  optuna    search                 any  optimize
8                     cma    search                 any  optimize
```

| Engine | Use it when |
|---|---|
| `auto` (default) | Always a reasonable start. It runs `linprog` or `milp` when the fit is a `linear_reg` whose prediction is affine in the levers, the objective is maximise or minimise and no constraint is a callable. Otherwise it runs the differential evolution search and says so in `warnings` |
| `linprog`, `milp` | You want the exact solver or an error, never a silent fallback. `milp` is for integer levers |
| `differential_evolution` | Curved or unknown surfaces, any constraint. Seed it. Costs hundreds of predictions |
| `slsqp`, `trust_constr` | Smooth surfaces. Local: fast, but they find the nearest optimum, not necessarily the best one |
| `tree_milp` | Tree and tree-ensemble fits, whose prediction is piecewise constant |
| `optuna`, `cma` | Optional searches from the `[optimize]` extra |

Chapter 113 treats exact against search in depth. The keyword arguments are passed to the entry point only when you set them: `seed` makes a search repeatable, `max_evals` (default 200 in `optimize_inputs`) is the evaluation budget the search is sized from, `n_starts` (default 8) sets the population size of the differential evolution search.

The curved fit shows the choice. Its prediction is not affine in `promo`, so `auto` falls back to the search.

```python
# FENCE-99-06
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-06", globals())
curved = opt_spec(curved_fit, baseline=baseline, decision_vars=levers)
for engine, knobs in [("auto", {"seed": 7}), ("slsqp", {}), ("linprog", {})]:
    try:
        res = curved.set_engine(engine, **knobs).fit()
        print(engine, "->", res.method, {k: round(v, 2) for k, v in res.best_inputs.items()},
              round(res.predicted, 3), res.n_evals, res.converged)
    except ValueError as exc:
        print(engine, "-> ValueError:", exc)
print(curved.set_engine("auto", seed=7).fit().warnings[0])
again = curved.set_engine("differential_evolution", seed=7, max_evals=600).set_engine("slsqp")
print(again.engine, again.seed, again.max_evals)
```

```text
auto -> differential_evolution+polish {'price': 8.0, 'promo': 20.07} 110.61 249 False
slsqp -> slsqp {'price': 8.0, 'promo': 20.07} 110.61 15 True
linprog -> ValueError: method='linprog' does not apply: it needs a linear_reg fit, objective 'minimize' or 'maximize', no callable constraints, and a prediction that is affine in the decision variables
The fitted prediction is not affine in the decision variables, so method='auto' used the heuristic search.
slsqp None None
```

Both solvers stop at a promotion of 20.07, the peak of the fitted curve, where the linear fit sent promotion to its upper bound. `slsqp` logged 15 candidates and the search 249. `linprog` refuses rather than return a wrong corner.

> **Note:** `converged` is `False` on the differential evolution run although it found the same point. For maximise and minimise, `converged` follows the solver's own success flag, and this search did not report success (`solver_success` is `False` on that result too). Chapter 113 explains how to judge such a run; comparing with a second solver, as here, is one way.

The last line of output shows that `set_engine` replaces all four of its fields, like `set_objective`. Calling it again drops the knobs you set before: the seed of 7 and the budget of 600 are gone.

## fit() and where it sends the problem

`OptSpec.fit()` takes no arguments and returns an `OptimizeResult`. It checks one thing itself, that `decision_vars` is set, and then calls one of the four function entry points. The first matching row wins:

| The spec has | `fit()` calls |
|---|---|
| `set_objective("desirability", ...)` | `optimize_desirability` |
| a constraint added with `shared=True` | `optimize_shared` |
| `new_data=` | `optimize_path` |
| none of these | `optimize_inputs` |

The spec's `engine` is passed as that function's `method=`. `set_args` carries the rest of the entry point's keywords: `group`, `fixed`, `expected_signs`, `reduce`, `weights`, `scorer`, `roll_forward`, `history`, `quantile`, `alpha` and `conf_level`. A name that already has a verb (`baseline`, `method`, `objective`, and the others in `grammar.py`) is refused at the `set_args` call. A name this route does not accept, such as `reduce` on a scalar `optimize_inputs` spec, is refused at `fit()`. Chapter 126 prints those messages.

The block states one problem both ways.

```python
# FENCE-99-07
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-07", globals())
by_verbs = (opt_spec(shop_fit, baseline=baseline, decision_vars=levers)
            .set_objective("maximize")
            .add_constraint(rule)
            .set_engine("auto")
            .fit())
by_function = optimize_inputs(shop_fit, baseline, levers, objective="maximize",
                              constraints=[rule], method="auto")
print(by_verbs.best_inputs == by_function.best_inputs)
print(by_verbs.predicted == by_function.predicted, by_verbs.method, by_function.method)
print(by_verbs.tidy().equals(by_function.tidy()))
print(by_verbs.glance().equals(by_function.glance()))
a = curved.set_engine("differential_evolution", seed=7).fit()
b = optimize_inputs(curved_fit, baseline, levers, method="differential_evolution", seed=7)
print(a.best_inputs == b.best_inputs, a.n_evals == b.n_evals)
```

```text
True
True linprog linprog
True
True
True True
```

The answers are identical, not merely close, because the spec made the same call. The last line shows the agreement holds for a seeded search on the curved fit too.

## Reading the result

Chapter 110 introduced `tidy()` and `glance()`. All three readers take no arguments. `tidy()` has one row per decision variable, with columns `variable`, `baseline` and `recommended`. `glance()` is one row for the run.

```python
# FENCE-99-08
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-08", globals())
print(by_verbs.tidy())
print(by_verbs.glance().round(4).to_string(index=False))
print(by_verbs.warnings)
```

```text
  variable  baseline  recommended
0    price      11.0          8.0
1    promo      10.0         12.0
 method  predicted  baseline_predicted  improvement  n_evals  converged  solver_success  n_warnings
linprog   105.6046              86.868      18.7367        2       True            True           1
['No expected signs were provided; optimisation used bounds and constraints only.']
```

Read `tidy()` as the instruction to the shop: cut price from 11 to 8 and raise promotion from 10 to 12. Context columns do not appear, since the search did not move them.

In `glance()`, `predicted` minus `baseline_predicted` is `improvement`. `n_evals` is 2 because the exact linear program logs only the baseline and the solution. `n_warnings` counts the entries of `result.warnings`; a 1 is normal, and it is the notice that no expected signs were declared (Chapter 116).

`augment()` has one row per candidate the search scored, in order.

```python
# FENCE-99-09
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-09", globals())
print(by_verbs.augment().round(4))
searched = curved.set_engine("auto", seed=7).fit().augment()
print(searched.shape, int(searched[".best"].sum()))
print(searched.loc[searched[".best"], [".eval", "price", "promo", ".pred"]].round(3))
```

```text
   .eval  price  promo     .pred  .objective  .violation  .feasible  .best
0      0   11.0   10.0   86.8680     86.8680         0.0       True  False
1      1    8.0   12.0  105.6046    105.6046         0.0       True   True
(249, 8) 1
     .eval  price  promo   .pred
203    203    8.0  20.07  110.61
```

`.eval` is the evaluation number and row 0 is always the baseline. The lever columns come next, then `.pred` (the prediction), `.objective` (the quantity being maximised, so its sign flips for a minimise run), `.violation` (total constraint violation, 0 when feasible), `.feasible` and `.best`. Exactly one row has `.best` true: the first row that matches the returned recommendation. On the searched run that is evaluation 203 of 249, which tells you the rest of the budget found nothing better.

![Left: scatter of the 249 evaluated price and promo pairs on the curved fit, coloured by prediction, dense along price 8 with a star at price 8.00 and promo 20.07. Right: the prediction of each evaluation in order with the best-so-far line, which reaches about 109 within 10 evaluations and 110.61 at evaluation 203.](../images/ch99_search_trace.png)

Figure: the `searched` frame that `augment()` returned for the curved fit. The search spends most of its evaluations near the low-price edge, and the `.best` row is evaluation 203.

## A horizon through the same verbs

Pass `new_data=` (a frame with one row per future step) instead of `baseline=` and `fit()` calls `optimize_path` (Chapter 110, "A path of decisions"). The levers are then chosen once per step and labelled `price[t=0]`, `price[t=1]` and so on in `best_inputs` and `tidy()`; `predicted` is the sum over the horizon. The verbs work unchanged, and `add_constraint` also takes the two path forms from the table above. One limit applies: `set_engine` accepts any registered name, but `optimize_path` refuses the five scalar-only engines (`slsqp`, `trust_constr`, `tree_milp`, `optuna`, `cma`) at `fit()`. The errors section shows the message.

## The optimiser never refits the model

`OptSpec.fit()` shares a name with `Workflow.fit()` and nothing else. It scores candidate rows through the stored fit's `predict()`. The block repeats Chapter 110's counting test on a spec: `Workflow.fit` and the fitted workflow's `predict` are patched to count calls while the search runs.

```python
# FENCE-99-10
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-10", globals())
from unittest import mock
from py_workflows import Workflow

coefs_before = curved_fit.extract_outputs()[1].copy()
real_predict = type(curved_fit).predict
with mock.patch.object(Workflow, "fit") as fit_calls, mock.patch.object(
        type(curved_fit), "predict", autospec=True, side_effect=real_predict) as predict_calls:
    recount = curved.set_engine("differential_evolution", seed=7).fit()
print(fit_calls.call_count, predict_calls.call_count >= recount.n_evals, recount.n_evals)
print(coefs_before.equals(curved_fit.extract_outputs()[1]), baseline)
```

```text
0 True 249
True {'demand': 100.0, 'price': 11.0, 'promo': 10.0, 'staff': 5}
```

No model fit, at least one `predict()` per logged candidate, and the coefficient table and the baseline dict are unchanged. The recommendation comes from the model that was reviewed.

## An infeasible problem

Suppose the constraints cannot all hold inside the bounds. The spec below demands a promotion of at least 40 when the bound stops at 30.

```python
# FENCE-99-11
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-11", globals())
impossible = spec.add_constraint({"coef": {"promo": 1.0}, "lb": 40.0}).set_engine("auto", seed=7)
stuck = impossible.fit()
print(stuck.tidy())
print(stuck.glance()[["method", "converged", "solver_success", "n_warnings"]])
for message in stuck.warnings:
    print("-", message)
print(round(stuck.augment()[".violation"].min(), 4), int(stuck.augment()[".feasible"].sum()))
```

```text
  variable  baseline  recommended
0    price      11.0          8.0
1    promo      10.0         30.0
                          method  converged  solver_success  n_warnings
0  differential_evolution+polish      False           False           4
- The baseline row violates the constraints (total violation 30), so improvement is measured from an infeasible baseline.
- The linear constraints admit no point inside the bounds, so the exact linear program has no solution.
- No expected signs were provided; optimisation used bounds and constraints only.
- No feasible candidate was evaluated; the returned row is the least violating point and converged is False.
10.0 0
```

Nothing is raised. `fit()` returns a result whose `tidy()` looks like any other, so the recommendation table alone will not tell you. The evidence is elsewhere: `converged` is `False`, the warnings say the linear constraints admit no point and that the returned row is the least violating one, and no row of `augment()` is feasible (the last line: the smallest violation is 10, the gap between 30 and 40, and 0 feasible rows).

> **Warning:** Check `glance()["converged"]` and `result.warnings` before acting on `tidy()`. An infeasible problem returns a least-violating point and raises no error.

## What raises, and what only warns

The block tries eleven wrong calls that raise. It then runs a misspelt lever, which does not raise, and a non-finite bound written first as a dict and then as a tuple.

`set_objective` and `set_engine` check their own arguments when called. `add_constraint` checks nothing. Everything about levers, bounds and constraints is checked later, inside `fit()`, by the entry point.

```python
# FENCE-99-12
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/99-the-opt-spec-verb-api.md", "FENCE-99-12", globals())
def attempt(label, thunk):
    try:
        thunk()
        print(label, "-> no error")
    except Exception as exc:
        print(label, "->", type(exc).__name__ + ":", exc)

def with_levers(decision_vars):
    return opt_spec(shop_fit, baseline=baseline, decision_vars=decision_vars).fit()

attempt("assign to a field", lambda: setattr(spec, "engine", "slsqp"))
attempt("target without target=", lambda: spec.set_objective("target"))
attempt("unknown objective", lambda: spec.set_objective("max"))
attempt("unknown engine", lambda: spec.set_engine("nelder_mead"))
attempt("no decision_vars", lambda: opt_spec(shop_fit, baseline=baseline).fit())
attempt("no baseline", lambda: opt_spec(shop_fit, decision_vars=levers).fit())
attempt("low > high", lambda: with_levers({"price": (14.0, 8.0)}))
attempt("constraint, no bound", lambda: spec.add_constraint({"coef": {"promo": 1.0}}).fit())
attempt("constraint, bad column",
        lambda: spec.add_constraint({"coef": {"promos": 1.0}, "ub": 20.0}).fit())
attempt("shared, single fit",
        lambda: spec.add_constraint({"coef": {"promo": 1.0}, "ub": 20.0}, shared=True).fit())
future = pd.DataFrame([baseline] * 3)
attempt("slsqp on a path", lambda: opt_spec(shop_fit, decision_vars=levers, new_data=future)
        .set_engine("slsqp").fit())
typo = with_levers({"pric": (8.0, 14.0)})
print(typo.tidy())
print(round(typo.improvement, 4), typo.converged)
print(typo.warnings[0])
attempt("dict, infinite high", lambda: with_levers({"price": {"low": 8.0, "high": np.inf}}))
odd = with_levers({"price": (8.0, np.inf)})
print(odd.tidy())
print(odd.warnings[0])
```

```text
assign to a field -> FrozenInstanceError: cannot assign to field 'engine'
target without target= -> ValueError: set_objective('target') requires target=
unknown objective -> ValueError: objective must be one of ('maximize', 'minimize', 'target', 'desirability'), got 'max'
unknown engine -> ValueError: unknown engine 'nelder_mead'. Registered engines: auto, differential_evolution, linprog, milp, slsqp, trust_constr, tree_milp, optuna, cma.
no decision_vars -> ValueError: decision_vars is required
no baseline -> TypeError: baseline must be a dict or a one-row DataFrame
low > high -> ValueError: decision variable 'price' has low > high (14.0 > 8.0)
constraint, no bound -> ValueError: linear constraint needs 'lb', 'ub', or both
constraint, bad column -> ValueError: linear constraint references columns that are not decision variables or baseline columns: ['promos']
shared, single fit -> ValueError: optimize_shared requires a nested fit with per-group models. Pass a fit from workflow().fit_nested(...).
slsqp on a path -> ValueError: method='slsqp' is only available for a scalar optimize_inputs search
  variable  baseline  recommended
0     pric      11.0         11.0
0.0 True
decision_vars names column(s) ['pric'] that are not in the fit's training data, so predict() does not read them and they cannot move the prediction. Check the spelling.
dict, infinite high -> ValueError: decision variable 'price' bounds must be finite, got (8.0, inf)
  variable  baseline  recommended
0    price       8.0          8.0
The baseline value 11.0 for 'price' is outside its decision bounds or levels, so baseline_predicted and improvement are scored at 8.0 instead.
```

Note what is absent from the errors. There is no "missing objective" error, because the default objective is `"maximize"`; the only objective errors are a `"target"` without `target=`, a `"desirability"` without `desirabilities=` and `fits=`, and an unknown name. And `add_constraint` raises nothing itself: a malformed constraint sits in the spec until `fit()`.

The misspelt search ran on a column the model does not read, found no improvement, reported `converged=True` and put the explanation in `warnings`. (Its `baseline` of 11.0 is the midpoint of the bounds, standing in for a column the baseline row does not have.) An improvement of exactly 0 is the cue to read the warnings.

The bound forms disagree. The dict with an infinite `high` raises. The tuple `(8.0, np.inf)` is read as a list of two categorical levels, 8.0 and infinity, and returns a result whose warning talks about levels. Always give finite bounds.

## Common mistakes

| Mistake | What happens | Do this instead |
|---|---|---|
| Calling a verb and discarding the result: `spec.add_constraint(rule)` on its own line | `spec` is unchanged (frozen); the constraint is lost without a message | `spec = spec.add_constraint(rule)`, or chain the verbs |
| `spec.engine = "slsqp"` | `FrozenInstanceError: cannot assign to field 'engine'` | `spec.set_engine("slsqp")` |
| `set_objective("target")` | `ValueError: set_objective('target') requires target=` | `set_objective("target", target=100.0)` |
| Calling `set_engine` twice to add a knob | The second call resets `seed`, `max_evals` and `n_starts` to `None` | Give the engine and all its knobs in one call |
| Misspelling a lever (`"pric"`) | No error; improvement 0 and a warning naming the column | Read `result.warnings`; check names against the training columns |
| An unsatisfiable constraint | No error; least-violating point, `converged=False` | Check `glance()` and `warnings` before `tidy()` |
| An unseeded search | Lever values differ from run to run | `set_engine(..., seed=7)` |
| `(8.0, np.inf)` as bounds | Read as two categorical levels, not as a range | Finite `(low, high)` |
| `set_engine("slsqp")` with `new_data=` | `ValueError: method='slsqp' is only available for a scalar optimize_inputs search` | `auto` or `differential_evolution` on a path |
| `set_engine("linprog")` on a curved fit | `ValueError: method='linprog' does not apply: ...` | `auto` (falls back to search) or `slsqp` |

## Summary

- `opt_spec(fit, *, baseline=None, decision_vars=None, new_data=None)` returns a frozen `OptSpec` with objective `"maximize"` and engine `"auto"`. It validates nothing.
- `set_objective(objective, *, target=None, desirabilities=None, fits=None)`, `add_constraint(constraint, *, shared=False)` and `set_engine(engine, *, seed=None, max_evals=None, n_starts=None)` each return a new spec. `set_objective` and `set_engine` replace all their fields; `add_constraint` appends.
- `fit()` routes to `optimize_desirability`, `optimize_shared`, `optimize_path` or `optimize_inputs` and returns that function's `OptimizeResult`. The same problem stated either way gives the identical result.
- `set_engine` names a solver from `list_engines()`. `auto` uses an exact linear program when it applies and a search when it doesn't; the scalar-only engines are refused on a path.
- `tidy()` is the recommendation (`variable`, `baseline`, `recommended`), `glance()` the one-row run summary, `augment()` every scored candidate with `.best` on one row.
- The model is never refit. An infeasible problem, a misspelt lever and a missing objective do not raise; the first two show up in `converged` and `warnings`, and the third means "maximise".

## Exercises

1. Build one base spec on `shop_fit` with the `rule` constraint. From it, derive three variants that cap promotion at 6, 9 and 12 with a further `add_constraint`, fit each, and stack their `glance()` rows into one frame. Which cap first changes the recommended price?
2. On `curved_fit`, run `set_engine("differential_evolution", seed=s)` for five seeds and compare the `.best` row of each `augment()`. How far apart are the recommended promotions, and how does that compare with the `slsqp` answer?
3. Reproduce the `capped_result` run with `optimize_inputs`, passing the callable through `constraints=`. Confirm that `best_inputs` match exactly.
4. Write a function `safe_recommendation(spec)` that fits a spec and returns `tidy()` only when `converged` is true and no warning mentions "least violating" or "not in the fit's training data", and raises otherwise. Test it on `impossible` and on the misspelt lever.

## Related chapters

Chapter 129 runs the same verbs on the bundled `refinery_margins` file and shows the verb chain returning the same answer as `optimize_inputs`. Chapter 131 lists the checks to run on a result before acting on it.
