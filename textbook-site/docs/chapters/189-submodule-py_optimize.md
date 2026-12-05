# Chapter 177: py_optimize

`py_optimize` answers a prescriptive question about a model you have already fitted: which input values, inside bounds and constraints, give the best predicted outcome? It searches by calling `fit.predict()` on the stored fit and never refits. This page tours the API, runs the entry points on one country of the bundled `refinery_margins` file, and records what the search does and does not mean.

## Learning Objectives

- Place `py_optimize` in the stack and list its API from the code
- Run `optimize_inputs`, read the result tables, and add a constraint
- See which solver the package picks for a linear model and for a forest
- Build the same problem with the `opt_spec` verbs
- Optimise several responses at once with `optimize_desirability`, and a horizon with `optimize_path`
- Know the limits: extrapolation, corner solutions and the entry-point matrix

## Purpose and layer

`py_optimize` sits above `py_workflows`: it takes a `WorkflowFit` (or `ModelFit`), a baseline row, and decision variables with bounds, then searches. Everything that is not a decision variable stays at its baseline value. It is a search over a model, so the answer is only as good as the model in the region searched.

## Public API tour

```python
import inspect
import py_optimize as po
from py_optimize.engines import list_engines

for name in po.__all__:
    obj = getattr(po, name)
    params = ", ".join(inspect.signature(obj).parameters)
    print(f"{'class' if inspect.isclass(obj) else 'function':8s} {name}({params})"[:160])
print()
print("OptSpec verbs:", [m for m in ("add_decision", "add_constraint", "set_objective", "set_args", "set_engine", "fit") if hasattr(po.OptSpec, m)])
print("OptimizeResult readers:", [m for m in ("tidy", "glance", "augment", "path_table", "by_group", "to_dict") if hasattr(po.OptimizeResult, m)])
print()
print(list_engines().to_string(index=False))
```

```text
function optimize_inputs(fit, baseline, decision_vars, objective, target, constraints, fixed, method, n_starts, max_evals, seed, group, expected_signs, _score_f
function optimize_desirability(fits, desirabilities, baseline, decision_vars, weights, constraints, fixed, method, n_starts, max_evals, seed, group, expected_si
class    OptimizeResult(best_inputs, predicted, baseline_predicted, improvement, history, n_evals, converged, method, warnings, sign_check, by_group, best_path,
function optimize_path(fit, new_data, decision_vars, objective, reduce, target, constraints, fixed, method, n_starts, max_evals, seed, group, expected_signs, sc
function optimize_shared(fit, baseline, decision_vars, shared_constraints, objective, target, constraints, fixed, method, n_starts, max_evals, seed, expected_si
class    OptSpec(model, baseline, decision_vars, new_data, objective, target, constraints, shared_constraints, desirabilities, fits, engine, seed, max_evals, n_
function opt_spec(fit, baseline, decision_vars, new_data)

OptSpec verbs: ['add_decision', 'add_constraint', 'set_objective', 'set_args', 'set_engine', 'fit']
OptimizeResult readers: ['tidy', 'glance', 'augment', 'path_table', 'by_group', 'to_dict']

                engine     kind         applies_to    extra  available
                  auto dispatch                any                True
differential_evolution   search                any                True
               linprog    exact             linear                True
                  milp    exact     linear_integer                True
                 slsqp    local             smooth                True
          trust_constr    local             smooth                True
             tree_milp    exact piecewise_constant                True
                optuna   search                any optimize       True
                   cma   search                any optimize      False
```

| Entry point | Searches | Notes |
|---|---|---|
| `optimize_inputs(fit, baseline, decision_vars, ...)` | One baseline row | Nested fit: `group=` for one group, or omit to stack groups |
| `optimize_path(fit, new_data, decision_vars, ...)` | A horizon (`new_data`) | `reduce=` collapses the path; raw-path time series use `scorer="forecast"` |
| `optimize_desirability(fits, desirabilities, ...)` | Several responses | Weighted geometric mean of per-response ramps |
| `optimize_shared(fit, baseline, decision_vars, shared_constraints, ...)` | Groups sharing one budget | Needs a nested fit |
| `opt_spec(fit, ...)` | Builds an `OptSpec` | Verbs compose, `fit()` routes to one of the four above |

## Setup used below

Algeria's 192 monthly rows (2006-01 to 2021-12, dates unique). The model, a linear regression of `brent_cracking_nw_europe` on three inputs, is fitted on all but the last six months. The baseline is the last training row. The levers are `es_sider_cracking_med` and `urals_cracking_nw_europe`, bounded by the range seen in training; `brent` stays at its baseline value. This is a mechanical demonstration: a cracking margin is a market outcome, not something a refiner sets, and the search treats it as one only to show how the tool behaves.

## One baseline row

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_optimize as po

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
train, horizon = alg.iloc[:-6], alg.iloc[-6:]
f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}

print(lin.extract_outputs()[1][["variable", "coefficient"]].round(3).to_string(index=False))
print("baseline:", base)
print("bounds:", levers)

res = po.optimize_inputs(lin, base, levers, seed=1)
print("\nmethod:", res.method, "| solver_success:", res.solver_success, "| evaluations:", res.n_evals)
print("best inputs:", res.best_inputs)
print(f"predicted {res.predicted:.3f} vs baseline {res.baseline_predicted:.3f} (improvement {res.improvement:.3f})")
print(res.tidy().round(3).to_string(index=False))
print(res.glance().round(3).to_string(index=False))
print("warnings:", res.warnings)
```

```text
                variable  coefficient
               Intercept       -0.791
                   brent       -0.000
   es_sider_cracking_med        0.604
urals_cracking_nw_europe        0.338
baseline: {'brent': 73.07, 'es_sider_cracking_med': 2.47, 'urals_cracking_nw_europe': 1.94}
bounds: {'es_sider_cracking_med': (0.41, 13.64), 'urals_cracking_nw_europe': (-2.34, 12.8)}

method: linprog | solver_success: True | evaluations: 2
best inputs: {'es_sider_cracking_med': 13.64, 'urals_cracking_nw_europe': 12.8}
predicted 11.743 vs baseline 1.326 (improvement 10.417)
                variable  baseline  recommended
   es_sider_cracking_med      2.47        13.64
urals_cracking_nw_europe      1.94        12.80
 method  predicted  baseline_predicted  improvement  n_evals  converged  solver_success  n_warnings
linprog     11.743               1.326       10.417        2       True            True           1
warnings: ['No expected signs were provided; optimisation used bounds and constraints only.']
```

A linear model gives a linear program, so the package picks `linprog` and the answer sits on the bounds: the coefficients on both levers are positive (see the coefficient table), so both go to their upper limit. That is the correct maximum of the fitted model, and also a warning sign. The search has pushed the inputs to the edge of the data, where the model is least checked.

## Constraints and direction

A linear constraint is a dict `{"coef": {column: weight}, "ub": limit}`. Here the two levers must sum to at most 15:

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_optimize as po

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
train, horizon = alg.iloc[:-6], alg.iloc[-6:]
f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}

cap = {"coef": {"es_sider_cracking_med": 1.0, "urals_cracking_nw_europe": 1.0}, "ub": 15.0}
capped = po.optimize_inputs(lin, base, levers, constraints=cap, seed=1)
print("capped:", {k: round(v, 3) for k, v in capped.best_inputs.items()}, "->", round(capped.predicted, 3))
low = po.optimize_inputs(lin, base, levers, objective="minimize", seed=1)
print("minimise:", {k: round(v, 3) for k, v in low.best_inputs.items()}, "->", round(low.predicted, 3))
```

```text
capped: {'es_sider_cracking_med': 13.64, 'urals_cracking_nw_europe': 1.36} -> 7.875
minimise: {'es_sider_cracking_med': 0.41, 'urals_cracking_nw_europe': -2.34} -> -1.365
```

With the cap, the search spends the budget on the lever with the larger coefficient (`es_sider_cracking_med`, 0.604 against 0.338 for `urals_cracking_nw_europe` in the coefficient table above).

![Recommended values of two input levers for a maximise run, a capped run and a minimise run, against the baseline and the allowed range](../images/ch189_optimize_levers.png)

*`optimize_inputs` on a linear model for Algeria's rows of `refinery_margins.csv` (setup above). Unconstrained runs go to the bounds; the capped run keeps the two levers' sum under 15.*

## A non-linear model

A random forest is piecewise constant, so the package picks an exact tree solver rather than a smooth one.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_optimize as po

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
train, horizon = alg.iloc[:-6], alg.iloc[-6:]
f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}

rf = workflow().add_formula(f).add_model(pp.rand_forest(trees=100, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train)
rr = po.optimize_inputs(rf, base, levers, seed=1, max_evals=150)
print("method:", rr.method, "| evaluations:", rr.n_evals)
print({k: round(v, 3) for k, v in rr.best_inputs.items()})
print(f"predicted {rr.predicted:.3f} vs baseline {rr.baseline_predicted:.3f}")
```

```text
method: tree_milp | evaluations: 2
{'es_sider_cracking_med': 13.23, 'urals_cracking_nw_europe': 12.43}
predicted 10.217 vs baseline 1.323
```

The forest lands close to, but not on, the bounds (13.23 against 13.64, 12.43 against 12.8) and predicts 10.2 where the linear model predicts 11.7. A tree model is flat outside the range it saw, so it cannot extrapolate the way the linear model does. Compare the two answers before trusting either.

## The verb API

`opt_spec(fit, baseline=...)` starts a frozen `OptSpec`; each verb returns a new one. `set_engine` picks the solver and takes `seed`, `max_evals`, `n_starts`; `set_args` does not take `seed` (it tells you to use `set_engine`).

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_optimize as po

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
train, horizon = alg.iloc[:-6], alg.iloc[-6:]
f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}

spec = (
    po.opt_spec(lin, baseline=base)
    .add_decision("es_sider_cracking_med", levers["es_sider_cracking_med"])
    .add_decision("urals_cracking_nw_europe", levers["urals_cracking_nw_europe"])
    .add_constraint({"coef": {"es_sider_cracking_med": 1.0, "urals_cracking_nw_europe": 1.0}, "ub": 15.0})
    .set_engine("auto", seed=1)
)
print(type(spec).__name__)
out = spec.fit()
print({k: round(v, 3) for k, v in out.best_inputs.items()}, round(out.predicted, 3), out.method)
try:
    spec.set_args(seed=1)
except ValueError as exc:
    print("ValueError:", exc)
```

```text
OptSpec
{'es_sider_cracking_med': 13.64, 'urals_cracking_nw_europe': 1.36} 7.875 linprog
ValueError: set_args does not take 'seed': use set_engine(seed=...).
```

## Several responses: desirability

`optimize_desirability(fits, desirabilities, ...)` maps each response to a 0-1 ramp (`goal`, `low`, `high`) and maximises the weighted geometric mean. A response at 0 makes the composite 0. Here a second model for `refinery_kbd` joins the margin model.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_optimize as po

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
train, horizon = alg.iloc[:-6], alg.iloc[-6:]
f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}

kbd = workflow().add_formula("refinery_kbd ~ brent + es_sider_cracking_med + urals_cracking_nw_europe").add_model(pp.linear_reg()).fit(train)
print(kbd.extract_outputs()[1][["variable", "coefficient"]].round(3).to_string(index=False))
ramps = {
    "margin": {"goal": "maximize", "low": 0.0, "high": 10.0},
    "kbd": {"goal": "maximize", "low": float(train["refinery_kbd"].min()), "high": float(train["refinery_kbd"].max())},
}
d = po.optimize_desirability({"margin": lin, "kbd": kbd}, ramps, baseline=base, decision_vars=levers, seed=1)
print("method:", d.method)
print({k: round(v, 3) for k, v in d.best_inputs.items()})
print("composite desirability:", round(d.predicted, 3))
print({k: round(float(v), 2) for k, v in d.responses.items()})
```

```text
                variable  coefficient
               Intercept      609.301
                   brent       -0.801
   es_sider_cracking_med        3.621
urals_cracking_nw_europe      -13.832
method: differential_evolution+polish
{'es_sider_cracking_med': 13.64, 'urals_cracking_nw_europe': 7.646}
composite desirability: 0.862
{'margin': 10.0, 'kbd': 494.39}
```

The two responses pull `urals_cracking_nw_europe` in opposite directions (positive on the margin, negative on throughput), so the composite settles at an interior value instead of a bound.

## A horizon

`optimize_path(fit, new_data, decision_vars, reduce=...)` searches one value per lever per step over `new_data`. The six held-out months are the horizon; `reduce="sum"` adds the predicted margin over the steps.

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_optimize as po

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
train, horizon = alg.iloc[:-6], alg.iloc[-6:]
f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}

path = po.optimize_path(lin, horizon[["date", "brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].reset_index(drop=True), levers, reduce="sum", seed=1)
print("method:", path.method, "| total predicted:", round(path.predicted, 2))
print(path.path_table().round(2).to_string(index=False))
```

```text
method: linprog | total predicted: 70.45
 .step       date  es_sider_cracking_med  urals_cracking_nw_europe  .pred
     0 2021-07-01                  13.64                      12.8  11.74
     1 2021-08-01                  13.64                      12.8  11.74
     2 2021-09-01                  13.64                      12.8  11.74
     3 2021-10-01                  13.64                      12.8  11.74
     4 2021-11-01                  13.64                      12.8  11.74
     5 2021-12-01                  13.64                      12.8  11.74
```

## Limits and refusals

```python
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import py_parsnip as pp
from py_workflows import workflow
import py_optimize as po

rm = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
alg = rm[rm["country"] == "Algeria"].sort_values("date").reset_index(drop=True)
train, horizon = alg.iloc[:-6], alg.iloc[-6:]
f = "brent_cracking_nw_europe ~ brent + es_sider_cracking_med + urals_cracking_nw_europe"
lin = workflow().add_formula(f).add_model(pp.linear_reg()).fit(train)
base = train.iloc[-1][["brent", "es_sider_cracking_med", "urals_cracking_nw_europe"]].to_dict()
levers = {c: (float(train[c].min()), float(train[c].max())) for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}

try:
    po.optimize_inputs(lin, base, {"es_sider_cracking_med": (5.0, 1.0)}, seed=1)
except Exception as exc:
    print(type(exc).__name__ + ":", str(exc)[:200])
typo = po.optimize_inputs(lin, base, {"not_a_column": (0.0, 1.0)}, seed=1)
print("misspelt lever -> no error; warnings:")
for w in typo.warnings:
    print("  -", w)
try:
    po.optimize_inputs(lin, base, {"es_sider_cracking_med": (0.0, 1.0)}, constraints={"coef": {"nope": 1.0}, "ub": 1.0}, seed=1)
except Exception as exc:
    print(type(exc).__name__ + ":", str(exc)[:200])
```

```text
ValueError: decision variable 'es_sider_cracking_med' has low > high (5.0 > 1.0)
misspelt lever -> no error; warnings:
  - decision_vars names column(s) ['not_a_column'] that are not in the fit's training data, so predict() does not read them and they cannot move the prediction. Check the spelling.
  - No expected signs were provided; optimisation used bounds and constraints only.
ValueError: linear constraint references columns that are not decision variables or baseline columns: ['nope']
```

## Gotchas (verified above)

| Wrong | Right |
|---|---|
| Reading a corner solution as a recommendation | A linear model maximises at the bounds; check the bounds are real limits, not just the data range |
| `spec.set_args(seed=1)` | `spec.set_engine("auto", seed=1)` |
| One baseline-row search over a time-series horizon | `optimize_path` with `new_data=` (raw-path time series: `scorer="forecast"`) |
| Trusting the optimum of a model that was never checked out of sample | Score the fit on held-out rows first; the search exploits whatever the model believes |
| Assuming a typo in a lever name raises | A misspelt decision variable only adds an entry to `result.warnings`; the search runs and moves nothing. Read `result.warnings`, and pass `expected_signs` to constrain each lever's direction |

## Dashboard

The Optimise tab (`/dashboard/optimise`, `features/dashboard/OptimiseTab.tsx` hosting `whatif/OptimisePanel.tsx`) is the dashboard surface. It starts with no input ticked, shows a Change column, and warns when the answer lies outside the observed outcome range or most inputs sit on a bound. The capture below ran on the `refinery_margins` global run with `brent`, `dubai` and `wti` ticked:

![Optimise: result 14.923 against a baseline 4.897, with extrapolation and bounds warnings](../images/dash/dash_optimise_result.png)

The warnings in the capture are the dashboard's version of this chapter's corner-solution caveat. The What-If tab (the same models, single manual changes) is the companion:

![What-If: changed input and its effect on the prediction](../images/dash/dash_whatif_changed.png)

## When to use it

| Pros | Cons |
|---|---|
| Never refits; reuses the model you already validated | Optimum is of the model, not of the world |
| Picks an exact solver where the model allows (linear, tree) | Linear models run to the bounds |
| One entry-point matrix covers rows, horizons, groups, several responses | Entry-point restrictions (for example raw-path models need `optimize_path`) |
| Desirability handles trade-offs between responses | Ramps need defensible low/high values |

## Related chapters

Chapter 110 (prescriptive optimisation), Chapters 111, 112, 113, 116, 117, 118 and 119 (input types, constraints, exact vs search, expected signs, nested groups, desirability, refusals), Chapter 121 and 122 (decision paths), Chapter 125 (the verb API), Chapters 120, 126, 127 and 128 (reading a result, MCP tools, which entry point).
