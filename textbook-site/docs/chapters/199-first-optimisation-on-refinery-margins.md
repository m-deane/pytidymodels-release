# Chapter 129: A first optimisation on the refinery margins file

This chapter runs a first optimisation on the `refinery_margins` example file that ships with the dashboard, using the same fitted model the dashboard's Optimise tab searches. It is the hands-on tour of `optimize_inputs` and the `opt_spec` verbs. Chapter 110 introduced the idea on synthetic data, Chapter 125 walked the verb grammar, and Chapter 127 compares the entry points. Here the columns are market prices and the first answer is a good one to be suspicious of. I have not verified whether the example file holds recorded or generated prices, so read every number as a property of the file, not of a market.

## Learning Objectives

- Load the bundled `refinery_margins` file, split it by date and fit the model the optimiser will score
- Search one input with `optimize_inputs` and read the `OptimizeResult`
- Build the same search with the `opt_spec` verbs and show it returns the same answer
- Change the objective to a target and read `converged`
- Say why the three-input search at the end is a warning, not a result (Chapter 131 takes it apart)

## What the file is, and what "lever" means here

`refinery_margins.csv` holds 1,920 rows: 192 months (2006-01 to 2021-12) for each of 10 countries. Every column is a market quantity: crude prices (`brent`, `dubai`, `wti`) and regional refining margins such as `brent_cracking_nw_europe`. None of them is something a refinery chooses.

The optimiser does not know that. It searches whatever columns you name as decision variables. So treat the searches below as a demonstration of the mechanics on a file, the same way the dashboard run in Chapter 132 does. The numbers describe a fitted regression on market prices, not a plan anyone could carry out.

```mermaid
flowchart LR
    A["refinery_margins.csv"] --> B["split by date: 153 months train"]
    B --> C["fit linear_reg workflow"]
    B --> D["baseline = training medians<br/>bounds = observed min and max"]
    C --> E["optimize_inputs or opt_spec"]
    D --> E
    E --> F["OptimizeResult: best_inputs, predicted, converged"]
```

## Load, split and fit

The split is by date: the first 153 of 192 months for training (about 80%), the rest held out. The dashboard captures in Chapter 132 used an 80/20 time split as well, so the baseline and bounds below land on the same values. The model is a `linear_reg` on five predictors.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import optimize_inputs, opt_spec

raw = pd.read_csv("react-dashboard/backend/sample_data/refinery_margins.csv",
                  parse_dates=["date"])
dates = sorted(raw["date"].unique())
train = raw[raw["date"] < dates[153]].reset_index(drop=True)
test = raw[raw["date"] >= dates[153]].reset_index(drop=True)

OUT = "brent_cracking_nw_europe"
PRED = ["brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
formula = OUT + " ~ " + " + ".join(PRED)
fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)

print(raw.shape, train.shape, test.shape)
print(train["date"].min().date(), train["date"].max().date(), test["date"].min().date())
print(fit.extract_outputs()[1][["variable", "coefficient", "p_value"]].round(4).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(1920, 20) (1530, 20) (390, 20)
2006-01-01 2018-09-01 2018-10-01
                variable  coefficient  p_value
               Intercept      -0.7688      0.0
                   brent      -0.0862      0.0
                   dubai       0.1030      0.0
                     wti      -0.0150      0.0
   es_sider_cracking_med       0.4921      0.0
urals_cracking_nw_europe       0.4638      0.0</div>

## The baseline and the bounds

A search needs a starting row (`baseline`) holding every predictor, and a bound for each column you let it move. The dashboard starts from the training median of every predictor and prefills each bound with the observed minimum and maximum. The code below does the same.

```python
baseline = train[PRED].median().to_dict()
bounds = {c: (float(train[c].min()), float(train[c].max())) for c in PRED}
print({k: round(v, 2) for k, v in baseline.items()})
print({k: (round(lo, 2), round(hi, 2)) for k, (lo, hi) in bounds.items()})
print("baseline prediction:", round(fit.predict(pd.DataFrame([baseline]))[".pred"].iloc[0], 3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'brent': 74.67, 'dubai': 73.22, 'wti': 74.14, 'es_sider_cracking_med': 6.19, 'urals_cracking_nw_europe': 5.69}
{'brent': (30.8, 133.87), 'dubai': (27.0, 131.22), 'wti': (30.39, 133.93), 'es_sider_cracking_med': (1.97, 13.64), 'urals_cracking_nw_europe': (1.08, 12.8)}
baseline prediction: 4.909</div>

## One lever with optimize_inputs

Let `urals_cracking_nw_europe` move inside its observed range and hold the other four at the baseline.

```python
lever = {"urals_cracking_nw_europe": bounds["urals_cracking_nw_europe"]}
one = optimize_inputs(fit, baseline, lever, seed=1)
print(one.best_inputs)
print(round(one.predicted, 3), "vs baseline", round(one.baseline_predicted, 3))
print(one.method, "| evaluations:", one.n_evals, "| converged:", one.converged)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'urals_cracking_nw_europe': 12.8}
8.206 vs baseline 4.909
linprog | evaluations: 2 | converged: True</div>

The fitted surface is a straight line in this one input, so the optimiser takes the exact linear route (`linprog`, two evaluations: the baseline and the best corner) and lands on the upper bound. When you maximise, a linear fit with a positive coefficient always ends on the upper bound. That is not a finding about the market; it is what a linear model says.

## The same search with opt_spec

`opt_spec` builds the problem one verb at a time. Each verb returns a new spec, so nothing is mutated. `fit()` runs it. Seed and engine settings belong to `set_engine`, not `set_args` (`set_args(seed=1)` raises, and Chapter 126 covers that guard).

```python
spec = (opt_spec(fit, baseline=baseline)
        .add_decision("urals_cracking_nw_europe", bounds["urals_cracking_nw_europe"])
        .set_objective("maximize")
        .set_engine("auto", seed=1))
via_spec = spec.fit()
print(via_spec.best_inputs, round(via_spec.predicted, 3), via_spec.method)
print("same answer:", via_spec.best_inputs == one.best_inputs and
      abs(via_spec.predicted - one.predicted) < 1e-12)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'urals_cracking_nw_europe': 12.8} 8.206 linprog
same answer: True</div>

## Reading the result

Three readers cover most needs. `tidy` is baseline against recommended. `glance` is one row about the run. `augment` is one row per candidate evaluated, with `.best` on the returned one. Chapter 120 lists every column.

```python
print(one.tidy().round(3).to_string(index=False))
print(one.glance().round(3).to_string(index=False))
print(one.augment().round(3).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                variable  baseline  recommended
urals_cracking_nw_europe      5.69         12.8
 method  predicted  baseline_predicted  improvement  n_evals  converged  solver_success  n_warnings
linprog      8.206               4.909        3.298        2       True            True           1
 .eval  urals_cracking_nw_europe  .pred  .objective  .violation  .feasible  .best
     0                      5.69  4.909       4.909         0.0       True  False
     1                     12.80  8.206       8.206         0.0       True   True</div>

## Minimise, or hit a target

`objective` is `maximize`, `minimize` or `target`. With `target` the search looks for the input whose prediction is closest to a number. A curved or linear surface with a reachable target converges. An unreachable one does not, and `converged` says so.

```python
low = optimize_inputs(fit, baseline, lever, objective="minimize", seed=1)
print("minimise:", low.best_inputs, round(low.predicted, 3), low.converged)

hit = optimize_inputs(fit, baseline, lever, objective="target", target=6.0, seed=1)
print("target 6.0:", {k: round(v, 3) for k, v in hit.best_inputs.items()},
      round(hit.predicted, 3), hit.method, hit.converged)

miss = optimize_inputs(fit, baseline, lever, objective="target", target=20.0, seed=1)
print("target 20.0:", miss.best_inputs, round(miss.predicted, 3), miss.converged)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">minimise: {'urals_cracking_nw_europe': 1.08} 2.771 True
target 6.0: {'urals_cracking_nw_europe': 8.043} 6.0 differential_evolution+polish True
target 20.0: {'urals_cracking_nw_europe': 12.8} 8.206 False</div>

When `converged` is `False`, the row returned is the best point the search evaluated, not a recommendation. The dashboard shows the same fact as an amber sentence above the result.

![The fitted margin against urals_cracking_nw_europe with the baseline and the end point of each search](../images/ch199_one_lever_surface.png)

*Fitted `brent_cracking_nw_europe` as `urals_cracking_nw_europe` moves over its training range, the other four inputs held at the training medians (`refinery_margins`, first 153 months). Each dot is where one of the searches above ended.*

## Three levers: a first answer to distrust

Now let the three crude prices move together, each across its observed range.

```python
crude = {c: bounds[c] for c in ["brent", "dubai", "wti"]}
three = optimize_inputs(fit, baseline, crude, seed=1)
print({k: round(v, 2) for k, v in three.best_inputs.items()})
print(round(three.predicted, 3), "vs baseline", round(three.baseline_predicted, 3))
print("observed outcome range in training:",
      train[OUT].min(), "to", train[OUT].max())
print(three.tidy().round(2).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'brent': 30.8, 'dubai': 131.22, 'wti': 30.39}
15.321 vs baseline 4.909
observed outcome range in training: 0.21 to 12.31
variable  baseline  recommended
   brent     74.67        30.80
   dubai     73.22       131.22
     wti     74.14        30.39</div>

Read the table: the search pushes Brent and WTI to their lowest observed values and Dubai to its highest. All three end on a bound, and the predicted margin sits above the largest margin in the training data. The regression assigns opposite signs to prices that move almost in lockstep, and the optimiser exploits that. Chapter 130 shows the correlation behind it before any search, and Chapter 131 gives the checks that flag it.

## When to use this, pros and cons

| | |
|---|---|
| Use it when | you have a fitted model that scores one row, a short list of inputs someone really controls, and bounds they could set |
| Pros | the fitted model is never refit; linear fits solve exactly; one call returns inputs, prediction, baseline and a flag for whether the search met its goal |
| Cons | the answer is a statement about the fitted model; nothing in the call knows whether the inputs are controllable, independent, or inside the region the data cover |

## Dashboard

The same search is a form on the Optimise tab, and the quick walk-through with the capture is in Chapter 132.

## Summary

- `optimize_inputs(fit, baseline, decision_vars, ...)` and the `opt_spec` verb chain are two spellings of one search.
- A linear fit puts a bounded lever on a bound and the solver says `linprog`.
- `converged=False` means the row is the best point seen, not a recommendation.
- Optimising correlated market prices produced a corner solution outside the observed outcome range; the next two chapters explain how to see that coming and how to check it afterwards.

## Exercises

1. Maximise over `es_sider_cracking_med` instead of `urals_cracking_nw_europe`. Which bound does it end on, and does the sign of its coefficient predict that?
2. Add a second lever to the `opt_spec` chain with another `add_decision` call. How many evaluations does `glance()` report?
3. Ask for `target=4.9` on the single lever. Is the result close to the baseline prediction, and which method ran?
