# Chapter 132: The Optimise tab in the dashboard

The Optimise tab of the React dashboard runs `optimize_inputs` against a fitted model from a finished run, from a form instead of code. This chapter says where the tab is, what each control sends, how its warnings correspond to the checks in Chapter 131, and which parts of `py_optimize` it does not expose. It also replays the tab's request through the backend route function so you can see that the form and the library give the same answer.

## Learning Objectives

- Find the tab and know what it needs before it will render
- Map each control to an `optimize_inputs` argument
- Read the result block, including its three warnings
- Call the backend route's handler directly and reproduce a captured result
- List what the tab leaves out: paths, desirability, shared budgets, the `opt_spec` verbs

## Where it lives

The tab is the "Optimise" entry under "02 - Dashboard" in the sidebar, at `/dashboard/optimise` (it was a What-If panel before; `/dashboard/whatif/optimise` still resolves to it). The source is `features/dashboard/OptimiseTab.tsx`, which hosts `components/dashboard/whatif/OptimisePanel.tsx`.

It renders only with a run loaded. With no run it shows the shared "no run" empty state. An imported result file has no fitted model on the server, so it shows "Optimise needs a live run". A run whose models are all time-series gets a notice, because the backend answers HTTP 400 ("Time-series models cannot be optimised from one feature row."). Pick a model and, for a per-group run, a group in the pickers at the top; each choice keeps its own settings for the session.

```mermaid
flowchart LR
    A["Optimise tab form"] --> B["POST /api/optimize"]
    B --> C["run_optimize(OptimizeRequest)"]
    C --> D["optimize_inputs on the stored fit"]
    D --> E["best_inputs, predicted, warnings"]
    E --> F["result block in the tab"]
```

## The form, control by control

| Control | Sent as | Library argument |
|---|---|---|
| Model, Group | `model_id`, `group_val` | which fitted workflow (and which group of a nested fit, `group=`) |
| Objective: Maximise / Minimise / Hit target | `objective` (`maximize`, `minimize`, `target`) | `objective=` |
| Target box (objective = target) | `target` | `target=` |
| Tick box per predictor | the predictor appears in `decision_vars` | a key of `decision_vars` |
| Low, High | `{low, high}` | the bound tuple |
| Integer tick | `{type: "integer", low, high}` | integer decision variable |
| Categorical predictor | `{type: "categorical", levels}` | categorical decision variable |
| "Limit an input: keep X at or below Y" | `constraints: [{coef: {X: 1}, ub: Y}]` | one linear `constraints=` entry |
| Baseline | `baseline` | every unticked predictor stays at its training median or most frequent level |
| Expected signs (set on the Build page) | `expected_signs` | `expected_signs=` |
| (fixed in the panel) | `seed: 1`, `max_evals: 80` | `seed=`, `max_evals=` |

Nothing starts ticked. The panel says so in its own text: tick only the inputs you control, and an unticked input "stays at its baseline value, which is right for anything you cannot set, such as a market price". Low and High are prefilled with the observed minimum and maximum, and you can edit them.

## A captured run

![Optimise tab with the three-price result](../images/dash/dash_optimise_result.png)

*The Optimise tab on the global run of `refinery_margins` (captured 2026-12-04, dark Ayu Emerald theme). Brent, Dubai and WTI were ticked with their observed ranges and "Run optimisation" was pressed.*

Reading the capture from the top: the predictor rows with Low and High boxes and an Integer tick; the "Limit an input" row; then the result. The result line reads "Predicted brent_cracking_nw_europe: 14.923 (baseline 4.897, improvement 10.027)" and "Method linprog. 2 evaluations." Two amber sentences follow:

- an outside-range warning: the prediction of 14.923 is above the largest value in the data (observed -0.580 to 12.310);
- an on-bound warning: 3 of the 3 inputs searched ended on their Low or High bound (brent, dubai, wti).

Then the table of Predictor, Baseline, Best and Change (brent 74.670 to 30.800, dubai 73.220 to 131.220, wti 74.140 to 30.390), a small progress line of the predicted outcome at each point tried, and a note that no expected signs were provided. That is the same corner as the code in Chapter 129, and the amber lines are checks 2 and 3 of Chapter 131.

## Replaying the request in code

The tab posts to `POST /api/optimize`. The route handler is a plain function, `run_optimize`, taking an `OptimizeRequest`. The block below calls it directly on the stored fit of the captured run, with the baseline the tab would build (training medians; `country` at its most frequent level) and the three bounds. This needs the backend's stored run: the job id is the one from this build's local capture session and will not exist on your machine, so substitute the id of a run of your own (the job id is in the Experiments tab).

```python
import os, sys
import pandas as pd

raw = pd.read_csv("react-dashboard/backend/sample_data/refinery_margins.csv",
                  parse_dates=["date"])
dates = sorted(raw["date"].unique())
train = raw[raw["date"] < dates[153]]
JOB = "5f0afc8f-aab1-403b-bef8-190ed83303d0"   # the captured global run (local to this build)

repo = os.getcwd()
sys.path.insert(0, os.path.abspath("react-dashboard/backend"))
os.chdir("react-dashboard/backend")             # the route reads ./results
try:
    from api.routes.optimize import OptimizeRequest, run_optimize
    columns = [c for c in raw.columns if c not in ("date", "brent_cracking_nw_europe")]
    baseline = {c: (train[c].mode().iloc[0] if c == "country" else float(train[c].median()))
                for c in columns}
    bounds = {c: {"low": float(train[c].min()), "high": float(train[c].max())}
              for c in ["brent", "dubai", "wti"]}
    out = run_optimize(OptimizeRequest(workflow_id=JOB, baseline=baseline,
                                       decision_vars=bounds, objective="maximize",
                                       seed=1, max_evals=80))
finally:
    os.chdir(repo)

print({k: round(v, 2) for k, v in out["best_inputs"].items()})
print("predicted", round(out["predicted"], 3), "| baseline", round(out["baseline_predicted"], 3),
      "| improvement", round(out["improvement"], 3))
print("method", out["method"], "| evaluations", out["n_evals"], "| converged", out["converged"])
print(sorted(out.keys()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'brent': 30.8, 'dubai': 131.22, 'wti': 30.39}
predicted 14.923 | baseline 4.897 | improvement 10.027
method linprog | evaluations 2 | converged True
['baseline_predicted', 'best_inputs', 'by_group', 'converged', 'history', 'improvement', 'method', 'model_id', 'n_evals', 'predicted', 'sign_check', 'solver_success', 'warnings']</div>

The numbers match the capture (14.923 against a baseline of 4.897), because the tab and this call go through the same handler and the same `optimize_inputs`. The dashboard's fitted model is not the five-predictor model of Chapters 129 to 131: its feature metadata lists 18 inputs including `country`, which is why its prediction differs from the 15.321 of the five-predictor model.

The panel's warnings are computed in the browser from this response, in `optimiseHelpers.ts`. The outside-range check compares `predicted` with the smallest and largest observed outcome of the selected model's rows (training and test, for the chosen group). The on-bound check counts searched numeric inputs whose best value equals Low or High and warns when more than half do. The amber "did not meet its goal" line appears when the response's `converged` is false.

## What the tab does not do

I read the tab's code and the backend route and found only `optimize_inputs` behind it. There is no control for these parts of `py_optimize`:

| Not in the tab | Where to use it |
|---|---|
| A horizon of decisions (`optimize_path`) | Chapters 121 and 122 |
| Several responses with desirability (`optimize_desirability`) | Chapter 118 and Chapter 133 |
| A shared budget across groups (`optimize_shared`) | Chapter 117 |
| The `opt_spec` verbs, engine choice, `fixed`, general constraints and callables | Chapters 125 and 115 |
| `decision_stability`, a second-model check, the support check | Chapters 130 and 131 |
| Time-series models | refused by the route |

The route also caps `n_starts` at 32 and `max_evals` at 400 and the panel fixes `max_evals` at 80, so a hard curved problem may need the library.

## When to use the tab, pros and cons

| | |
|---|---|
| Use it when | a person who owns the decision wants to try a few levers on a stored run and see the warnings |
| Pros | no code; baseline and bounds prefilled from the training data; the range and on-bound warnings run on every answer; each run's settings persist for the session |
| Cons | one scalar objective on one row; one upper-bound constraint; no support check or second model; results are not kept across a page reload |

## Summary

- The tab is `optimize_inputs` behind a form; the captured 14.923 reproduces through the route handler.
- Its amber warnings are Chapter 131's range and on-bound checks and its goal-not-met line is `converged=False`.
- Anything beyond a single-row search stays in the library.

## Exercises

1. In the tab, tick only `urals_cracking_nw_europe` and run. Compare the result with Chapter 129's one-lever search; why do the numbers differ?
2. Add the "Limit an input" row for `brent` at or below 60 and rerun. Which warning changes?
3. Replay the request with `objective="target"` and a `target` of 6.0 through `run_optimize`.
