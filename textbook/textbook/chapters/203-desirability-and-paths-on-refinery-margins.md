# Chapter 133: Desirability and horizon plans on the refinery margins file

Chapter 129 searched one response at one time. This chapter takes the same `refinery_margins` file to the two other main entry points: `optimize_desirability`, which trades two fitted responses against each other, and `optimize_path`, which chooses a lever for every month of a horizon. Chapters 118, 121 and 122 give the full treatment on synthetic scenarios; this page is the short version on the shared file, and it is honest about what the file can and cannot show.

## Learning Objectives

- Fit two response models and combine them with `optimize_desirability`
- Read the composite, the per-response values and a `converged` flag on the search path
- Run `optimize_path` over a held-out stretch of the file and read `path_table()`
- Explain why a linear model gives a path with no preference for timing, and show that with a check

## Setup and two response models

The two responses are the NW Europe cracking margin (to maximise) and the NW Europe hydroskimming margin (to minimise). They are both market quantities, so this is a demonstration of mechanics only, as in Chapter 129. Both models use the same three predictors.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import optimize_desirability, optimize_path

raw = pd.read_csv("react-dashboard/backend/sample_data/refinery_margins.csv",
                  parse_dates=["date"])
dates = sorted(raw["date"].unique())
train = raw[raw["date"] < dates[153]].reset_index(drop=True)
test = raw[raw["date"] >= dates[153]].reset_index(drop=True)
tail = " ~ dubai + es_sider_cracking_med + urals_cracking_nw_europe"
crack = workflow().add_formula("brent_cracking_nw_europe" + tail).add_model(linear_reg()).fit(train)
hydro = workflow().add_formula("brent_hydroskimming_nw_europe" + tail).add_model(linear_reg()).fit(train)
for name, f in [("crack", crack), ("hydro", hydro)]:
    c = f.extract_outputs()[1].set_index("variable")["coefficient"].round(3).to_dict()
    print(name, c)
bounds = {c: (float(train[c].min()), float(train[c].max()))
          for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}
baseline = {"dubai": float(train["dubai"].median()),
            "es_sider_cracking_med": float(train["es_sider_cracking_med"].median()),
            "urals_cracking_nw_europe": float(train["urals_cracking_nw_europe"].median())}
print(baseline)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">crack {'Intercept': -0.829, 'dubai': 0.0, 'es_sider_cracking_med': 0.552, 'urals_cracking_nw_europe': 0.393}
hydro {'Intercept': -2.242, 'dubai': -0.024, 'es_sider_cracking_med': 0.897, 'urals_cracking_nw_europe': -0.302}
{'dubai': 73.22, 'es_sider_cracking_med': 6.19, 'urals_cracking_nw_europe': 5.69}</div>

The cracking margin rises with both levers (coefficients 0.552 and 0.393). The hydroskimming margin rises with `es_sider_cracking_med` (0.897) and falls with `urals_cracking_nw_europe` (-0.302). Since we want the cracking margin high and the hydroskimming margin low, raising `urals_cracking_nw_europe` serves both goals while `es_sider_cracking_med` pulls them apart: that is the trade-off.

## Desirability

`optimize_desirability(fits, desirabilities, baseline, decision_vars, ...)` maps each response to a 0 to 1 score with a ramp between `low` and `high`, then combines the scores as a weighted geometric mean (Chapter 118). A response at its worst gives 0 and zeroes the composite.

```python
fits = {"crack": crack, "hydro": hydro}
des = {"crack": {"goal": "maximize", "low": 1.0, "high": 8.0},
       "hydro": {"goal": "minimize", "low": -3.0, "high": 3.0}}
res = optimize_desirability(fits, des, baseline, bounds, seed=1, max_evals=200)
print({k: round(v, 3) for k, v in res.best_inputs.items()})
print("composite desirability:", round(res.predicted, 4),
      "| baseline composite:", round(res.baseline_predicted, 4))
print("responses at the answer:", {k: round(v, 3) for k, v in res.responses.items()})
print("method:", res.method, "| evaluations:", res.n_evals,
      "| converged:", res.converged, "| solver_success:", res.solver_success)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'es_sider_cracking_med': 5.396, 'urals_cracking_nw_europe': 12.8}
composite desirability: 0.9415 | baseline composite: 0.5366
responses at the answer: {'crack': 7.206, 'hydro': -3.0}
method: differential_evolution+polish | evaluations: 291 | converged: False | solver_success: False</div>

The urals input goes to its ceiling and `es_sider_cracking_med` to an interior value of 5.4, which gives a cracking margin of about 7.2 and the hydroskimming margin at its floor of -3. The composite is high but below 1 because 7.2 is under the `high` of 8.

`converged` is `False` here, and `solver_success` is too. Chapter 113 sets out when that happens on the search path: SciPy's differential evolution has to report success, and it did not. Re-running with `max_evals=800` gave the same composite and the same flag, so a larger budget did not change it. I did not trace why. Treat the row as the best point the search saw, and compare it with a coarse grid before you rely on it, as Chapter 118 advises.

Weights change the balance. Triple the weight on the hydroskimming response:

```python
heavy_hydro = optimize_desirability(fits, des, baseline, bounds,
                                    weights={"crack": 1.0, "hydro": 3.0},
                                    seed=1, max_evals=200)
print({k: round(v, 3) for k, v in heavy_hydro.best_inputs.items()},
      "| composite", round(heavy_hydro.predicted, 4))
print({k: round(v, 3) for k, v in heavy_hydro.responses.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'es_sider_cracking_med': 5.396, 'urals_cracking_nw_europe': 12.8} | composite 0.9703
{'crack': 7.206, 'hydro': -3.0}</div>

The inputs and the two response values are unchanged. The hydroskimming response already sits at its best end of the ramp (its score is 1), so extra weight on it pulls the weighted geometric mean up, from 0.9415 to 0.9703, without moving the answer. Weights change the choice only when the responses compete at the optimum.

![Desirability ramps for the two responses and the composite desirability over the two levers](../images/ch203_desirability_surface.png)

*Left: the two ramps with the answer's response values marked. Right: composite desirability (equal-weight geometric mean) over the two levers, from the fitted crack and hydroskimming models of `refinery_margins`.*

## A horizon with optimize_path

`optimize_path(fit, new_data, decision_vars, ...)` takes a frame with one row per step and chooses the lever's value in every row. The frame here is the 39 held-out months for one country, Algeria. Every month has its own market values for the other predictors, and the lever is `urals_cracking_nw_europe`.

```python
algeria = test[test["country"] == "Algeria"].reset_index(drop=True)
lever = {"urals_cracking_nw_europe": bounds["urals_cracking_nw_europe"]}
plan = optimize_path(crack, algeria, lever, seed=1)
print(len(algeria), "steps | method", plan.method, "| converged", plan.converged)
print("months with the lever at its ceiling:",
      int((plan.path_table()["urals_cracking_nw_europe"] > 12.79).sum()))
print("sum of predictions: plan", round(plan.predicted, 2),
      "| frame as it stands", round(plan.baseline_predicted, 2))
print(plan.path_table()[[".step", "date", "urals_cracking_nw_europe", ".pred"]].head(5).to_string(index=False))
print("test-period urals range in the frame:",
      algeria["urals_cracking_nw_europe"].min(), "to", algeria["urals_cracking_nw_europe"].max(),
      "| training bounds:", tuple(round(v, 2) for v in bounds["urals_cracking_nw_europe"]))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">39 steps | method linprog | converged True
months with the lever at its ceiling: 39
sum of predictions: plan 266.15 | frame as it stands 124.14
 .step       date  urals_cracking_nw_europe    .pred
     0 2018-10-01                      12.8 7.060203
     1 2018-11-01                      12.8 9.402882
     2 2018-12-01                      12.8 7.826628
     3 2019-01-01                      12.8 7.523664
     4 2019-02-01                      12.8 7.839984
test-period urals range in the frame: -2.34 to 7.58 | training bounds: (1.08, 12.8)</div>

Two things to notice. The plan sets the lever to its upper bound in every month, because the model is linear with a positive coefficient. And the held-out frame's own values of this lever run from below the training minimum, so the "frame as it stands" baseline already lies partly outside the range the model was trained on (Chapter 131's range check applies to a horizon as well).

### Why timing does not matter in this model

Add a total budget on the lever, so it cannot sit at the ceiling in every month: the sum across the 39 months may not exceed 234, an average of 6.

```python
budget = {"type": "cumulative", "column": "urals_cracking_nw_europe", "ub": 234.0}
capped = optimize_path(crack, algeria, lever, constraints=[budget], seed=1)
used = capped.path_table()["urals_cracking_nw_europe"]
print("budget used:", round(float(used.sum()), 2), "| plan total:", round(capped.predicted, 3))
print("months at the ceiling:", int((used > 12.79).sum()),
      "| months at the floor:", int((used < 1.09).sum()))

even = algeria.copy()
even["urals_cracking_nw_europe"] = 6.0
even_total = float(crack.predict(even)[".pred"].sum())
print("spread evenly at 6.0 a month:", round(even_total, 3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">budget used: 234.0 | plan total: 161.873
months at the ceiling: 16 | months at the floor: 22
spread evenly at 6.0 a month: 161.873</div>

The budgeted plan packs the allowance into a few months at the ceiling and leaves the rest at the floor, and its total equals the evenly spread plan's. The model has the same slope in every month, so any split of the budget scores the same, and the solver returns one of many equal answers. A path only has a preference about timing when the model's effect differs between steps, as the seasonal heavy-crude effect does in Chapter 122. If a plan from a linear model looks oddly lumpy, test it against an even spread as above before explaining it.

![Lever path with and without the 234 budget, and the cumulative amount used compared with an even split](../images/ch203_budget_path.png)

*The `optimize_path` result for the 39 held-out months of Algeria in `refinery_margins`: the ceiling plan, the budgeted plan and an even 6.0 a month, with the running total against the cap of 234.*

## Pros, cons and when to use each

| | `optimize_desirability` | `optimize_path` |
|---|---|---|
| Use it when | two or more responses must be traded off, each with its own acceptable range | decisions repeat over a calendar and constraints link the periods |
| Pros | one number per candidate, weights are explicit, the zero floor stops a bad response being bought off | one call plans all periods; ramp and cumulative constraints are built in |
| Cons | the ramps and weights are your judgement; `converged` on the search path is easy to misread | needs a frame of future rows with every other predictor; plans inherit the model's blindness to timing |

## Dashboard

The Optimise tab (Chapter 132) runs `optimize_inputs` only. Neither desirability nor a horizon plan has a form there, so no screenshot exists for this chapter, and the capture catalog has none.

## Summary

- `optimize_desirability` combines fitted responses through 0 to 1 ramps and a weighted geometric mean.
- `converged=False` on the differential-evolution path means the solver did not report success, not that the answer is wrong; verify it.
- `optimize_path` returns one lever value per row and a `path_table()`.
- A linear model has no timing preference; check a lumpy plan against an even spread.

## Exercises

1. Change the `hydro` ramp to `low=-1.0, high=1.0`. Does the composite fall, and which response limits it?
2. Add `"ramp"` and `"cumulative"` constraints together and read which binds.
3. Replace `reduce="sum"` (the default) with `reduce="mean"` and check whether the plan changes.
