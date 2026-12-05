# Chapter 131: Checking an optimise answer before you act on it

An `OptimizeResult` always comes back with numbers in it. Whether the numbers deserve belief is a separate question, and the library answers part of it (`converged`, `sign_check`, refusals) while leaving the rest to you. This chapter builds a short audit around the three-price answer from Chapter 129, runs each check on real output and ends with a second search that passes more of them.

Chapter 119 covers the refusals and the limits of a prediction as an intervention. Chapter 116 covers expected signs in depth. This page is the order to run the checks in.

## Learning Objectives

- Read `converged`, `solver_success`, `warnings` and `sign_check` on a result
- Compute the checks the dashboard makes on every answer: outcome outside the observed range, and inputs that ended on a bound
- Re-score the answer with an independent second model
- Use `decision_stability` to see how far a chosen input moves when a context column moves
- Recognise the three refusals and what each protects against

```mermaid
flowchart TD
    R["OptimizeResult"] --> C1["1. converged, solver_success, warnings"]
    C1 --> C2["2. predicted outcome inside observed range?"]
    C2 --> C3["3. inputs on a bound?"]
    C3 --> C4["4. sign_check against expected signs"]
    C4 --> C5["5. second model agrees?"]
    C5 --> C6["6. decision_stability under context shocks"]
    C6 --> OK["act only if every check is explained"]
```

## The answer under review

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_optimize import optimize_inputs

raw = pd.read_csv("react-dashboard/backend/sample_data/refinery_margins.csv",
                  parse_dates=["date"])
dates = sorted(raw["date"].unique())
train = raw[raw["date"] < dates[153]].reset_index(drop=True)
test = raw[raw["date"] >= dates[153]].reset_index(drop=True)
OUT = "brent_cracking_nw_europe"
PRED = ["brent", "dubai", "wti", "es_sider_cracking_med", "urals_cracking_nw_europe"]
formula = OUT + " ~ " + " + ".join(PRED)
fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
baseline = train[PRED].median().to_dict()
bounds = {c: (float(train[c].min()), float(train[c].max())) for c in PRED}
crude = {c: bounds[c] for c in ["brent", "dubai", "wti"]}

result = optimize_inputs(fit, baseline, crude, seed=1)
print({k: round(v, 2) for k, v in result.best_inputs.items()})
print("predicted", round(result.predicted, 3), "| baseline", round(result.baseline_predicted, 3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'brent': 30.8, 'dubai': 131.22, 'wti': 30.39}
predicted 15.321 | baseline 4.909</div>

## Check 1: did the search meet its goal

```python
print("converged:", result.converged, "| solver_success:", result.solver_success,
      "| method:", result.method, "| evaluations:", result.n_evals)
print("warnings:", result.warnings)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">converged: True | solver_success: True | method: linprog | evaluations: 2
warnings: ['No expected signs were provided; optimisation used bounds and constraints only.']</div>

`converged=True` here, and the only warning is a note that no expected signs were given. On a linear surface with box bounds the exact solver always finds the corner. It says the optimiser did its job, not that the job was a sensible one. A `False` would stop you at this step; a `True` leaves every later check still to do.

## Check 2: is the predicted outcome one the model has seen

The dashboard compares the predicted outcome with the smallest and largest observed outcome and warns when it falls outside. The same comparison in code, against the training rows and the held-out rows:

```python
lo, hi = float(train[OUT].min()), float(train[OUT].max())
print(f"training outcome range: {lo} to {hi}")
print(f"held-out outcome range: {test[OUT].min()} to {test[OUT].max()}")
print("predicted:", round(result.predicted, 3),
      "| above the training maximum:", result.predicted > hi)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">training outcome range: 0.21 to 12.31
held-out outcome range: -0.58 to 7.75
predicted: 15.321 | above the training maximum: True</div>

A prediction above every outcome in the data is an extrapolation. The held-out months (the final 39 of 192) did not exceed the training maximum either, so there is no later evidence that such a margin occurs in this file.

## Check 3: did the inputs end on their bounds

If most searched inputs end on a bound, the bounds you typed decided the answer. The dashboard warns when more than half do.

```python
def on_bound(best_inputs, decision_vars, rel_tol=1e-9):
    hits = []
    for name, (low, high) in decision_vars.items():
        value = best_inputs[name]
        tol = rel_tol * max(1.0, abs(low), abs(high))
        if abs(value - low) <= tol or abs(value - high) <= tol:
            hits.append(name)
    return hits

hits = on_bound(result.best_inputs, crude)
print(f"{len(hits)} of {len(crude)} inputs on a bound:", hits)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">3 of 3 inputs on a bound: ['brent', 'dubai', 'wti']</div>

## Check 4: expected signs

`expected_signs` tells the search which direction each input should push the outcome. The result carries a `sign_check` table, and a row with `contradicts=True` is the fitted model disagreeing with what you believed before looking.

```python
signed = optimize_inputs(fit, baseline, crude, seed=1,
                         expected_signs={"brent": 1, "dubai": 1, "wti": 1})
print(pd.DataFrame(signed.to_dict()["sign_check"]).to_string(index=False))
print("converged:", signed.converged, "| warnings:", signed.warnings)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">variable  baseline  recommended  expected_sign  direction  contradicts
   brent     74.67        30.80              1         -1         True
   dubai     73.22       131.22              1          1        False
     wti     74.14        30.39              1         -1         True
converged: True | warnings: []</div>

Here the belief is that a higher crude price lifts the cracking margin. Brent and WTI contradict it. The check flags the contradiction on the result but the search still returns it as converged, so reading `sign_check` is your job. Chapter 116 covers expected signs in depth.

## Check 5: a second model

A model that cannot extrapolate gives a useful contrast. A random forest predicts from the training rows it has seen, so at a point far from them it falls back to nearby values rather than extending a line.

```python
forest = (workflow().add_formula(formula)
          .add_model(rand_forest(trees=100, min_n=5).set_mode("regression")).fit(train))
corner = dict(baseline); corner.update(result.best_inputs)
f_base = float(forest.predict(pd.DataFrame([baseline]))[".pred"].iloc[0])
f_corner = float(forest.predict(pd.DataFrame([corner]))[".pred"].iloc[0])
print("linear model: baseline", round(result.baseline_predicted, 3),
      "-> corner", round(result.predicted, 3))
print("random forest: baseline", round(f_base, 3), "-> corner", round(f_corner, 3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">linear model: baseline 4.909 -&gt; corner 15.321
random forest: baseline 4.938 -&gt; corner 5.063</div>

The forest sees almost no gain at the corner where the linear model sees more than ten units. When two reasonable models disagree that much about a recommendation, believe neither until you know why. I did not tune the forest, and this is a probe, not a better model.

![Training and held-out outcomes with the predictions of the linear model and the forest at the baseline and at the search corner](../images/ch201_answer_vs_data.png)

*Histograms of `brent_cracking_nw_europe` for the training and held-out rows of `refinery_margins`, with the linear and random forest predictions at the baseline and at the three-price corner.*

## Check 6: how stable is the decision

`py_optimize.decision_stability` solves once, scores the chosen point with a sensitivity method, then re-solves after shocking each context column (a baseline column that is not a decision variable). It lives in the module `py_optimize.decision_stability`; it is not in `py_optimize.__all__`. A bounded linear maximisation never moves (the answer is always a corner), so this example uses a target objective, where the lever has to move to keep hitting the target.

```python
from py_optimize.decision_stability import decision_stability

lever = {"es_sider_cracking_med": bounds["es_sider_cracking_med"]}
stab = decision_stability(fit, baseline, lever, train,
                          context=["urals_cracking_nw_europe", "brent"],
                          objective="target", target=6.0, seed=1,
                          shock_grid=[-0.2, -0.1, 0.1, 0.2])
print("chosen:", {k: round(v, 3) for k, v in stab.chosen.best_inputs.items()},
      "-> predicted", round(stab.chosen.predicted, 3))
print(stab.shifts.round(3).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">chosen: {'es_sider_cracking_med': 8.407} -&gt; predicted 6.0
                 context  shock              variable  chosen  shocked  delta
urals_cracking_nw_europe   -0.2 es_sider_cracking_med   8.407    9.480  1.073
urals_cracking_nw_europe   -0.1 es_sider_cracking_med   8.407    8.944  0.536
urals_cracking_nw_europe    0.1 es_sider_cracking_med   8.407    7.871 -0.536
urals_cracking_nw_europe    0.2 es_sider_cracking_med   8.407    7.335 -1.073
                   brent   -0.2 es_sider_cracking_med   8.407    5.791 -2.617
                   brent   -0.1 es_sider_cracking_med   8.407    7.099 -1.308
                   brent    0.1 es_sider_cracking_med   8.407    9.716  1.308
                   brent    0.2 es_sider_cracking_med   8.407   11.024  2.617</div>

To keep the predicted margin at 6.0, the required `es_sider_cracking_med` moves by about 1.3 for a 10% move in `brent` and about 0.5 for a 10% move in `urals_cracking_nw_europe`. The Brent shift is the same collinearity artefact as before: Brent, whose coefficient is about zero when it is the only crude price in the model (Chapter 130), changes the recommended lever more than the other regional crack spread does. A recommendation that swings with a nuisance variable is not stable.

## The three refusals

These are hard stops, so they are the cheapest checks.

```python
try:
    optimize_inputs(fit, baseline, {OUT: (0.0, 5.0)}, seed=1)
except ValueError as exc:
    print("outcome as lever ->", exc)
try:
    optimize_inputs(fit, baseline, {"brent": (30.0, 130.0)}, seed=1,
                    constraints=[{"coef": {"nope": 1}, "ub": 1.0}])
except ValueError as exc:
    print("unknown constraint column ->", exc)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">outcome as lever -&gt; 'brent_cracking_nw_europe' is the outcome and cannot be a decision variable
unknown constraint column -&gt; linear constraint references columns that are not decision variables or baseline columns: ['nope']</div>

Chapter 119 adds the third (lags of the outcome) and the refusal of raw-path time-series fits, with their exceptions.

## A search that passes more checks

Drop the duplicate crude prices, keep one, and let only the two regional margins move.

```python
fit2 = (workflow().add_formula(OUT + " ~ dubai + es_sider_cracking_med + urals_cracking_nw_europe")
        .add_model(linear_reg()).fit(train))
margins = {c: bounds[c] for c in ["es_sider_cracking_med", "urals_cracking_nw_europe"]}
r2 = optimize_inputs(fit2, baseline, margins, seed=1)
print({k: round(v, 2) for k, v in r2.best_inputs.items()},
      "->", round(r2.predicted, 3), "(baseline", round(r2.baseline_predicted, 3), ")")
print("inside observed outcome range:", lo <= r2.predicted <= hi)
print("on a bound:", on_bound(r2.best_inputs, margins))
near = ((train["es_sider_cracking_med"] > 12) & (train["urals_cracking_nw_europe"] > 11)).sum()
print("training rows with both margins high (es_sider > 12 and urals > 11):", int(near))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'es_sider_cracking_med': 13.64, 'urals_cracking_nw_europe': 12.8} -&gt; 11.758 (baseline 4.848 )
inside observed outcome range: True
on a bound: ['es_sider_cracking_med', 'urals_cracking_nw_europe']
training rows with both margins high (es_sider &gt; 12 and urals &gt; 11): 30</div>

The answer now sits inside the observed outcome range and the combination of high margins appears in the data. Both inputs still end on their upper bounds, which a linear model always does, so the check is only partly satisfied. These margins are also market outcomes, not things a refinery sets, so the answer has no operational meaning; it is a cleaner demonstration, not a plan.

## The audit as a table

| Check | Where | What a failure means |
|---|---|---|
| Goal met | `converged`, `solver_success`, `warnings` | the row is the best point seen, not a recommendation |
| Outcome range | compare `predicted` with training min and max | the model is extrapolating |
| Inputs on a bound | `on_bound` above | the bounds, not the data, set the answer |
| Expected signs | `expected_signs=`, `sign_check` | the fit disagrees with prior knowledge |
| Second model | refit with a different family | the answer depends on the model's form |
| Decision stability | `decision_stability` | the lever moves with variables that should not matter |
| Support | Chapter 130: Mahalanobis distance, row counts | the combination was never observed |

## When to use this, pros and cons

Run the audit every time. It is cheap, and each failing line is a sentence you can put next to the number when you hand it on. The limits: the checks look for symptoms of extrapolation and collinearity, they cannot establish that a lever causes the outcome, and `decision_stability` was written for `optimize_inputs`-style problems on a single decision vector (it refuses a nested fit without `group=`).

## Dashboard

The Optimise tab runs checks 1 to 4 for you: the amber "did not meet its goal" line, the outside-range sentence, the on-bound sentence and the expected-sign list. It does not run checks 5, 6 or the support check. Chapter 132 shows the three-price answer there with its warnings.

## Summary

- `converged` is the first gate and the weakest; `sign_check`, range and bound checks come next.
- A second model that disagrees is evidence of extrapolation.
- `decision_stability` shows when a recommendation moves with a nuisance input.
- Fix the model (drop duplicates) and re-run the audit rather than trusting a corner.

## Exercises

1. Add `constraints=[{"coef": {"brent": 1, "dubai": -1}, "lb": -5, "ub": 5}]` (a linear constraint: Brent minus Dubai between -5 and 5) to keep Brent and Dubai close, and re-run checks 2 and 3 on the three-price search.
2. Replace the random forest with `boost_tree` and see whether the corner prediction changes.
3. Run `decision_stability` with `sensitivity_method="tornado"` and compare its `at_choice` table.
