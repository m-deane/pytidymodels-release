# Chapter 110: Choosing inputs for a fitted model

![Part XI opener: a path of waypoints climbing a landscape inside constraint walls to the optimum, with a night owl on the peak.](../images/art/art-part11-prescriptive-optimisation.jpg)

![Concept visual: a miner owl and a fitted-model crystal beside a waypoint trail across a fenced field to an optimum beacon.](../images/art/concept-ch50-optimisation-search.jpg)

Chapter 34 (Evaluating a Forecast by the Decision It Drives) costed a forecast after the fact: the gas shipper had a number, acted on it, and paid for the miss. This chapter turns the question round.

You already have a fitted model, and you get to choose some of its inputs. Which values, inside the limits the plant will accept, give the best predicted outcome?

That's the prescriptive question, and the `py_optimize` package answers it by searching a fitted workflow. It never refits the model. Every candidate it scores goes through `fit.predict()`, so the formula or recipe you fitted is applied exactly as it was at training time.

## Learning Objectives

- State the prescriptive question: which inputs, inside limits, give the best predicted outcome from a model that's already fitted
- Run `optimize_inputs` on one continuous lever of a `linear_reg` workflow and read `best_inputs`, `predicted`, `baseline_predicted` and `improvement`
- Read `history`, `n_evals`, `converged`, `method` and `warnings`, and explain why a linear fit needs only 2 logged evaluations
- Show that the search leaves the fit unchanged: it calls `predict()` and never `fit()`
- Switch `objective` between `"maximize"`, `"minimize"` and `"target"`

## Part XI at a glance

Part XI is about one decision problem, worked from several sides. A planner has a fitted model and a handful of levers. The package searches those levers and reports what it found, how it searched and what it couldn't check.

The chapters build in this order:

- **Chapter 110** (this one) sets up the problem with a single continuous lever and shows what comes back.
- **Chapter 111** adds whole-number levers, sets of categorical levels and columns held fixed.
- **Chapter 112** adds plant limits as linear constraints and as callables.
- **Chapter 113** opens up the solver choice: when an exact linear program runs and when a search takes over.
- **Chapter 116** checks the direction of each recommended move against what the engineering says it should be.
- **Chapter 117** runs one search per refinery on a nested fit.
- **Chapter 118** trades margin against sulphur with a desirability score.
- **Chapter 119** covers what the package refuses, what it can't catch, and why a predicted optimum isn't a causal claim.

```mermaid
flowchart LR
    A["Fitted model"] --> B["Baseline row and levers"]
    B --> C["optimize_inputs"]
    C --> D["Constraints (Ch. 112)"]
    C --> E["Solver choice (Ch. 113)"]
    C --> F["Sign check (Ch. 116)"]
    C --> G["Per refinery (Ch. 117)"]
    C --> H["Desirability (Ch. 118)"]
    D --> I["OptimizeResult"]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J["Refusals and limits (Ch. 119)"]
```

*Every later chapter changes one box around the same search call.*

Chapters 114, 115, 120, 126, 127 and 128 sit later in the nav. They cover the named solvers, `surface_kind`, the result tables, the `opt_spec` guards, the MCP tools, and which entry point to call.

Every chapter in the Part uses the same refinery scenario, built by the same code block, so you can run any chapter on its own.

## The refinery scenario

A refinery buys crude, runs it through a crude distillation unit and sells the products. The planner sets 4 things each month: the share of heavy crude in the slate, the share of light crude, the throughput of the crude unit and the number of spot cargoes to buy.

A fifth choice is the conversion unit mode, either `"max_gasoline"` or `"max_distillate"`. The market supplies 2 more columns that the planner can't choose: the 3-2-1 crack spread and the light-heavy crude differential.

The data are **synthetic**. They come from a seeded random number generator so the method can be shown end to end. They aren't plant records or market prices, and no number in this Part is a finding about any real refinery.

Units used throughout:

| Column | Meaning | Unit | Training range |
|---|---|---|---|
| `margin` | gross refining margin (outcome) | $/bbl | |
| `crack` | 3-2-1 crack spread (context) | $/bbl | 6.76 to 27.45 |
| `diff` | light-heavy differential (context) | $/bbl | 1.33 to 10.85 |
| `heavy_share` | heavy crude share of intake | fraction | 0.05 to 0.55 |
| `light_share` | light crude share of intake | fraction | 0.20 to 0.40 |
| `throughput` | crude unit rate | kb/d | 170.2 to 240.0 |
| `cargoes` | spot cargoes bought | per month | 2 to 8 |
| `sulphur` | sulphur in the diesel pool (second response) | ppm | |

The block below builds 360 rows across 3 refineries, fits a `linear_reg` workflow for margin and scores one baseline month.

```python
# FENCE-50-01
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-01", globals())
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

The baseline is an ordinary month: an 18 $/bbl crack, a 6 $/bbl differential, 30% heavy and 30% light crude (the rest is medium sour), 200 kb/d, 5 cargoes and the unit on gasoline. The fit predicts a margin of 19.994 $/bbl for it.

The generator has 2 features that matter later in the Part, and both were put there on purpose. Margin is curved in throughput, peaking near 225 kb/d, and a linear formula can't see the curve (Chapter 113 deals with that). Heavy share also moves against the crack spread in the sample, which Chapter 116 uses to show a slope with the wrong sign.

### Worked example 1: the fitted slopes

Before searching anything, look at what the search will be working with. `extract_outputs()` returns the 3 tidy frames; the second one holds the coefficients.

```python
# FENCE-50-02
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-02", globals())
outputs, coefs, stats = margin_fit.extract_outputs()
print(coefs[["variable", "coefficient", "std_error"]].round(4))
train = stats[(stats["split"] == "train") & stats["metric"].isin(["rmse", "mae", "r_squared"])]
print(train[["metric", "value"]].to_string(index=False))
```

```text
                    variable  coefficient  std_error
0                  Intercept      -6.6273     1.0421
1                      crack       0.5550     0.0312
2                       diff       0.3391     0.0310
3                heavy_share      10.2982     0.9654
4                light_share       3.4051     0.8174
5                 throughput       0.0599     0.0023
6                    cargoes      -0.1193     0.0242
7  unit_mode[T.max_gasoline]      -0.9041     0.0948
   metric     value
     rmse   0.88881
      mae  0.714649
r_squared  0.783308
```

Read the throughput row as a plant manager would. Each extra kb/d through the crude unit adds about 0.06 $/bbl of margin, and the fit says that holds at any rate.

That's a straight line, and a straight line has no peak inside a band. Keep it in mind for the next section.

The fit explains about 78% of the variance in margin, with a typical error near 0.9 $/bbl. That's the yardstick for every gain the search reports. A predicted improvement much smaller than the RMSE is a small move in model terms, whatever the arithmetic says.

The figure below puts the slopes on one scale by multiplying each by the span of its column in the training data, so every bar reads as dollars per barrel across the observed range. Crack is the largest at +11.49 but is a market column the planner can't set. Of the 4 levers, heavy share is worth +5.15, throughput +4.18, light share +0.67 and cargoes -0.72.

![Horizontal bars of the fitted slope times the observed range of each column, with 95 percent intervals: crack +11.49, heavy_share +5.15, throughput +4.18, diff +3.23, light_share +0.67 and cargoes -0.72 dollars per barrel.](../images/ch50_slope_range_effects.png)

## One lever: throughput

Start with the simplest version of the problem. Everything in the baseline stays as it is, except throughput, which the planner may set anywhere from 170 to 240 kb/d. Which rate gives the highest predicted margin?

In plain terms: the planner hands over a typical month and a permitted range for one dial, and asks the model where to set the dial.

### Worked example 2: the throughput search

`decision_vars` maps each lever to its range. A tuple of 2 numbers is a continuous interval. `objective="maximize"` is the default, so it's written out here only to make the intent visible.

```python
# FENCE-50-03
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-03", globals())
result = optimize_inputs(
    margin_fit,
    baseline,
    decision_vars={"throughput": (170.0, 240.0)},
    objective="maximize",
)
print(result.best_inputs)
print(round(result.predicted, 3), round(result.baseline_predicted, 3), round(result.improvement, 3))
print(result.method, result.n_evals, result.converged)
```

```text
{'throughput': 240.0}
22.391 19.994 2.397
linprog 2 True
```

The answer is the top of the range, 240 kb/d. Predicted margin there is 22.391 $/bbl against 19.994 at the baseline, so `improvement` is 2.397 $/bbl. `improvement` is always the gain in the objective, measured so that higher is better.

You can check that number by hand. The fitted slope on throughput is 0.0599, and the move is 40 kb/d.

```python
# FENCE-50-04
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-04", globals())
slope = coefs.loc[coefs["variable"] == "throughput", "coefficient"].iloc[0]
print(round(slope * (240.0 - 200.0), 3))
```

```text
2.397
```

The hand calculation and the search agree. A linear fit has a constant slope, so the best point in a box is always a corner, and with a positive slope the corner is the upper bound.

> **Warning:** The corner answer is only as good as the straight line behind it. The generator in this chapter peaks near 225 kb/d, so the true best rate sits inside the band. The linear fit can't know that. Chapter 113 refits with a squared term and gets a different answer; Chapter 119 shows what happens when the bounds run past the training data.

## What comes back

`optimize_inputs` returns an `OptimizeResult`. It's a dataclass, so `print(result)` dumps every field including the full history frame. Print the fields you want instead.

| Field | What it holds |
|---|---|
| `best_inputs` | dict of the chosen value for each decision variable |
| `predicted` | prediction at `best_inputs`, in outcome units |
| `baseline_predicted` | prediction at the baseline row |
| `improvement` | gain in the objective; higher is better for every objective |
| `history` | one row per logged `predict()` evaluation |
| `n_evals` | number of rows in `history` |
| `converged` | whether the run ended on a feasible point and met its goal: for a target, a prediction within 1e-6 (relative) of it; otherwise the solver reported success (the exact paths always count as success) |
| `solver_success` | the solver's own success flag, which can be `False` on a run that did reach its target |
| `method` | which solver ran |
| `warnings` | plain-text notes about the run |
| `sign_check` | direction checks against expected signs (Chapter 116) |
| `by_group` | per-group results on a nested fit (Chapter 117) |

### Worked example 3: reading the search record

```python
# FENCE-50-05
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-05", globals())
print(result.history)
print(result.warnings)
print(list(result.sign_check.columns), len(result.sign_check))
print(result.by_group)
```

```text
   eval  feasible  violation  predicted  objective  throughput
0     0      True        0.0  19.993547  19.993547       200.0
1     1      True        0.0  22.390566  22.390566       240.0
['No expected signs were provided; optimisation used bounds and constraints only.']
['variable', 'baseline', 'recommended', 'expected_sign', 'direction', 'contradicts'] 0
None
```

`history` has 2 rows. Row 0 is the baseline, scored first so every later row has something to beat. Row 1 is the solution. `feasible` and `violation` matter once constraints arrive in Chapter 112; with only bounds, every row is feasible.

So why only 2 evaluations? `method` says `linprog`.

When the fit is `linear_reg`, the objective is to maximise or minimise, there are no callable constraints, and the prediction moves by the same amount per unit at 2 interior test points (25% and 75% of the way across the range), the package treats the prediction as a straight line in the levers. It reads the slopes off those probes and hands them to SciPy's `linprog`, which solves the linear program exactly. There's nothing left to search, so only the baseline and the answer go into `history`.

The probes do call `predict()`, but they aren't logged. The next example counts every call, which is why `n_evals` and the true number of `predict()` calls differ.

The warning says no expected signs were given, so the run used bounds and constraints only. That's a reminder, and it goes away once you declare signs (Chapter 116). `sign_check` is an empty frame with its full set of columns, and `by_group` is `None` because this is a single workflow fit.

For anything that has to leave Python (a dashboard, a JSON log, an API reply) there's `to_dict()`:

```python
# FENCE-50-06
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-06", globals())
print(list(result.to_dict().keys()))
```

```text
['best_inputs', 'predicted', 'baseline_predicted', 'improvement', 'history', 'n_evals', 'converged', 'solver_success', 'method', 'warnings', 'sign_check', 'by_group']
```

## The model is never refit

This is the property the whole package is built on. The search scores candidate rows through the stored fit. It doesn't re-estimate coefficients, re-prep a recipe or look at the training data again.

Why does that matter to the planner? Because the model the team reviewed and signed off is the one making the recommendation. If the search refit the model on its own candidate rows, the recommendation would come from a model that no reviewer has seen.

### Worked example 4: counting fits and predictions

The block below wraps the workflow's `fit` and the fitted workflow's `predict` with counters, runs the same search, and restores both methods. It also compares the coefficient table before and after, and checks that the baseline dict wasn't changed.

```python
# FENCE-50-07
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-07", globals())
from py_workflows import Workflow

calls = {"fit": 0, "predict": 0}
original_fit = Workflow.fit
original_predict = type(margin_fit).predict

def counted_fit(self, *args, **kwargs):
    calls["fit"] += 1
    return original_fit(self, *args, **kwargs)

def counted_predict(self, *args, **kwargs):
    calls["predict"] += 1
    return original_predict(self, *args, **kwargs)

coefs_before = margin_fit.extract_outputs()[1].copy()
baseline_before = dict(baseline)
Workflow.fit = counted_fit
type(margin_fit).predict = counted_predict
try:
    rerun = optimize_inputs(margin_fit, baseline, {"throughput": (170.0, 240.0)})
finally:
    Workflow.fit = original_fit
    type(margin_fit).predict = original_predict

coefs_after = margin_fit.extract_outputs()[1]
print(calls)
print(rerun.n_evals, rerun.best_inputs)
print(coefs_before.equals(coefs_after), baseline == baseline_before)
```

```text
{'fit': 0, 'predict': 8}
2 {'throughput': 240.0}
True True
```

No call to `fit`. 8 calls to `predict()`: 1 to score the baseline, 4 for the slope probes (each probe point plus a nudged copy), 1 to score the solution, and 2 more to write the baseline and the solution into `history`.

Only 2 of them are logged in `history`, as the last section explained. The coefficient table is identical afterwards, and the baseline dict you passed in is untouched.

The same holds for every method the package runs. When the search can't use an exact solver it evaluates many more rows (Chapter 113 shows runs with hundreds), but each is still one call to `predict()` on a fit that doesn't change.

> **Coming from R?** Base R's `stats::optim()` with `method = "L-BFGS-B"` does bounded search over a function you write, and a common pattern wraps `predict()` inside that function. `optimize_inputs` packages the same idea for a fitted workflow: it builds each candidate row from the baseline, applies the fitted formula or recipe through `predict()`, and keeps the record of what it tried.

## The baseline carries the market

The baseline row does 2 jobs. It's the starting point the answer is measured against, and it supplies every column the planner doesn't choose. Here that means the crack spread and the differential, so each search answers a question about one particular market.

A planner usually wants the answer for more than one market. Loop over the scenarios and keep the fields you care about.

### Worked example 5: 3 market months

The months below all sit inside the training range of `crack` (6.76 to 27.45) and `diff` (1.33 to 10.85).

```python
# FENCE-50-08
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-08", globals())
months = {
    "weak": {"crack": 12.0, "diff": 4.0},
    "typical": {"crack": 18.0, "diff": 6.0},
    "strong": {"crack": 24.0, "diff": 8.0},
}
rows = []
for name, market in months.items():
    month = dict(baseline, **market)
    res = optimize_inputs(margin_fit, month, {"throughput": (170.0, 240.0)})
    rows.append({"market": name, "throughput": res.best_inputs["throughput"],
                 "baseline_margin": round(res.baseline_predicted, 3),
                 "best_margin": round(res.predicted, 3),
                 "improvement": round(res.improvement, 3)})
print(pd.DataFrame(rows).to_string(index=False))
```

```text
 market  throughput  baseline_margin  best_margin  improvement
   weak       240.0           15.985       18.382        2.397
typical       240.0           19.994       22.391        2.397
 strong       240.0           24.002       26.399        2.397
```

The market moves the margin by about 8 $/bbl from weak to strong. It doesn't move the recommendation, and it doesn't move the gain: 2.397 $/bbl in every month.

The next figure shows the same 2.397 gain on top of three different margin levels.

![Grouped bars for the weak, typical and strong market months: baseline margin at 200 kb/d in grey and best margin at 240 kb/d in blue, each pair labelled with the identical improvement of 2.397 dollars per barrel.](../images/ch50_market_months.png)

That's what an additive straight-line formula implies. Nothing in `margin ~ crack + diff + ... + throughput` lets the crack spread change the throughput slope, so the market can only shift the whole line up or down.

If the planner believes a strong crack makes extra throughput worth more, the formula has to say so (an interaction term such as `crack:throughput`), and the throughput slope, with the gain the search reports, can then differ by market. The search can only report what the fit contains.

## Maximise, minimise, or hit a target

Not every plan wants the biggest number. Sometimes the margin model is really a cost model, and the planner wants the smallest. Sometimes there's a budget figure the plan has to land on, and overshooting it is as unwelcome as falling short.

`objective` takes 3 values:

| `objective` | The search prefers | `improvement` |
|---|---|---|
| `"maximize"` | a higher prediction | `predicted - baseline_predicted` |
| `"minimize"` | a lower prediction | `baseline_predicted - predicted` |
| `"target"` | a prediction closer to `target` | baseline distance to target minus new distance |

In every row, a positive `improvement` means the recommendation is better than the baseline on the chosen objective.

### Worked example 6: lowest margin and a margin target

The minimising run is here to show the sign convention; a refinery planning for its lowest margin would be an odd refinery. The target run asks for the throughput that lands predicted margin on 21 $/bbl, say a figure the commercial plan has already booked.

```python
# FENCE-50-09
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-09", globals())
low = optimize_inputs(margin_fit, baseline, {"throughput": (170.0, 240.0)},
                      objective="minimize")
print(low.best_inputs, round(low.predicted, 3), round(low.improvement, 3), low.method)

hit = optimize_inputs(margin_fit, baseline, {"throughput": (170.0, 240.0)},
                      objective="target", target=21.0, seed=1)
print({k: round(v, 3) for k, v in hit.best_inputs.items()})
print(f"{hit.predicted:.9f}", round(hit.improvement, 3), hit.method, hit.n_evals, hit.converged)
```

```text
{'throughput': 170.0} 18.196 1.798 linprog
{'throughput': 216.795}
21.000000000 1.006 differential_evolution+polish 291 True
```

Minimising sends throughput to the floor of 170 kb/d. Predicted margin falls to 18.196, and `improvement` is positive because a lower prediction is what was asked for.

The target run is different in kind. The distance to a target is a V shape, and a linear program can't express it, so `method` reports the search path instead of `linprog`.

The search found the rate where the line crosses 21 $/bbl. Check it against the slope: 1.006 $/bbl above the baseline at 0.0599 per kb/d is about 16.8 kb/d above 200.

`improvement` here is how much closer the prediction got to the target: the baseline sat 1.006 away, and the answer sits essentially on it.

`converged` is `True` because the answer is within 1e-6 of the target, and it's right to 9 decimal places. The search ran its default budget and the solver itself may still report that it hadn't met its own stopping rule. That flag is kept apart in `hit.solver_success`, so a run that reaches its target is never called unconverged just because the solver used up its budget.

Chapter 113 explains the budget arguments and what `converged` means on each solver path. For a target, `converged=False` means the prediction missed the target by more than the tolerance, so check the history.

The `seed=1` makes the search repeatable. Without it, 2 runs can differ in the last few decimal places.

The figure below puts the three objectives on the one fitted line, and draws the target objective as the V it really is.

![Left: predicted margin against throughput for the linear fit, with the baseline and the maximise, minimise and target answers marked, and the noise-free generator as a dashed curve that peaks inside the range. Right: the distance to the 21 dollar target, a V with its minimum at 216.8 kb/d. Drawn from fit.predict and optimize_inputs on the chapter's data.](../images/ch50_throughput_objectives.png)

> **Tip:** `objective="target"` needs `target=`. The package checks this before doing any work, so the mistake costs nothing:

```python
# FENCE-50-10
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-10", globals())
try:
    optimize_inputs(margin_fit, baseline, {"throughput": (170.0, 240.0)}, objective="target")
except ValueError as err:
    print("ValueError:", err)
```

```text
ValueError: objective='target' requires target=
```

## The maths behind the single lever

For the modeller, here's the problem the package solved in this chapter, written out. Let \(\hat f\) be the fitted prediction function, \(b\) the baseline row and \(x\) the decision variables, a subset of the columns. The search solves

\[
x^\star = \arg\max_{x \in [\ell, u]} \; s\big(\hat f(b \oplus x)\big)
\]

where \(b \oplus x\) is the baseline row with the decision columns overwritten by \(x\), and the score \(s\) depends on the objective: \(s(y) = y\) for maximise, \(s(y) = -y\) for minimise, and \(s(y) = -\lvert y - t\rvert\) for a target \(t\). `improvement` is \(s(\hat f(b \oplus x^\star)) - s(\hat f(b))\).

For `linear_reg` with no transformation of the lever, \(\hat f(b \oplus x) = c + \beta^\top x\), where \(c\) collects the contribution of the fixed columns. Maximising a linear function over a box puts each lever at its upper bound when \(\beta_j > 0\) and its lower bound when \(\beta_j < 0\). With \(\beta_{\text{throughput}} = 0.0599\), that's 240 kb/d.

The package doesn't read \(\beta\) from the coefficient table. It estimates slopes from `predict()` itself, by finite differences at the 25% and 75% points of the range, and only uses the linear program when both estimates agree.

That's why a recipe that keeps the prediction linear in the lever still gets the exact solver, and a recipe that bends it doesn't. Chapter 113 tests both.

## Where the rest of the Part goes

This chapter's problem had one lever, no limits beyond its range, and a straight-line model. Real planning has more of everything.

- Cargoes come in whole numbers, and the unit mode is a choice between 2 settings. Chapter 111 handles both, plus columns held at a scenario value.
- Heavy and light crude share one slate, and the coker can only take so much heavy crude. Chapter 112 writes those limits.
- The squared throughput term and the tree models in Chapter 113 move the search off the exact solver.
- Chapter 116 asks whether each recommended move points the way the engineering says it should.
- Chapters 117 and 118 split the decision by refinery and add sulphur as a second response.
- Chapter 119 collects the refusals and the limits of reading a predicted optimum as advice.
- A path of future prices or promotions is the next section. The stored model is still not refit.
- Chapters 129 to 133 run the tools on the bundled `refinery_margins` file: a first search (199), exploring the surface first (200), auditing an answer (201), the dashboard's Optimise tab (202), and desirability and horizon plans (203).

## A path of decisions

`optimize_path` searches one decision column across every row of `new_data`. `reduce` is `"sum"`, `"mean"`, or `"last"`. `scorer="predict"` scores `fit.predict` and still refuses a raw-path engine such as ARIMA. `scorer="forecast"` scores `fit.forecast` (or a `ForecastTable` when the fit has no `forecast`) and allows that engine. `roll_forward=True` is taken ahead of `scorer="forecast"`: each step calls the stored `predict`, then copies the prediction into the next step's outcome lags. An outcome lag is not a lever. A formula fit with `<outcome>_lag_<n>` columns in `new_data` rolls them forward and raises one `UserWarning` naming them. A fit whose recipe builds the lag with `step_lag` needs `history=`, the trailing raw rows with the outcome, or the call raises `ValueError`; Chapter 121 works that case. A nested fit needs `group=`; this call does not stack groups. `optimize_shared` is the shared-budget search, and it requires a nested fit. There is no fairness split: the steeper group can take the whole budget.

`optimize_desirability(..., new_data=, reduce="mean")` reduces each response over the horizon, then maximises the geometric mean of the Derringer–Suich ramps. The composite depends on that reduced path, so the path itself is not unique. The design note is `docs/design/optimisation.md`. The MCP tool that forwards `new_data` and `horizon` is [Chapter 85](44-mcp-for-modelers.md). See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
# FENCE-50-11
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-11", globals())
import pandas as pd
from py_optimize import optimize_desirability, optimize_path, optimize_shared
from py_parsnip import linear_reg
from py_workflows import workflow

train = pd.DataFrame({
    "price": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
    "y": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
})
fit = workflow().add_formula("y ~ price").add_model(linear_reg()).fit(train)
horizon = pd.DataFrame({"price": [1.0, 1.0, 1.0]})
point = optimize_path(
    fit, horizon, {"price": (0.0, 5.0)},
    objective="maximize", reduce="sum", seed=1, n_starts=2, max_evals=8,
)
forecasted = optimize_path(
    fit, horizon, {"price": (0.0, 5.0)},
    objective="maximize", reduce="sum", scorer="forecast",
    seed=1, n_starts=2, max_evals=8,
)
print(point.best_path["price"].tolist(), round(float(point.predicted), 4), point.method)
print(
    forecasted.best_path["price"].tolist(),
    round(float(forecasted.predicted), 4),
    forecasted.method,
)
```

Both paths are `[5.0, 5.0, 5.0]` and the reduced prediction is 30.0. `scorer="predict"` uses `linprog`. `scorer="forecast"` uses `differential_evolution+polish`.

<!-- wave-e-example -->
```python
# FENCE-50-12
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-12", globals())
import pandas as pd
from py_optimize import optimize_path


class PreparedStepLag:
    columns = ["sales"]


class LaggedFit:
    formula = "sales ~ promo"

    def __init__(self):
        self.pre = type("Pre", (), {"prepared_steps": [PreparedStepLag()]})()

    def predict(self, frame):
        row = frame.iloc[0]
        return pd.DataFrame({".pred": [float(row["promo"]) + 0.5 * float(row["sales_lag1"])]})


template = pd.DataFrame({
    "promo": [0.0, 0.0],
    "sales_lag1": [10.0, 0.0],
    "sales": [float("nan"), float("nan")],
})
rolled = optimize_path(
    LaggedFit(), template, {"promo": (0.0, 2.0)},
    objective="maximize", reduce="sum", roll_forward=True,
    seed=1, n_starts=2, max_evals=8,
)
print(rolled.best_path["promo"].tolist(), round(float(rolled.predicted), 4))
```

Promo goes to `[2.0, 2.0]`. Step 0 scores `2 + 0.5 * 10`. Step 1 uses that prediction as `sales_lag1`, so the total is `12.5`. The class name has to contain `lag`, and the lag column has to match `sales_lag1` (or `sales_lag_1`).

<!-- wave-e-example -->
```python
# FENCE-50-13
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-13", globals())
import numpy as np
import pandas as pd
from py_optimize import optimize_shared
from py_parsnip import linear_reg
from py_workflows import workflow

frames = []
for store, slope in (("A", 2.0), ("B", 1.0)):
    spend = np.linspace(0.0, 10.0, 40)
    frames.append(pd.DataFrame({"store": store, "y": slope * spend, "spend": spend}))
nested = (
    workflow()
    .add_formula("y ~ spend")
    .add_model(linear_reg())
    .fit_nested(pd.concat(frames, ignore_index=True), group_col="store", per_group_prep=False)
)
shared = optimize_shared(
    nested,
    baseline={"spend": 0.0},
    decision_vars={"spend": (0.0, 10.0)},
    shared_constraints=[{"coef": {"spend": 1.0}, "ub": 10.0}],
    objective="maximize",
    seed=1,
)
print({group: round(abs(float(shared.best_inputs[group]["spend"])), 4) for group in ("A", "B")})
```

Group A, the steeper slope, receives 10.0 and group B receives 0.0. The shared cap is the sum, 10.

The figure below draws the split and the outcome behind it. Every unit moved from B to A raises the mean prediction, so the search stops at the corner.

![Left: bars of the shared-budget split, group A 10.0 and group B 0.0. Right: mean predicted outcome against the spend given to group A, a rising line from 5.0 to 10.0 with the even split at 7.5 and the search answer at 10.0.](../images/ch50_shared_budget_split.png)

<!-- wave-e-example -->
```python
# FENCE-50-14
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-14", globals())
import numpy as np
import pandas as pd
from py_optimize import optimize_desirability
from py_parsnip import linear_reg
from py_workflows import workflow

def response(column, slope):
    x = np.linspace(0.0, 10.0, 21)
    data = pd.DataFrame({"x": x, column: slope * x})
    return workflow().add_formula(f"{column} ~ x").add_model(linear_reg()).fit(data)

fits = {"sales": response("sales", 1.0), "cost": response("cost", 1.0)}
specs = {
    "sales": {"goal": "maximize", "low": 0.0, "high": 10.0},
    "cost": {"goal": "minimize", "low": 0.0, "high": 10.0},
}
desired = optimize_desirability(
    fits, specs, decision_vars={"x": (0.0, 10.0)},
    new_data=pd.DataFrame({"x": [2.0, 4.0, 6.0]}),
    reduce="mean", seed=1, n_starts=6, max_evals=80,
)
print(round(float(desired.predicted), 4), round(float(desired.best_path["x"].mean()), 4))
```

`predicted` is 0.5. The mean of `best_path["x"]` is 5.0. Sales wants that mean high and cost wants it low, so the composite peaks where the reduced path sits in the middle of 0 to 10. A different seed can move the three steps and keep the same mean.

The figure below plots the two ramps and their geometric mean against the mean of the path. Look for the single peak where the ramps cross.

![Lines of sales desirability rising from 0 to 1, cost desirability falling from 1 to 0 and their geometric mean, an arch that peaks at 0.5 where the mean of x is 5. The optimize_desirability answer is marked on the peak.](../images/ch50_desirability_tradeoff.png)

## Reading a result as tables

A result carries more than the answer, and `print(result)` dumps all of it. Two readers cut it down. `tidy()` gives one row per decision variable, with the baseline beside the recommended value. `glance()` gives one row for the run. `baseline_inputs` is the dictionary behind the `baseline` column: the decision variables as the search started, keyed the same way as `best_inputs`.

`to_frame(result)` from `py_optimize.result_access` is `tidy()` plus `delta` (`recommended` minus `baseline`). `result_summary(result)` is `to_dict()` plus `baseline_inputs`. `decision_note(result)` is one paragraph. `decision_stability` from `py_optimize.decision_stability` re-solves after a shock to a context column. Chapter 148 runs that search: baseline `x=1`, `z=2`, target prediction 5, unshocked `x=3`. `ModelStory` on an `OptimizeResult` raises `AttributeError`. Build the story on the fit and paste `decision_note` beside it.

The block below searches 2 levers at once, with the slate budget from Chapter 112 so the heavy share can't take all the intake.

```python
# FENCE-50-15
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-15", globals())
two_lever = optimize_inputs(
    margin_fit, baseline,
    {"heavy_share": (0.05, 0.55), "throughput": (170.0, 240.0)},
    constraints={"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70})
print(two_lever.tidy())
print(two_lever.baseline_inputs)
```

```text
      variable  baseline  recommended
0  heavy_share       0.3          0.4
1   throughput     200.0        240.0
{'heavy_share': 0.3, 'throughput': 200.0}
```

The planner moves heavy share from 0.30 to 0.40 and throughput from 200 to 240 kb/d. The budget is what stops heavy share at 0.40: light share stays at its baseline of 0.30, and the two together may reach 0.70 of intake.

```python
# FENCE-50-16
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-16", globals())
print(two_lever.glance().T)
print(result.tidy())
```

```text
                            0
method                linprog
predicted           23.420385
baseline_predicted  19.993547
improvement          3.426838
n_evals                     2
converged                True
solver_success           True
n_warnings                  1
     variable  baseline  recommended
0  throughput     200.0        240.0
```

`glance()` reads as a log line: the solver, the gain of 3.427 $/bbl, the 2 evaluations an exact linear program needs, and one warning (no expected signs were declared). The table is transposed to fit the page. The second frame is `tidy()` on the single-lever result from Worked example 2. On a nested or shared-budget result `tidy()` gains a leading `group` column, and `glance()` keeps NaN in its three top-line columns (Chapter 117).

## Reading a horizon search as a table

A horizon search picks one value of the lever for every row of `new_data`. `path_table()` lays the answer out one row per step: the step number, the chosen lever value and the model's prediction for that step. The predictions are the ones the search scored, not a second call to the model, so reducing the column with the search's `reduce` gives back `predicted`.

The horizon here is 4 consecutive rows of the north refinery's data with the outcome columns removed. They stand in for 4 planning months whose market is known.

```python
# FENCE-50-17
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-17", globals())
import warnings
from py_optimize import optimize_path

north = refinery_data[refinery_data["refinery"] == "north"]
horizon = north.tail(4).drop(columns=["margin", "sulphur"]).reset_index(drop=True)
path = optimize_path(margin_fit, horizon, {"throughput": (170.0, 240.0)}, seed=1)
table = path.path_table()
print(table.round(3))
print(round(table[".pred"].sum(), 3), round(path.predicted, 3), path.method)
```

```text
   .step  throughput   .pred
0      0       240.0  22.083
1      1       240.0  22.602
2      2       240.0  23.360
3      3       240.0  23.390
91.434 91.434 linprog
```

Throughput goes to 240 at every step, and the sum of the 4 step predictions, 91.434, equals `predicted`. The default `scorer="predict"` calls `fit.predict` and, on a linear fit, solves the horizon exactly.

`scorer="forecast"` scores through `fit.forecast` instead. That is how a raw-path time-series fit such as ARIMA is searched, because `predict` refuses those. On this linear fit it gives the same table through a different solver.

```python
# FENCE-50-18
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-18", globals())
fcst = optimize_path(margin_fit, horizon, {"throughput": (170.0, 240.0)},
                     scorer="forecast", seed=1)
print(fcst.method, fcst.path_table().columns.tolist())
print(round(fcst.path_table()[".pred"].sum(), 3), round(fcst.predicted, 3))
```

```text
differential_evolution+polish ['.step', 'throughput', '.pred']
91.434 91.434
```

The path and the total are the same, but `method` shows the search ran as a derivative-free `differential_evolution+polish`: a forecast scorer is a black box, so the exact solver isn't used. Reach for it only when the model needs it.

`roll_forward=True` is for fits that use last month's outcome as a predictor. The search then feeds each step's prediction into the next step's lag instead of reading a lag from the data. To show it, the block refits the north model with a `margin_lag_1` column.

```python
# FENCE-50-19
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-19", globals())
lagged = refinery_data[refinery_data["refinery"] == "north"].copy()
lagged["margin_lag_1"] = lagged["margin"].shift(1)
lagged = lagged.dropna()
lag_fit = workflow().add_formula(formula + " + margin_lag_1").add_model(linear_reg()).fit(lagged)
lag_horizon = lagged.tail(4).drop(columns=["margin", "sulphur"]).reset_index(drop=True)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    rolled = optimize_path(lag_fit, lag_horizon, {"throughput": (170.0, 240.0)},
                           roll_forward=True, seed=1)
print(str(caught[0].message).split(". ")[0])
print(rolled.path_table().round(3))
print(round(lag_fit.extract_outputs()[1].set_index("variable").loc["margin_lag_1", "coefficient"], 4))
```

```text
WorkflowFit declares no outcome-lag step, so new_data columns ['margin_lag_1'] are treated as lags of 'margin' and rolled forward from row 0
   .step  throughput   .pred
0      0       240.0  21.960
1      1       240.0  22.791
2      2       240.0  23.472
3      3       240.0  23.745
-0.0098
```

The warning is the library telling you which columns it treated as outcome lags. The path moves a little: 21.960 at step 0 against 22.083 before, and the later steps differ too. The lag coefficient is only -0.0098, so this model barely depends on last month's margin, and rolling it forward changes the totals by a fraction of a dollar. A fit with a strong autoregressive term would show a much bigger gap between rolled and un-rolled paths.

## Ramps and several responses

`optimize_desirability` turns each response into a 0 to 1 score with a ramp, then maximises the weighted geometric mean. The ramp itself is `derringer_desirability`, in `py_recipes.selection`, and it can be used on its own to see what a spec means before running a search. Arguments are the series, the goal (`"maximize"`, `"minimize"` or `"target"`), the `low` and `high` ends of the ramp, and the `exponent`. A target goal also needs `target`, strictly between `low` and `high`.

```python
# FENCE-50-20
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-20", globals())
from py_recipes.selection import derringer_desirability

ppm = pd.Series([10.0, 14.0, 18.0, 22.0, 26.0])   # diesel-pool sulphur, ppm
print(derringer_desirability(ppm, "minimize", 12.0, 24.0, 1.0).round(3).tolist())
print(derringer_desirability(ppm, "minimize", 12.0, 24.0, 2.0).round(3).tolist())
print(derringer_desirability(ppm, "target", 8.0, 28.0, 1.0, target=18.0).round(3).tolist())
```

```text
[1.0, 0.833, 0.5, 0.167, 0.0]
[1.0, 0.694, 0.25, 0.028, 0.0]
[0.2, 0.6, 1.0, 0.6, 0.2]
```

For minimising sulphur between 12 and 24 ppm, 10 ppm scores 1 and 26 ppm scores 0. A straight ramp scores 18 ppm at 0.5. An exponent of 2 bends the ramp so that mid-range values score lower (0.25 at 18 ppm) and only readings near 12 ppm earn a high score. The target ramp peaks at 1.0 for 18 ppm, scores 0.6 four ppm either side and 0.2 eight ppm either side. Readings at 8 or 28 ppm would score 0.

> **Note:** `derringer_desirability` takes `exponent`, not `scale`. The `scale` spelling (the one `desirability2` and `py_tune` use) is accepted as an alias only inside the spec dictionaries that `optimize_desirability` reads.

The next block searches heavy share and throughput for a margin that is high and a sulphur level that is low. The margin ramp runs from 18 to 26 $/bbl and the sulphur ramp from 22 ppm down to 12 ppm, with an exponent of 2. The same spec is then written with `scale`, and a spec that gives both with different values.

```python
# FENCE-50-21
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-21", globals())
sulphur_fit = (workflow().add_formula(formula.replace("margin", "sulphur", 1))
               .add_model(linear_reg()).fit(refinery_data))
fits = {"margin": margin_fit, "sulphur": sulphur_fit}
dv = {"heavy_share": (0.05, 0.55), "throughput": (170.0, 240.0)}
ramp = {"margin": {"goal": "maximize", "low": 18.0, "high": 26.0}}
by_exponent = dict(ramp, sulphur={"goal": "minimize", "low": 12.0, "high": 22.0, "exponent": 2.0})
by_scale = dict(ramp, sulphur={"goal": "minimize", "low": 12.0, "high": 22.0, "scale": 2.0})
a = optimize_desirability(fits, by_exponent, baseline, dv, seed=1)
b = optimize_desirability(fits, by_scale, baseline, dv, seed=1)
print(round(a.predicted, 4), round(b.predicted, 4), a.best_inputs == b.best_inputs)
print({k: round(v, 2) for k, v in a.responses.items()})
both = dict(ramp, sulphur={"goal": "minimize", "low": 12.0, "high": 22.0, "exponent": 2.0, "scale": 3.0})
try:
    optimize_desirability(fits, both, baseline, dv, seed=1)
except ValueError as err:
    print("ValueError:", str(err).split(". ")[0])
```

```text
0.523 0.523 True
{'margin': 20.19, 'sulphur': 12.0}
ValueError: desirability for 'sulphur' gives scale=3.0 and exponent=2.0, which disagree
```

The two spellings give the identical search and the identical answer, 0.523. A spec that states both with different values raises a `ValueError` instead of picking one. The answer pushes sulphur to the floor of its ramp (12.00 ppm, a score of 1) and settles for a margin of 20.19 $/bbl, below the 22.39 a throughput-only search reached. That's the geometric mean working as intended: neither response may sit at zero.

Pass `new_data` instead of `baseline` and the same search runs over a horizon. Each response is reduced over the steps (`reduce="mean"` by default), the composite is built from the reduced values, and `path_table()` carries one `.pred_<response>` column per response.

```python
# FENCE-50-22
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/50-prescriptive-optimisation.md", "FENCE-50-22", globals())
best = optimize_desirability(fits, by_exponent, decision_vars=dv, new_data=horizon,
                             reduce="mean", seed=1)
print(best.path_table().round(3))
print(round(best.predicted, 4), {k: round(v, 3) for k, v in best.responses.items()})
try:
    optimize_desirability(fits, by_exponent, baseline, dv, scorer="forecast")
except ValueError as err:
    print("ValueError:", str(err).split(". ")[0])
```

```text
   .step  heavy_share  throughput  .pred_margin  .pred_sulphur
0      0         0.05       240.0        19.055         12.530
1      1         0.05       240.0        21.075         12.414
2      2         0.05       240.0        21.923         12.488
3      3         0.05       240.0        21.130         11.007
0.5847 {'margin': 20.796, 'sulphur': 12.11}
ValueError: scorer='forecast' and roll_forward=True need new_data: a forecast/roll forward needs a horizon frame
```

The composite, 0.5847, has no per-step column because it belongs to the whole horizon. The per-step predictions are there instead. Asking for a forecast scorer with no horizon is an undefined combination, since a forecast needs steps to forecast over, and it raises a `ValueError` that says so.

> **Note:** The same problems can be built one verb at a time with `opt_spec()`, `set_objective()`, `add_constraint()` and `set_engine()`. Chapter 125 teaches that interface.

## Summary

You have a fitted model and some inputs you control. `optimize_inputs(fit, baseline, decision_vars)` searches those inputs and scores every candidate through `fit.predict()`, so the fit is never re-estimated. On the refinery margin model, one throughput lever between 170 and 240 kb/d went to 240, lifting predicted margin from 19.994 to 22.391 $/bbl. The fitted slope times the 40 kb/d move gives the same 2.397.

`OptimizeResult` reports the answer (`best_inputs`, `predicted`), the comparison (`baseline_predicted`, `improvement`) and the record of the run (`history`, `n_evals`, `converged`, `method`, `warnings`). A `linear_reg` fit with a lever that enters linearly goes to an exact linear program and logs 2 evaluations. `objective` picks maximise, minimise or a target, and `improvement` is positive whenever the answer beats the baseline on that objective.

A straight-line fit always answers with a corner. Chapter 111 adds integer and categorical levers and columns held fixed.

## Exercises

1. Search `light_share` alone over its training range (0.20 to 0.40) on the baseline. Predict the answer and the `improvement` from the coefficient table before you run it, then check both.

2. Search `crack` over 6.76 to 27.45. The call runs. Explain why the result is useless as advice even though every number in it is correct.

3. Set the baseline throughput to 230 and rerun Worked example 2. Which fields change, and which don't? Explain the change in `improvement` with the fitted slope.

4. Run the target search from Worked example 6 with `target=26.0`. Where does throughput end up, and what does `improvement` tell you about how close the search got? (Hint: work out the highest margin the line can reach inside the band.)

5. Repeat Worked example 4 with `objective="target", target=21.0, seed=1`. How many `predict()` calls are made, how many rows are in `history`, and does `fit` get called?
