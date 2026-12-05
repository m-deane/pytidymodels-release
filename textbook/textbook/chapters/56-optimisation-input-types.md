# Chapter 111: Integer, categorical and fixed inputs

Chapter 110 searched one lever, crude-unit throughput, which can sit anywhere between 170 and 240 kb/d. Most refinery levers aren't that tidy.

A trader buys 2 spot cargoes or 3, and a cargo of 2.7 doesn't exist. The conversion unit runs in max-gasoline mode or max-distillate mode, with nothing in between. And some columns aren't levers at all: the crack spread is whatever the market says it is this month.

This chapter is about telling the search which kind of input each column is. Get that right and every recommendation is something the plant can do. Get it wrong and you'll be handed 3.27 cargoes.

## Learning Objectives

- Write each `decision_vars` form: `(low, high)`, `(low, high, "integer")`, the dict form with `"type": "integer"`, and a list of levels
- Explain why a list of numbers is a set of levels and a two-number tuple is an interval
- Hold a column constant with `fixed=` and know when `fixed` and `baseline` differ
- Read what happens when the baseline sits outside the bounds or levels you give
- Recognise the errors for a bad spec, a fixed/decision overlap and a missing baseline column

## Levers that come in whole units

Here's the plain version for the planner. Each column you hand to `optimize_inputs` gets one of 3 labels:

| Kind | Refinery example | How you write it |
|---|---|---|
| Continuous | throughput, kb/d | `(170.0, 240.0)` |
| Integer | spot cargoes per month | `(2, 8, "integer")` |
| Categorical | conversion-unit mode | `["max_gasoline", "max_distillate"]` |

Anything you don't list stays where the baseline row puts it. If you want to pin a column to a value other than the baseline's, for a scenario, you use `fixed=`.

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

The baseline month runs 200 kb/d, buys 5 cargoes and keeps the unit on max gasoline. The fit predicts a margin of 19.994 $/bbl for it. In the training data, `cargoes` takes every whole value from 2 to 8, and `unit_mode` holds two strings.

## Integer cargoes

Each spot cargo carries freight and demurrage, so the fitted margin falls by about 0.12 $/bbl per extra cargo. The search should cut cargoes. The question is how you say "whole numbers only".

There are two spellings, and they mean the same thing. A third tuple entry of `"integer"`, or a dict with `"type": "integer"`:

```python
def report(result):
    print(result.best_inputs)
    print(f"predicted {result.predicted:.3f} | baseline {result.baseline_predicted:.3f}"
          f" | improvement {result.improvement:.3f} | {result.method}, {result.n_evals} evals")

as_tuple = optimize_inputs(margin_fit, baseline, {"cargoes": (2, 8, "integer")})
as_dict = optimize_inputs(margin_fit, baseline,
                          {"cargoes": {"low": 2, "high": 8, "type": "integer"}})
report(as_tuple)
report(as_dict)
print(as_tuple.warnings)
```

```text
{'cargoes': 2}
predicted 20.351 | baseline 19.994 | improvement 0.358 | milp, 2 evals
{'cargoes': 2}
predicted 20.351 | baseline 19.994 | improvement 0.358 | milp, 2 evals
['No expected signs were provided; optimisation used bounds and constraints only.']
```

Both forms drop to the floor of 2 cargoes and gain 0.358 $/bbl. That's 3 cargoes times the fitted slope, which is about 0.119.

The `method` reads `milp`: a mixed-integer linear program solved the problem exactly. Chapter 113 covers why and when that solver runs. The warning about expected signs belongs to Chapter 116; you can ignore it for now.

The dict form earns its keep when the spec is built in code, say from a config file, or when you want the names on the page. It also accepts `"lb"` and `"ub"` in place of `"low"` and `"high"`.

So what if you forget the marker? Drop `"integer"` and the same bounds become a continuous interval:

```python
as_interval = optimize_inputs(margin_fit, baseline, {"cargoes": (2, 8)})
report(as_interval)
print(type(as_tuple.best_inputs["cargoes"]).__name__,
      type(as_interval.best_inputs["cargoes"]).__name__)
```

```text
{'cargoes': 2.0}
predicted 20.351 | baseline 19.994 | improvement 0.358 | linprog, 2 evals
int float
```

Same answer, because a linear fit always lands on a corner of the box and the corners are whole numbers. The only trace is a float `2.0` where you'd expect an `int`.

That luck runs out the moment the best point sits inside the range. Ask for a target margin of 20.2 $/bbl, which lies between the predictions for 3 and 4 cargoes:

```python
for spec in [(2, 8), (2, 8, "integer")]:
    hit = optimize_inputs(margin_fit, baseline, {"cargoes": spec},
                          objective="target", target=20.2, seed=3)
    report(hit)
```

```text
{'cargoes': 3.268804428979735}
predicted 20.200 | baseline 19.994 | improvement 0.206 | differential_evolution+polish, 323 evals
{'cargoes': 3}
predicted 20.232 | baseline 19.994 | improvement 0.174 | enumeration, 8 evals
```

The continuous run hits 20.2 to 3 decimals by buying 3.27 cargoes. You can't charter 27% of a ship. The integer run returns 3 cargoes and lands 0.032 $/bbl above the target, which is the closest any whole number gets.

Look at the method too. With the integer marker the search took 8 evaluations: the baseline row plus each of the 7 whole values from 2 to 8.

When the search path runs, an integer range with 32 or fewer values is listed and scored one by one (the cap is `CATEGORICAL_ENUM_CAP = 32` in `py_optimize/search.py`). A wider integer range stays inside the evolutionary search, so a lever running from 0 to 10,000 doesn't turn into a 10,001-row grid.

The figure below shows why the continuous answer cannot be bought.

![Predicted margin against spot cargoes: a straight falling line with dots at the 7 whole values, a dashed target line at 20.2, the continuous answer at 3.27 cargoes marked with a diamond and the integer answer at 3 cargoes marked with a star just above the target.](../images/ch56_integer_target.png)

> **Tip:** Mark every count as `"integer"` even when today's linear fit happens to return a whole number. The day you switch the objective to a target, or swap in a tree model, the marker is what keeps the answer buyable.

## Unit mode as a set of levels

The conversion unit is either on max gasoline or on max distillate. You hand the search the list of levels it may pick from:

```python
modes = optimize_inputs(margin_fit, baseline,
                        {"unit_mode": ["max_gasoline", "max_distillate"]})
report(modes)
print(modes.history[["eval", "predicted", "unit_mode"]])
```

```text
{'unit_mode': 'max_distillate'}
predicted 20.898 | baseline 19.994 | improvement 0.904 | enumeration, 2 evals
   eval  predicted       unit_mode
0     0  19.993547    max_gasoline
1     1  20.897604  max_distillate
```

With one categorical lever and 2 levels, there's nothing to search. The method is `enumeration`: score each level and keep the best. Max distillate wins by 0.904 $/bbl, which is the size of the fitted `unit_mode[T.max_gasoline]` coefficient with its sign flipped.

The dict spelling exists here too, with `"type": "categorical"` and a `"levels"` key:

```python
modes_dict = optimize_inputs(
    margin_fit, baseline,
    {"unit_mode": {"type": "categorical", "levels": ["max_gasoline", "max_distillate"]}})
print(modes_dict.best_inputs, modes_dict.method)
```

```text
{'unit_mode': 'max_distillate'} enumeration
```

Now the rule that trips people up. **A list is always a set of levels, even when it holds numbers.** A tuple of 2 numbers is an interval. So `{"cargoes": [2, 4, 6]}` offers exactly 3 choices, and `{"cargoes": (2, 6)}` offers everything from 2 to 6.

That's useful. Say cargoes come in pairs because the terminal books berths 2 at a time: `[2, 4, 6, 8]` says so directly. Use the integer tuple when every whole value is legal, and the list when only some are.

> **Coming from R?** In `dials`, a qualitative parameter takes a vector of `values` and a quantitative one takes `range = c(lo, hi)`. `py_optimize` makes the same split, with a Python list for the values and a tuple for the range.

## Mixing the three kinds

A real decision touches several levers at once. One `decision_vars` dict can hold all three kinds, and the order you write them in is the order you'll see in `best_inputs` and `history`:

```python
levers = {"throughput": (170.0, 240.0),
          "cargoes": (2, 8, "integer"),
          "unit_mode": ["max_gasoline", "max_distillate"]}
mixed = optimize_inputs(margin_fit, baseline, levers)
report(mixed)
print(mixed.history[["eval", "predicted", "throughput", "cargoes", "unit_mode"]])
```

```text
{'throughput': 240.0, 'cargoes': 2, 'unit_mode': 'max_distillate'}
predicted 23.652 | baseline 19.994 | improvement 3.659 | milp, 2 evals
   eval  predicted  throughput  cargoes       unit_mode
0     0  19.993547       200.0        5    max_gasoline
1     1  23.652385       240.0        2  max_distillate
```

Run the crude unit flat out, buy the fewest cargoes, and switch to distillate. The gain of 3.659 $/bbl is the sum of the three single-lever gains you'd get from this fit (2.397 for throughput from Chapter 110, plus 0.358 and 0.904 from above). It adds up because the formula has no interaction terms, so each lever's effect doesn't depend on the others.

The figure below stacks the three single-lever gains onto the baseline.

![Waterfall chart: the 19.994 baseline, then +2.397 from throughput, +0.358 from integer cargoes and +0.904 from the distillate mode, landing on the 23.652 predicted by the joint search. The vertical axis starts at 18.](../images/ch56_additive_gains.png)

The history has 2 rows because the exact solver goes straight to the answer. Row 0 is always the baseline, projected onto the levers. More on "projected" below.

> **Warning:** The 240 kb/d answer is a corner of the box you drew. This linear fit can't see that the margin in the generator peaks near 225 kb/d. Chapter 113 fits the curve and gets a different answer; Chapter 119 covers what happens when the box runs past the training data.

## Holding columns with fixed

The crack spread and the crude differential sit in the formula, but the refinery doesn't set them. They're context. The baseline gives them values, and they stay put.

Sometimes you want a different context without editing the baseline. The planning team asks: "If cracks fall to 14 $/bbl and we've already committed the unit to distillate, how hard should we run?" That's what `fixed=` is for:

```python
low_crack = optimize_inputs(margin_fit, baseline, {"throughput": (170.0, 240.0)},
                            fixed={"unit_mode": "max_distillate", "crack": 14.0})
report(low_crack)

edited = {**baseline, "unit_mode": "max_distillate", "crack": 14.0}
same = optimize_inputs(margin_fit, edited, {"throughput": (170.0, 240.0)})
report(same)
```

```text
{'throughput': 240.0}
predicted 21.074 | baseline 18.677 | improvement 2.397 | linprog, 2 evals
{'throughput': 240.0}
predicted 21.074 | baseline 18.677 | improvement 2.397 | linprog, 2 evals
```

Both runs print the same numbers. So `fixed` does one job: it overwrites baseline values, and it does so for the baseline row too.

That's why `baseline_predicted` drops from 19.994 to 18.677. The improvement is measured inside the low-crack scenario, against a refinery that also faces 14 $/bbl cracks. That's the comparison a planner wants.

Then why have `fixed` at all? Because it keeps one baseline as the record of "this month as it stands" and lets you lay scenarios over it without copying dicts around. It reads well in a loop:

```python
rows = []
for crack_value in [14.0, 18.0, 22.0]:
    res = optimize_inputs(margin_fit, baseline, levers, fixed={"crack": crack_value})
    rows.append({"crack": crack_value, **res.best_inputs,
                 "predicted": round(res.predicted, 3),
                 "baseline": round(res.baseline_predicted, 3),
                 "improvement": round(res.improvement, 3)})
print(pd.DataFrame(rows))
```

```text
   crack  throughput  cargoes       unit_mode  predicted  baseline  improvement
0   14.0       240.0        2  max_distillate     21.432    17.773        3.659
1   18.0       240.0        2  max_distillate     23.652    19.994        3.659
2   22.0       240.0        2  max_distillate     25.873    22.214        3.659
```

The recommendation doesn't move. Margin moves by about 2.2 $/bbl for every 4 $/bbl of crack, but the levers' best settings and the 3.659 gain stay the same in all 3 rows. That's the additive formula again: with no `crack:throughput` term, the crack spread lifts every candidate by the same amount and can't change which one wins.

The figure below shows the table as bars.

![Grouped bars for crack set to 14, 18 and 22 dollars per barrel with fixed: baseline_predicted in grey and the best predicted margin in blue, every pair labelled with the same gain of 3.659 dollars per barrel.](../images/ch56_fixed_crack_scenarios.png)

If you believe the best throughput really does depend on the crack, the fix belongs in the model (an interaction term, or a model that can learn one). The search will faithfully report whatever the fit says.

`fixed` accepts any column name, but it warns about one the fit never saw:

```python
typo = optimize_inputs(margin_fit, baseline, {"throughput": (170.0, 240.0)},
                       fixed={"crak": 14.0})
report(typo)
print(typo.warnings[0])
```

```text
{'throughput': 240.0}
predicted 22.391 | baseline 19.994 | improvement 2.397 | linprog, 2 evals
fixed names column(s) ['crak'] that are not in the fit's training data, so predict() does not read them and they cannot move the prediction. Check the spelling.
```

`crak` isn't a column of the training data, so it's carried along and ignored. The run is the plain baseline case, with cracks still at 18, and the first warning names the column that was dropped.

The check compares names with the training data only, so a real column that the formula leaves out passes without a warning. Check that `baseline_predicted` moved when you expect it to move.

> **Note:** A column can't be searched and held at the same time. Putting `throughput` in both `decision_vars` and `fixed` raises a `ValueError`, shown in the errors section below.

## When the baseline is not a legal choice

The baseline row is where the search starts and what the improvement is measured against. Before it scores anything, `optimize_inputs` moves the baseline's lever values onto the legal set: clipped into each interval, rounded for integers, matched to a level for categoricals. Then it scores that projected row and calls it `baseline_predicted`.

Most of the time you won't notice. But suppose this month's plan has the crude unit at 260 kb/d after a debottleneck, and you ask the search to stay inside the old 170 to 240 range:

```python
overfull = optimize_inputs(margin_fit, {**baseline, "throughput": 260.0},
                           {"throughput": (170.0, 240.0)})
report(overfull)
print(overfull.history[["eval", "predicted", "throughput"]])
print(overfull.warnings[0])
```

```text
{'throughput': 240.0}
predicted 22.391 | baseline 22.391 | improvement 0.000 | linprog, 2 evals
   eval  predicted  throughput
0     0  22.390566       240.0
1     1  22.390566       240.0
The baseline value 260.0 for 'throughput' is outside its decision bounds or levels, so baseline_predicted and improvement are scored at 240.0 instead.
```

The baseline at 260 kb/d was never scored. Row 0 shows it already clipped to 240, so `baseline_predicted` is the prediction at 240 and the improvement is 0.0. The warning says which lever moved and where to.

A planner reading "improvement 0.000" without the warning would conclude the current plan is already the best. But the row that was scored is the clipped one, at 240 kb/d.

The same thing happens with levels. Here the baseline buys 5 cargoes, but the lever only offers 2, 4 or 6:

```python
for start in [5, 4]:
    res = optimize_inputs(margin_fit, {**baseline, "cargoes": start}, {"cargoes": [2, 4, 6]})
    print("baseline cargoes", start)
    report(res)
```

```text
baseline cargoes 5
{'cargoes': 2}
predicted 20.351 | baseline 20.351 | improvement 0.000 | enumeration, 2 evals
baseline cargoes 4
{'cargoes': 2}
predicted 20.351 | baseline 20.113 | improvement 0.239 | enumeration, 2 evals
```

When the baseline value is one of the levels (4), it's scored as is and the improvement of 0.239 is real. When it isn't (5), it's mapped to the first level in the list, 2, and the improvement reads 0.0 even though moving from 5 cargoes to 2 gains about 0.358 $/bbl. That run carries the same baseline warning, naming `cargoes` and the value 5.

The figure below shows where each baseline was scored, for the 260 kb/d and the 5-cargo cases. The orange diamond is the row that `improvement` is measured from.

![Two panels of predicted margin. Left: throughput line with the 260 kb/d baseline at 23.589 clipped to 240 kb/d at 22.391. Right: cargoes line with the baseline of 5 at 19.994 mapped to level 2 at 20.351, and a baseline of 4 scored as is at 20.113.](../images/ch56_baseline_projection.png)

So the rule for reading results: **`improvement` compares against the baseline as projected onto your levers.** If the baseline sits outside the bounds or levels, a warning says so. Score it yourself with `margin_fit.predict()` and do the subtraction.

A lever that's missing from the baseline altogether is handled differently. A numeric lever starts at the middle of its interval and a categorical lever starts at its first level:

```python
no_throughput = {k: v for k, v in baseline.items() if k != "throughput"}
mid = optimize_inputs(margin_fit, no_throughput, {"throughput": (170.0, 240.0)})
report(mid)
print(mid.history[["eval", "predicted", "throughput"]])
```

```text
{'throughput': 240.0}
predicted 22.391 | baseline 20.293 | improvement 2.097 | linprog, 2 evals
   eval  predicted  throughput
0     0  20.293175       205.0
1     1  22.390566       240.0
```

The starting row has 205 kb/d, the midpoint of 170 and 240. The best inputs are unchanged, and the improvement is measured from 205.

That's fine for a quick look, but the number won't match the plant's actual month. Put the plant's actual value in the baseline when you have one.

### A level the model never saw

What if a level wasn't in the training data? Say the engineers want to price a max-jet mode the unit has never run:

```python
jet = optimize_inputs(margin_fit, baseline, {"unit_mode": ["max_gasoline", "max_jet"]})
report(jet)
print(jet.history[["eval", "feasible", "violation", "predicted", "unit_mode"]])
for message in jet.warnings:
    print("-", message.split(" Expected levels")[0])
```

```text
{'unit_mode': 'max_gasoline'}
predicted 19.994 | baseline 19.994 | improvement 0.000 | enumeration, 3 evals
   eval  feasible  violation  predicted     unit_mode
0     0      True        0.0  19.993547  max_gasoline
1     1      True        0.0  19.993547  max_gasoline
2     2     False        1.0        NaN       max_jet
- predict() failed on the candidate row {'unit_mode': 'max_jet'}, so the exact linear program was not used (ValueError: New factor levels found in 'unit_mode': {'max_jet'}.
- predict() failed on 1 candidate row(s), which were recorded as infeasible. First failure at {'unit_mode': 'max_jet'}: ValueError: New factor levels found in 'unit_mode': {'max_jet'}.
- No expected signs were provided; optimisation used bounds and constraints only.
```

There's no exception. The `max_jet` row couldn't be scored, so it's logged with a `NaN` prediction and marked infeasible, and the search returns the one level it could score.

The loop cuts each message before the list of expected levels, because that list prints in a different order from run to run.

The first 2 warnings name the cause. The exact solver gave up because `predict()` failed on the `max_jet` row, and the search then logged that row as infeasible. Both carry the error from the fit, a level it can't encode.

Calling the fit directly gives the same message:

```python
try:
    margin_fit.predict(pd.DataFrame([{**baseline, "unit_mode": "max_jet"}]))
except ValueError as err:
    print(str(err).split(". Expected")[0])
```

```text
New factor levels found in 'unit_mode': {'max_jet'}
```

So read the warnings, or scan `history` for `NaN` in `predicted`, whenever you pass levels. A model can't tell you about a mode it has never seen, and no search fixes that. The fix is data from the new mode, or an engineering estimate kept outside the fit.

## Spec errors

Most mistakes in `decision_vars` and `fixed` fail before any prediction runs. Here are 5 of them in one loop:

```python
bad_calls = [
    dict(decision_vars={"throughput": (170.0, 240.0)}, fixed={"throughput": 200.0}),
    dict(decision_vars={"throughput": (170.0, 240.0, "float")}),
    dict(decision_vars={"throughput": "170-240"}),
    dict(decision_vars={"throughput": (240.0, 170.0)}),
    dict(decision_vars={"cargoes": {"low": 2, "type": "integer"}}),
]
for call in bad_calls:
    try:
        optimize_inputs(margin_fit, baseline, **call)
    except ValueError as err:
        print(err)
```

```text
columns ['throughput'] are in both decision_vars and fixed; a column cannot be searched and held constant
decision variable 'throughput': a third tuple entry must be 'integer', got 'float'
decision variable 'throughput' has unsupported bound spec '170-240'. Use (low, high), (low, high, 'integer'), a dict, or a list of levels.
decision variable 'throughput' has low > high (240.0 > 170.0)
decision variable 'cargoes' needs a 'high' bound
```

Each message names the column and what's wrong with it. Two are worth a second look.

The third tuple entry accepts only the integer marker (`"integer"`, or its short form `"int"`), so a continuous lever is written with 2 entries and nothing else. And a string such as `"170-240"` is rejected outright; it doesn't get parsed.

The last error comes from the baseline. The fit needs every column in its formula, and the baseline has to supply all the ones you aren't searching:

```python
no_crack = {k: v for k, v in baseline.items() if k != "crack"}
try:
    optimize_inputs(margin_fit, no_crack, {"throughput": (170.0, 240.0)})
except ValueError as err:
    print(err)
    print(err.__cause__)
```

```text
predict() failed on the baseline row. baseline must include every column the fitted formula or recipe requires, other than decision_vars.
Required base columns missing from new_data: {'crack'}. Available columns: ['diff', 'heavy_share', 'light_share', 'throughput', 'cargoes', 'unit_mode']
```

The outer message says what to do. The chained `__cause__` says which column. Compare that with the max-jet case: a broken baseline stops the run, while a broken candidate row is logged and skipped.

> **py-tidymodels Extra:** `fixed` columns also count as known columns for linear constraints, so a constraint can name a column you've pinned with `fixed`. Chapter 112 builds those constraints.

## Summary

- Write a continuous lever as `(low, high)`, an integer lever as `(low, high, "integer")` or `{"low": ..., "high": ..., "type": "integer"}`, and a categorical lever as a list of levels or `{"type": "categorical", "levels": [...]}`.
- A list is always levels, even a list of numbers. A two-number tuple is always an interval.
- An integer marker matters as soon as the best point sits inside the range: the target run returned 3.27 cargoes without it and 3 with it.
- `method` reports what ran: `milp` when the exact solver can handle the integer levers, `enumeration` when integer and categorical levers with 32 or fewer combinations are scored one by one, or a combination with the evolutionary search.
- `fixed` overwrites baseline values for the baseline row and every candidate, so `improvement` is measured inside the scenario. A name that isn't in the training data is ignored, with a warning that names it.
- `improvement` is measured from the baseline after it's projected onto the levers. A baseline outside the bounds or levels can report 0.0 even when the move is worth something, and a warning names the lever that was moved.
- A level the fit never saw is logged as an infeasible `NaN` row, with a warning that carries the `predict()` error. Look at `history` too.

Chapter 112 adds constraints that tie levers together: a crude slate that has to sum to a budget, and a coker that can only take so much heavy crude.

## Exercises

1. Cargoes come in pairs. Search `{"cargoes": [2, 4, 6, 8]}` from a baseline with 6 cargoes and check that the improvement equals 4 times the fitted cargo slope. Then repeat from a baseline of 5 cargoes and explain the difference.
2. Run the target example with `target=20.0`. Which whole number of cargoes does the integer run choose, and how far is it from 20.0? Compare with the continuous run.
3. Use `fixed` to compare a month with `diff` at 4.0 and one at 8.0, searching the 3 levers in `levers` together. Does the recommendation change? Explain the answer from the formula.
4. Add `crack:throughput` to the formula and refit before you repeat the crack loop with `fixed={"crack": c}` for 14, 18 and 22. Does the recommended throughput move now? Look at the fitted interaction coefficient before you answer.
5. Write a small helper that takes a baseline dict and a `decision_vars` dict and prints any lever whose baseline value is outside its bounds or missing from its levels. Run it on the 260 kb/d and 5-cargo cases from this chapter and compare its output with the warnings `optimize_inputs` returns.
6. Pass `{"unit_mode": ["max_distillate", "max_jet", "max_gasoline"]}` and read `history`. Which rows are infeasible, and what does `best_inputs` return?
