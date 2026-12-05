# Chapter 116: Expected signs and sign checks

A refinery engineer can tell you, before any data arrive, which way margin should move when you run more heavy crude through a unit built for it. Heavy crude is cheaper per barrel, and the coker turns the bottom of the barrel into products worth selling. So more heavy crude should mean more margin, all else held equal.

A fitted model doesn't know that. It knows the rows it saw.

If heavy crude happened to be bought in months when cracks were weak, the fit can learn that heavy crude goes with poor margins and hand you a slope with the wrong sign. The optimiser will then follow that slope to its end of the range, and the recommendation will look exact and confident.

This chapter is about catching that before anyone acts on it. You write down the direction each lever should push the outcome, and the library compares every recommended move with those directions and flags the ones that disagree.

For the planner, a flag is a reason to stop and ask a question. For the modeller, it's a pointer to a missing column, a constraint doing more work than expected, or a slope worth a second look.

## Learning Objectives

- Write an `expected_signs` map and read the `sign_check` columns
- Show how an omitted context column flips a slope and how `sign_check` flags the resulting move
- Tell a flag caused by a bad slope from a flag caused by a constraint
- Explain the one-lever `monotone_bound` shortcut and what happens when the declared sign disagrees with the fit
- Declare signs on the workflow so `fit.expected_signs` supplies them

## What the physics says before the data does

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

The baseline month predicts 19.994 $/bbl. Now write down what the engineers would say about each lever, as a sign:

| Lever | Expected sign | Reason |
|---|---|---|
| `heavy_share` | +1 | cheaper crude, and the coker upgrades the residue |
| `light_share` | +1 | more gasoline and naphtha per barrel |
| `throughput` | +1 | fixed costs spread over more barrels, inside the tested range |
| `cargoes` | -1 | each spot cargo carries demurrage and a premium |

A sign of `+1` means the outcome rises when the column rises. `-1` means it falls. `0` means you have no view and don't want the column checked. In code that table is a plain dict, and you pass it to `optimize_inputs` as `expected_signs=`.

Those signs are claims about cause: what happens to margin when the refiner changes the lever. A regression slope is a claim about association in the training rows. Most of the time they agree.

The rest of this chapter is about the times they don't.

> **Note:** The throughput sign is the weakest of the 4. The generator behind this data has margin peaking near 225 kb/d, so "more is better" holds for most of the range and fails near the top. A sign is a statement about direction across the range you search. If you aren't sure it holds everywhere in that range, give `0` or narrow the bounds.

## The confounded fit

Here's a fit an analyst could build in good faith. It uses the levers the refiner controls and leaves out the 2 market columns, crack spread and the light-heavy differential, on the grounds that the refinery doesn't choose them.

```python
short_formula = "margin ~ heavy_share + light_share + throughput + cargoes + unit_mode"
short_fit = workflow().add_formula(short_formula).add_model(linear_reg()).fit(refinery_data)
short_coefs = short_fit.extract_outputs()[1].set_index("variable")
print(short_coefs[["coefficient", "std_error", "p_value"]].round(4))
print(round(refinery_data["crack"].corr(refinery_data["heavy_share"]), 3))
stats = short_fit.extract_outputs()[2]
print(round(stats.loc[stats["metric"] == "r_squared", "value"].iloc[0], 3))
```

```text
                           coefficient  std_error  p_value
variable                                                  
Intercept                      10.2934     0.8349   0.0000
heavy_share                    -4.4547     0.6936   0.0000
light_share                     2.8408     1.2116   0.0196
throughput                      0.0586     0.0035   0.0000
cargoes                        -0.1205     0.0359   0.0009
unit_mode[T.max_gasoline]      -0.9078     0.1408   0.0000
-0.874
0.519
```

The heavy share slope is -4.45 $/bbl per unit of share, with a p-value that rounds to 0. Every diagnostic that looks at one coefficient at a time says this is a strong, clean result. It's also backwards.

The second number explains why. Heavy share and the crack spread have a correlation of -0.874 in this sample: the refinery bought more heavy crude in weak-crack months.

Crack spread drives margin hard. With crack left out, heavy share soaks up crack's effect, and since the two move in opposite directions, the soaked-up part is negative.

Put the 2 fits side by side:

```python
coefs = margin_fit.extract_outputs()[1].set_index("variable")
compare = pd.DataFrame({"full": coefs["coefficient"],
                        "short": short_coefs["coefficient"]}).round(4)
print(compare)
```

```text
                              full    short
variable                                   
Intercept                  -6.6273  10.2934
cargoes                    -0.1193  -0.1205
crack                       0.5550      NaN
diff                        0.3391      NaN
heavy_share                10.2982  -4.4547
light_share                 3.4051   2.8408
throughput                  0.0599   0.0586
unit_mode[T.max_gasoline]  -0.9041  -0.9078
```

With crack and diff in the formula, heavy share's slope is +10.30. The other levers barely move. Only the confounded column flips.

The figure below shows the confounding and its effect on the slope.

![Left: scatter of heavy crude share against the crack spread for the 360 rows with a fitted line; the correlation is -0.874. Right: the heavy share slope with 95 percent intervals, +10.30 in the full formula and -4.45 in the short formula that leaves out crack and the differential.](../images/ch59_confounded_slope.png)

### Where the -4.45 comes from

For ordinary least squares the gap between the 2 slopes has an exact form. Regress each omitted column on the short fit's predictors and call the heavy share coefficient of that auxiliary regression \(\delta\). Then

\[
\hat\beta^{\text{short}}_{\text{heavy}} = \hat\beta^{\text{full}}_{\text{heavy}}
+ \hat\beta^{\text{full}}_{\text{crack}}\,\delta_{\text{crack}}
+ \hat\beta^{\text{full}}_{\text{diff}}\,\delta_{\text{diff}}
\]

That's the omitted-variable formula, and it holds to rounding on the fitted numbers:

```python
def heavy_coef(target):
    aux_formula = f"{target} ~ heavy_share + light_share + throughput + cargoes + unit_mode"
    aux_fit = workflow().add_formula(aux_formula).add_model(linear_reg()).fit(refinery_data)
    return aux_fit.extract_outputs()[1].set_index("variable")["coefficient"]["heavy_share"]

d_crack, d_diff = heavy_coef("crack"), heavy_coef("diff")
full = coefs["coefficient"]
print(round(d_crack, 4), round(d_diff, 4))
print(round(full["heavy_share"] + full["crack"] * d_crack + full["diff"] * d_diff, 4))
print(round(0.35 * 6.0 / 0.3 + np.mean([4.0, 6.0, 1.5]), 3))
```

```text
-27.0767 0.8135
-4.4547
10.833
```

The figure below adds the pieces up. The crack term outweighs the true slope, and the differential barely matters.

![Waterfall of the heavy share slope. The full fit's +10.30 loses 15.03 to the omitted crack spread and gains 0.28 from the omitted differential, which leaves the short fit's -4.45.](../images/ch59_omitted_variable_bridge.png)

Each extra unit of heavy share comes with 27 $/bbl less crack spread in this sample, and crack is worth 0.555 per dollar. That's -15.03 of bias, which more than cancels the +10.30 (the differential adds back 0.28).

The last line reads the true effect straight from the generator at the baseline differential: 0.35 x 6 / 0.3 = 7.0 from the differential term plus 3.83 on average from the refinery-specific gain. The full fit's 10.30 is close to 10.83. The short fit's -4.45 isn't close to anything real.

No test on the short fit alone catches this. The p-value is tiny, and r_squared of 0.519 on the training rows (printed with the coefficients above) looks like an ordinary working model. The only check that catches it is one that brings in outside knowledge, and that's what the expected sign is.

## Reading sign_check

Give both fits the same problem: 4 levers, the shared slate budget from Chapter 112 (heavy plus light at most 0.70), and the signs from the table above.

```python
signs = {"heavy_share": 1, "light_share": 1, "throughput": 1, "cargoes": -1}
levers = {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40),
          "throughput": (170.0, 240.0), "cargoes": (2, 8, "integer")}
slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}

short_res = optimize_inputs(short_fit, baseline, levers, constraints=slate,
                            expected_signs=signs)
print(short_res.method, round(short_res.predicted, 3), short_res.warnings)
print(short_res.sign_check)
```

```text
milp 24.119 []
      variable  baseline  recommended  expected_sign  direction  contradicts
0  heavy_share       0.3         0.05              1         -1         True
1  light_share       0.3         0.40              1          1        False
2   throughput     200.0       240.00              1          1        False
3      cargoes       5.0         2.00             -1         -1        False
```

The confounded fit spends the slate budget on light crude and cuts heavy crude to the floor of 0.05. The recommendation predicts 24.119 $/bbl. Without the sign check, that's a tidy answer with a good-sized gain.

The `sign_check` frame has one row per signed decision variable:

| Column | Meaning |
|---|---|
| `variable` | the lever |
| `baseline` | its value in the baseline row |
| `recommended` | its value in `best_inputs` |
| `expected_sign` | the sign you declared |
| `direction` | the sign of `recommended - baseline`: `1`, `-1`, or `0` for no move |
| `contradicts` | `True` when the lever moved and the move is opposite to a nonzero expected sign |

Heavy share was expected to raise margin and the recommendation lowers it, so `contradicts` is `True`. That's the flag the planner needs. It says: this plan cuts the crude your engineers say makes money, and the model is the only reason given.

Also notice the warnings list is empty. In Chapters 110 to 113, runs without signs carried the warning "No expected signs were provided". Once you pass signs, that reminder goes away.

> **Warning:** A flag never changes the answer. `best_inputs` is still the confounded recommendation, `converged` is still `True`, and nothing in `warnings` mentions the contradiction. You have to read `sign_check` yourself, or write a check into your pipeline that fails when `sign_check["contradicts"].any()` is true.

For a test like that, the code is short:

```python
def contradicted(result):
    return result.sign_check.loc[result.sign_check["contradicts"], "variable"].tolist()

print(contradicted(short_res))
```

```text
['heavy_share']
```

## When a constraint raises the flag

Now run the full fit, the one with the right heavy share slope, on the same problem:

```python
full_res = optimize_inputs(margin_fit, baseline, levers, constraints=slate,
                           expected_signs=signs)
print(full_res.method, round(full_res.predicted, 3), full_res.best_inputs)
print(full_res.sign_check)
```

```text
milp 24.467 {'heavy_share': 0.49999999999999994, 'light_share': 0.2, 'throughput': 240.0, 'cargoes': 2}
      variable  baseline  recommended  expected_sign  direction  contradicts
0  heavy_share       0.3          0.5              1          1        False
1  light_share       0.3          0.2              1         -1         True
2   throughput     200.0        240.0              1          1        False
3      cargoes       5.0          2.0             -1         -1        False
```

Heavy share goes up to 0.50. But light share is flagged now, and its fitted slope is +3.41, which agrees with the sign you declared.

The flag comes from the slate budget, which heavy and light share 0.70 between them.

Heavy earns 10.30 per unit of share and light earns 3.41, so the solver gives heavy everything it can (0.50, since light's floor is 0.20) and pushes light down to that floor. Light's slope is fine. The trade is what moves it.

Drop the slate constraint and the flag goes away:

```python
free_res = optimize_inputs(margin_fit, baseline, levers, expected_signs=signs)
print(free_res.method, free_res.best_inputs, round(free_res.predicted, 3))
print(free_res.sign_check[["variable", "direction", "contradicts"]])
```

```text
milp {'heavy_share': 0.55, 'light_share': 0.4, 'throughput': 240.0, 'cargoes': 2} 25.663
      variable  direction  contradicts
0  heavy_share          1        False
1  light_share          1        False
2   throughput          1        False
3      cargoes         -1        False
```

The figure below sets the 3 runs side by side. Each bar is the recommended move as a fraction of the lever's range, red where `contradicts` is `True`.

![Three panels of horizontal bars showing each lever's recommended move as a fraction of its range. The short fit under the slate cap cuts heavy_share and is red; the full fit under the cap cuts light_share and is red; the full fit with no cap has every bar green. Predicted margins are 24.119, 24.467 and 25.663 dollars per barrel.](../images/ch59_sign_check_moves.png)

So `contradicts` describes the move. It doesn't say which coefficient is wrong, or whether any is. When you see a flag, ask 2 questions in order:

1. Does the fitted slope for that lever have the expected sign? Check the coefficient table (or the `sign_consistent` column covered later in this chapter).
2. If the slope is fine, which constraint is binding? A shared budget, like the slate, will push the weaker lever against its expected direction every time.

For the short fit, question 1 answers it: the slope is -4.45. For the full fit, question 2 does, because light share loses the budget to heavy share.

The first flag means fix the model. The second means the plan is a trade-off you should be able to explain to the crude buyer.

> **Tip:** A sign of `0` keeps a lever in the table without ever flagging it. That's useful for a lever that you expect to trade off under a shared budget: you still see its baseline and recommended values side by side.

## One lever: the sign is checked first

Chapter 113 listed the rules `method="auto"` walks. Step 1 is the monotone bound, and it only runs when you give signs. Its conditions, from `monotone_assignment` in `py_optimize/signs.py`: exactly one free decision variable, it's continuous, there are no constraints, the objective is maximize or minimize, and the declared sign is nonzero.

When all of that holds, the library probes the fit at the lower bound, the midpoint and the upper bound. If the predictions move the way the sign says, maximize with `+1` takes the upper bound; maximize with `-1` takes the lower bound (and the reverse for minimize). Two predictions are made, one at the baseline and one at the chosen bound, so you get `predicted` and `improvement`. If any step of the probe runs against the sign, the shortcut steps aside and the search runs.

On the full fit the declared sign and the slope agree, so the shortcut gives the same answer the solver would:

```python
one = {"heavy_share": (0.05, 0.55)}
res = optimize_inputs(margin_fit, baseline, one, expected_signs={"heavy_share": 1})
print(res.method, res.best_inputs, round(res.improvement, 3))
```

```text
monotone_bound {'heavy_share': 0.55} 2.575
```

Now give the confounded fit the same one-lever problem 3 ways: no signs, sign `+1`, and sign `0`.

```python
for sign in (None, 1, 0):
    declared = None if sign is None else {"heavy_share": sign}
    r = optimize_inputs(short_fit, baseline, one, expected_signs=declared)
    print(sign, r.method, r.best_inputs, round(r.predicted, 3),
          round(r.improvement, 3), r.converged)
    if len(r.sign_check):
        print(r.sign_check[["expected_sign", "direction", "contradicts"]])
```

```text
None linprog {'heavy_share': 0.05} 21.13 1.114 True
1 linprog {'heavy_share': 0.05} 21.13 1.114 True
   expected_sign  direction  contradicts
0              1         -1         True
0 linprog {'heavy_share': 0.05} 21.13 1.114 True
   expected_sign  direction  contradicts
0              0         -1        False
```

Read the middle row carefully. The sign said heavy crude makes money, so the shortcut would have gone to 0.55.

The model it's scoring with says heavy crude loses money: the predicted margin at 0.55 is 1.114 $/bbl **worse** than the baseline. The probe sees that, so `method` is `linprog` and the answer is the lower bound of 0.05, the same as the run with no signs. The `sign_check` row then does its job: the move from 0.30 down to 0.05 runs against the declared `+1`, so `contradicts` is `True`.

The result also carries a warning that names the three predictions the probe saw and says the declared sign wasn't used. The stored-sign run later in this chapter prints it.

The fit gets the last word on the bound, and the sign stays as a flag on the answer. That's the right split: a sign is a claim you want checked, and the shortcut only saves a search when the claim holds.

The sign `0` row also shows something. A zero sign doesn't trigger the shortcut, so the exact solver runs and follows the fitted slope down to 0.05. The row is kept in `sign_check` with `contradicts` `False`, since zero never flags.

The figure below shows the two fits along the one lever.

![Predicted margin against heavy share for the full fit (rising, green), the short fit (falling, red) and the noise-free generator (dashed, rising). The full fit picks 0.55 by the monotone bound; the short fit picks 0.05 and its sign check flags the move. The legend names each pick.](../images/ch59_two_fits_opposite_moves.png)

### Check the slope before you declare the sign

The library probes the fit for you, and you can run the same check by hand before you write a sign down. Two predictions at the ends of the range give the average slope for any model, linear or not:

```python
def fitted_slope(fit, base, column, low, high):
    rows = pd.DataFrame([{**base, column: low}, {**base, column: high}])
    pred = fit.predict(rows)[".pred"].to_numpy()
    return (pred[1] - pred[0]) / (high - low)

for name, fit in [("full", margin_fit), ("short", short_fit)]:
    print(name, round(fitted_slope(fit, baseline, "heavy_share", 0.05, 0.55), 4))
```

```text
full 10.2982
short -4.4547
```

For a linear fit this is the coefficient again, which makes it a fair check: if the sign of this number and the declared sign differ, the library declines the shortcut for you, so the same check is worth running before you write the sign down. An average slope across the bounds can hide a turn in the middle of the range; Chapter 134 sweeps one input across its range with partial dependence and ICE curves, which shows whether the response keeps one direction all the way.

> **py-tidymodels Extra:** The shortcut exists for models where the direction is known and the fit is noisy or flat, such as a tree that hasn't split on the lever. There it saves a search. On a well-specified linear fit it gives the same answer the exact solver would. The probe covers the danger case in this section, a confident fit whose slope is wrong, by falling back to the search.

## Signs stored on the workflow

Passing `expected_signs=` on every call works, but the signs describe the problem, so they belong next to the model. A workflow can carry them. `add_expected_signs` is a method of the workflow in `py_workflows`, outside `py_optimize`; the optimiser reads the result through the fitted workflow's `expected_signs` attribute.

```python
signed_fit = (workflow().add_formula(short_formula).add_model(linear_reg())
              .add_expected_signs({"heavy_share": 1, "throughput": 1, "cargoes": -1})
              .fit(refinery_data))
print(signed_fit.expected_signs)
print(signed_fit.extract_outputs()[1][["variable", "coefficient",
                                       "expected_sign", "sign_consistent"]])
```

```text
{'heavy_share': 1, 'throughput': 1, 'cargoes': -1}
                    variable  coefficient expected_sign sign_consistent
0                  Intercept    10.293440          <NA>            <NA>
1                heavy_share    -4.454701             1           False
2                light_share     2.840755          <NA>            <NA>
3                 throughput     0.058587             1            True
4                    cargoes    -0.120524            -1            True
5  unit_mode[T.max_gasoline]    -0.907759          <NA>            <NA>
```

The workflow adds 2 columns to the coefficient table. `expected_sign` repeats your declaration, and `sign_consistent` compares it with the fitted coefficient.

That's a check on the slope, made once at fit time, before any optimisation. Here it catches the heavy share problem straight away. Columns without a declared sign show `<NA>`.

Now call `optimize_inputs` with no `expected_signs=` at all:

```python
two = {"heavy_share": (0.05, 0.55), "throughput": (170.0, 240.0)}
r = optimize_inputs(signed_fit, baseline, two)
print(r.method, r.best_inputs, r.warnings)
print(r.sign_check)
```

```text
linprog {'heavy_share': 0.05, 'throughput': 240.0} []
      variable  baseline  recommended  expected_sign  direction  contradicts
0  heavy_share       0.3         0.05              1         -1         True
1   throughput     200.0       240.00              1          1        False
```

The stored signs were picked up, the no-signs warning is gone, and heavy share is flagged. `cargoes` has a stored sign but isn't a decision variable in this run, so it has no row. `sign_check` only covers levers you search.

An explicit argument replaces the stored map. It doesn't merge with it:

```python
r2 = optimize_inputs(signed_fit, baseline, two, expected_signs={"throughput": 1})
print(r2.sign_check[["variable", "contradicts"]])
r0 = optimize_inputs(signed_fit, baseline, two, expected_signs={})
print(r0.warnings)
```

```text
     variable  contradicts
0  throughput        False
['No expected signs were provided; optimisation used bounds and constraints only.']
```

Passing `{"throughput": 1}` drops the heavy share row, and with it the one flag that mattered. An empty dict switches signs off for that call. If you store signs on the workflow, let the optimiser read them and leave `expected_signs=` out.

One more thing about stored signs. They also feed the monotone bound:

```python
r3 = optimize_inputs(signed_fit, baseline, one)
print(r3.method, r3.best_inputs, round(r3.improvement, 3))
print(r3.warnings)
```

```text
linprog {'heavy_share': 0.05} 1.114
["The expected sign for 'heavy_share' (+1) disagrees with the fitted model, which predicts 21.13 at 0.05, 20.02 at 0.3 and 18.9 at 0.55. The declared sign was not used as a shortcut, so the search ran instead."]
```

The workflow's own `sign_consistent` column said `False` for heavy share, but the optimiser doesn't read that column.

It sees one lever and a `+1` sign, probes the fit, finds the prediction falling as heavy share rises, and declines the shortcut. The plan is the lower bound, 1.114 $/bbl better than the baseline.

The warning is the record of that disagreement. It's still worth checking `sign_consistent` before you hand the fit to `optimize_inputs`, because a `False` flag means the sign you stored and the fit you're searching don't describe the same market.

> **Coming from R?** There's no direct tidymodels equivalent of a sign check on a recommendation. The nearest habits are reading `tidy()` output against a list of expected signs by hand, and, for boosted trees, `monotone_constraints` in xgboost. The workflow's stored signs are passed to boosting engines as monotone constraints; for `linear_reg` they are checked, which is the behaviour shown here.

Signs stored on the workflow are read-only once fitted:

```python
try:
    signed_fit.expected_signs = {"heavy_share": -1}
except AttributeError as exc:
    print(exc)
```

```text
property 'expected_signs' of 'WorkflowFit' object has no setter
```

To change them, add new signs to the workflow and fit again.

## Mistakes the checker refuses

A sign must be `1`, `-1` or `0`, and the map must be a dict. Anything else fails before any prediction runs:

```python
for bad in ({"heavy_share": 2}, [("heavy_share", 1)], {"heavy_share": "up"}):
    try:
        optimize_inputs(margin_fit, baseline, one, expected_signs=bad)
    except (ValueError, TypeError) as exc:
        print(type(exc).__name__, exc)
```

```text
ValueError expected sign for 'heavy_share' must be +1, -1, or 0, got 2
ValueError expected_signs must be a dict of column name to +1, -1, or 0, got list
ValueError expected sign for 'heavy_share' must be +1, -1, or 0, got 'up'
```

A sign for a column that isn't a decision variable doesn't raise. It's skipped when the table is built, which is why `cargoes` had no row in the stored-sign run above. A misspelt lever name is skipped the same way, but it gets a warning:

```python
r = optimize_inputs(margin_fit, baseline, one,
                    expected_signs={"heavy_shrae": 1, "crack": 1})
print(r.method, len(r.sign_check), r.warnings)
```

```text
linprog 0 ["expected_signs names column(s) ['heavy_shrae'] that are neither decision variables nor baseline or fixed columns; those signs were ignored.", 'expected_signs covers none of the decision variables, so sign_check is empty and no sign was checked.']
```

Both names were skipped and the table is empty. The shortcut didn't fire (no sign for the one lever), and the no-signs warning is gone, because a non-empty map was passed. In its place, the first warning names `heavy_shrae` as a column the run doesn't know, and the second says the map covers no decision variable. `crack` is a baseline column, so it isn't named: a sign for a context column is a fair declaration.

## Summary

- `expected_signs` maps each lever to `+1`, `-1` or `0`: the direction the outcome should move when the lever rises. Write it from engineering or economics before you look at coefficients.
- `sign_check` has one row per signed decision variable, with `direction` from baseline to recommendation and `contradicts` when a nonzero sign and a nonzero move disagree. Flags never change `best_inputs`, `converged` or `warnings`.
- An omitted context column can flip a slope with a tiny p-value. Leaving out crack spread turned heavy share's +10.30 into -4.45, and the omitted-variable formula reproduces that number exactly.
- A flag can come from a binding constraint instead of a bad slope. Under the slate budget, light share is pushed down because heavy share earns more per unit of share.
- With one continuous lever, no constraints and a nonzero sign, `method="auto"` probes the fit at the lower bound, the midpoint and the upper bound, and takes the monotone bound only if all three agree with the sign. On a fit whose slope disagrees it runs the search instead, keeps a warning that names the three predictions, and `sign_check` flags the move.
- `add_expected_signs` stores signs on the workflow; the fitted coefficient table gains `expected_sign` and `sign_consistent`, and `optimize_inputs` reads `fit.expected_signs` when no explicit map is passed. An explicit map replaces the stored one.
- Signs for columns that aren't decision variables are skipped. A name that isn't a lever, baseline or fixed column gets a warning, and so does a sign map that covers no lever.

Chapter 117 runs the same problems on a nested fit, one model per refinery, and shows what `group=` does to `best_inputs`, `sign_check` and the rest of the result.

## Exercises

1. Add `crack` back to `short_formula` but leave `diff` out. Is heavy share's slope positive again? Use the omitted-variable formula with only the `diff` term to predict the new slope before you fit it.
2. Run the 4-lever slate problem on `margin_fit` with `light_share` declared `0`. Confirm the flag disappears and the recommendation is unchanged. When would you prefer this to keeping the `+1`?
3. Fit `margin ~ ... + I(throughput**2)` (the `quad_fit` of Chapter 113) and search `throughput` alone with `expected_signs={"throughput": 1}`. Which method runs, and how does its answer compare with the search answer from Chapter 113? What does that say about a `+1` sign on a lever with an interior peak?
4. Write a guard function that takes a fit, a baseline and a one-lever `decision_vars` dict, computes `fitted_slope` across the bounds, and raises if its sign differs from the fit's stored expected sign. Test it on `signed_fit` and on a copy of the workflow fitted with the full formula.
5. Raise the slate budget `ub` in steps from 0.60 to 0.95 on `margin_fit`. At which budget does the light share flag go away? Explain the threshold from the bounds of the 2 shares.
6. Build a check that compares the set of decision variables with the keys of `expected_signs` and lists any declared lever that has no row in `sign_check`. Run it on the misspelt example above.
