# Chapter 119: Refusals, extrapolation and what an optimum means

The last 7 chapters showed what `optimize_inputs` can do. This one is about what it won't do, what it does without complaint when it shouldn't, and what its answer means once you have it.

If you make the decision, here's the short version. The search refuses 3 kinds of request outright, and each refusal protects you from a recommendation that would make no sense.

It doesn't refuse a lever pushed past anything the plant has run, and it doesn't refuse a model that has learned a coincidence. Those 2 checks are yours.

If you build the model, the rest of the chapter shows each refusal with the real exception, the gaps the guards leave open, a range check you can bolt on, and the arithmetic of a slope that recommends the wrong move.

## Learning Objectives

- Trigger and read each refusal: the outcome as a lever, a lag of the outcome, and a raw-path time-series fit
- Explain why a forecast fit can't score an isolated row, and what to use instead
- Show that a lag of a predictor is accepted and that the outcome-lag guard works by name
- Detect extrapolation by comparing bounds with the training range, and by comparing a linear and a curved fit at the edge
- State why an optimum over a fitted prediction is a claim about the model and needs a causal argument before anyone acts on it

## Three things the search refuses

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

The 3 refusals all come from one idea. A decision variable has to be something the refiner sets this month, with everything else in the row held where the baseline puts it.

The outcome fails that test because it's the thing being predicted. A lag of the outcome fails it because last month's margin already happened. And a forecast model fails it because its prediction depends on a whole history, so there's no single row to vary.

## The outcome is not a lever

The first refusal is the plainest. Ask for margin as a decision variable on a fit that predicts margin:

```python
try:
    optimize_inputs(margin_fit, baseline, {"margin": (15.0, 25.0)})
except ValueError as exc:
    print(exc)
```

```text
'margin' is the outcome and cannot be a decision variable
```

The check runs before any prediction. `optimize_inputs` reads the left-hand side of the formula stored on the fit and compares it with each decision variable name.

It sounds too obvious to need a guard. But a lever list built in code from `refinery_data.columns` will pick margin up unless you drop it.

Margin isn't on the right-hand side of the formula, so without the guard the search would vary a column the prediction never reads and report the result as if it meant something. The section on what the guards miss shows what that looks like.

## Lags of the outcome

Time-series features make the same mistake harder to see. Give the north refinery a monthly date and fit margin on throughput, crack spread and last month's margin through a recipe:

```python
from py_recipes import recipe

north = refinery_data[refinery_data["refinery"] == "north"].reset_index(drop=True).copy()
north["date"] = pd.date_range("2016-01-01", periods=len(north), freq="MS")
cols = ["date", "margin", "throughput", "crack"]
lag_rec = (recipe(north[cols], "margin ~ throughput + crack")
           .step_lag(["margin"], lags=[1]).step_naomit())
lag_fit = workflow().add_recipe(lag_rec).add_model(linear_reg()).fit(north[cols])
print(lag_fit.extract_outputs()[1][["variable", "coefficient"]].round(3))
```

```text
       variable  coefficient
0     Intercept        2.932
1    throughput        0.068
2         crack        0.249
3  margin_lag_1       -0.028
```

The model has a `margin_lag_1` column with a small negative slope. In a regression row it looks like any other input. Try to search it:

```python
lag_base = {"date": pd.Timestamp("2026-01-01"), "margin": 20.0,
            "throughput": 200.0, "crack": 18.0}
try:
    optimize_inputs(lag_fit, lag_base, {"margin_lag_1": (15.0, 25.0)})
except ValueError as exc:
    print(exc)
```

```text
'margin_lag_1' is derived from the outcome and cannot be a decision variable
```

Refused. The guard looks for 2 things together: a name that matches the pattern `<outcome>_lag_<n>` (the underscore before the number is optional), and a lag step in the fit's recipe whose columns include the outcome.

The same fit is fine with a real lever:

```python
r = optimize_inputs(lag_fit, lag_base, {"throughput": (170.0, 240.0)})
print(r.method, r.best_inputs, round(r.predicted, 3), round(r.baseline_predicted, 3))
```

```text
linprog {'throughput': 240.0} 23.182 20.447
```

The baseline needs `date` and `margin` because the recipe was prepped on those columns. So what does the `margin` value in the baseline do? Change it and look:

```python
for m in (10.0, 20.0, 30.0):
    row = pd.DataFrame([{**lag_base, "margin": m}])
    print(m, round(lag_fit.predict(row)[".pred"].iloc[0], 3))
print(round(north["margin"].iloc[-1], 3))
coef = lag_fit.extract_outputs()[1].set_index("variable")["coefficient"]
print(round(coef["Intercept"] + coef["throughput"] * 200.0 + coef["crack"] * 18.0
            + coef["margin_lag_1"] * north["margin"].iloc[-1], 3))
```

```text
10.0 20.447
20.0 20.447
30.0 20.447
22.626
20.447
```

Nothing. On a one-row frame the lag step reads the last training month (22.626 $/bbl), and the hand calculation with that value matches the prediction to 3 decimals.

That's the right behaviour for a forecast one step ahead, and it shows why the lag can't be a lever: its value is set by history. It's also why `lag_fit` is a model of the month after the training data. The north series ends in December 2025, so January 2026 in `lag_base` is that month.

Put a later date in the baseline and the search still uses the December margin, so the answer describes January whatever date you write.

A lag of a predictor is a different matter:

```python
plag_rec = (recipe(north[cols], "margin ~ throughput + crack")
            .step_lag(["crack"], lags=[1]).step_naomit())
plag_fit = workflow().add_recipe(plag_rec).add_model(linear_reg()).fit(north[cols])
print(plag_fit.extract_outputs()[1]["variable"].tolist())
r = optimize_inputs(plag_fit, lag_base, {"throughput": (170.0, 240.0)})
print(r.method, r.best_inputs, round(r.predicted, 3))
```

```text
['Intercept', 'throughput', 'crack', 'crack_lag_1']
linprog {'throughput': 240.0} 23.244
```

Last month's crack spread is context, the same as this month's. It goes into the row; the search moves throughput and the exact solver handles it.

## Forecast models

The third refusal covers the forecasting engines when you ask `optimize_inputs` to score one row. An `arima_reg` fit on the north series:

```python
import warnings
from py_parsnip import arima_reg

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ts_fit = (workflow().add_formula("margin ~ date")
              .add_model(arima_reg(non_seasonal_ar=1)).fit(north[["date", "margin"]]))
    ts_x = (workflow().add_formula("margin ~ throughput + date")
            .add_model(arima_reg(non_seasonal_ar=1))
            .fit(north[["date", "margin", "throughput"]]))
for fit, base in ((ts_fit, {"date": pd.Timestamp("2026-01-01")}),
                  (ts_x, {"date": pd.Timestamp("2026-01-01"), "throughput": 200.0})):
    try:
        optimize_inputs(fit, base, {"throughput": (170.0, 240.0)})
    except ValueError as exc:
        print(exc)
```

```text
optimize_inputs does not support raw-path time-series model 'arima_reg'. Those fits forecast a horizon from history; they do not score an isolated feature row. Use a regression workflow, or forecast() for the horizon.
optimize_inputs does not support raw-path time-series model 'arima_reg'. Those fits forecast a horizon from history; they do not score an isolated feature row. Use a regression workflow, or forecast() for the horizon.
```

Both are refused with the same message, and the second one is worth a moment. Throughput is an exogenous regressor in `ts_x`, so it seems like a lever.

But an ARIMA prediction is the regression part plus an error process that runs through the whole series. The value for one month depends on every month before it.

There's no "row" to hand the search. The check reads the model type, so the formula makes no difference, and any engine on the raw path (one with a `fit_raw` method) is refused too.

The message names the way out, and it's a narrow refusal: `optimize_inputs` scores one isolated row. `optimize_path` scores a whole horizon instead, and with `scorer="forecast"` each candidate goes through one `forecast()` call on a future frame, so the forecast engine is allowed. Give it 3 future months with throughput as the lever and ask for the best mean margin:

```python
from py_optimize import optimize_path

future = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=3, freq="MS"),
                       "throughput": 200.0})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    plan = optimize_path(ts_x, future, {"throughput": (170.0, 240.0)},
                         scorer="forecast", reduce="mean", seed=1)
print(plan.method, round(plan.predicted, 3), plan.converged)
print(plan.best_path[["date", "throughput"]])
```

```text
differential_evolution+polish 23.281 False
        date  throughput
0 2026-01-01       240.0
1 2026-02-01       240.0
2 2026-03-01       240.0
```

The search picks the top of the range in every month. `converged` is `False` here because the search path ran out of budget, as Chapter 113 describes. This is a search over a forecast, so compare the plan with your baseline path before you act on it. For a one-row what-if on a forecast, set the lever the way you plan to run it and call `forecast()` or `predict()` on that horizon. For a row-level lever search, fit a regression workflow on the same columns, as the rest of this Part does.

> **Note:** The refusal list in the source covers `prophet_reg`, `exp_smoothing`, the hybrid boosts, `recursive_reg`, `window_reg`, `dynamic_reg` and the other forecasting specs, 31 model types in all. A `linear_reg` with a lag recipe is not on it, which is why `lag_fit` above was accepted for throughput.

## What the guards do not catch

The outcome-lag guard needs both the name and the lag step. So a column called `margin_lag_1` on a fit that has no lag step isn't refused, and neither is a column the fit never uses:

```python
for lever in ({"margin_lag_1": (15.0, 25.0)}, {"blend_temp": (10.0, 30.0)}):
    r = optimize_inputs(margin_fit, baseline, lever)
    print(r.method, r.best_inputs, r.improvement, r.n_evals, len(r.warnings))
    print(" ", r.warnings[0])
```

```text
linprog {'margin_lag_1': 20.0} 0.0 2 2
  decision_vars names column(s) ['margin_lag_1'] that are not in the fit's training data, so predict() does not read them and they cannot move the prediction. Check the spelling.
linprog {'blend_temp': 20.0} 0.0 2 2
  decision_vars names column(s) ['blend_temp'] that are not in the fit's training data, so predict() does not read them and they cannot move the prediction. Check the spelling.
```

Neither column is in `margin_fit`'s training data. The prediction ignores them, so both searches return the midpoint (each lever was missing from the baseline, and a missing lever starts at the midpoint) and an improvement of exactly 0.0.

The run isn't refused, but the first warning names the column and says the fit doesn't read it. The second is the usual no-signs warning.

A misspelt lever gets the same warning. The check compares names with the training data, not with the formula, so a real column that the formula leaves out, such as `sulphur` on `margin_fit`, passes without it. If a search returns 0.0 improvement on a lever you expected to matter, check the name against the fit's coefficient table before you trust the zero.

> **Warning:** A lever the fit doesn't use is accepted. The warning covers names outside the training data only, so it can't tell you that a training column is missing from the formula.

## Leaving the training range

The next limit is the one that costs money. The search trusts the bounds you give it.

Throughput in the training data runs from 170.2 to 240.0 kb/d. Widen the bound to 320 kb/d, as if a debottleneck were planned:

```python
quad_fit = (workflow().add_formula(formula + " + I(throughput**2)")
            .add_model(linear_reg()).fit(refinery_data))
wide = {"throughput": (170.0, 320.0)}
r = optimize_inputs(margin_fit, baseline, wide)
print(r.method, r.best_inputs, round(r.predicted, 3), round(r.improvement, 3))
print(r.warnings)
rq = optimize_inputs(quad_fit, baseline, wide, seed=1)
print(rq.method, {k: round(v, 3) for k, v in rq.best_inputs.items()}, round(rq.predicted, 3))
```

```text
linprog {'throughput': 320.0} 27.185 7.191
["The decision bounds for 'throughput' (170 to 320) reach outside the training range (170.222 to 239.957), so predictions there extrapolate beyond the data the model saw.", 'No expected signs were provided; optimisation used bounds and constraints only.']
differential_evolution+polish {'throughput': 225.719} 21.521
```

The linear fit goes to the new corner and promises 7.191 $/bbl over baseline. The only hint in the result is the second line printed above: a warning that the bounds reach past the training range of 170.222 to 239.957. It's easy to miss in a batch, so the rest of this section shows how to check the range yourself.

The quadratic fit from Chapter 113 stays at 225.7, because its curve already turns down inside the training range. Here's what the 2 fits say along the way:

```python
grid = pd.DataFrame([{**baseline, "throughput": t} for t in (200.0, 240.0, 280.0, 320.0)])
grid["linear"] = margin_fit.predict(grid)[".pred"].round(3).to_numpy()
grid["quadratic"] = quad_fit.predict(grid)[".pred"].round(3).to_numpy()
print(grid[["throughput", "linear", "quadratic"]])
for name, fit in (("linear", margin_fit), ("quadratic", quad_fit)):
    s = fit.extract_outputs()[2]
    print(name, round(s.loc[s["metric"] == "r_squared", "value"].iloc[0], 3))
```

```text
   throughput  linear  quadratic
0       200.0  19.994     20.561
1       240.0  22.391     21.225
2       280.0  24.788     17.244
3       320.0  27.185      8.619
linear 0.783
quadratic 0.858
```

Inside the range they're within 1.2 $/bbl of each other. At 320 they're 18.6 $/bbl apart, and they disagree on the sign of the change.

The quadratic fit is the better fit inside the range (`r_squared` 0.858 against 0.783), and here it happens to match the generator's curve.

But no training row says what happens past 240 kb/d. Out there, the shape you assumed when you wrote the formula decides the answer, and a better score inside the range doesn't make that shape right outside it. That's what extrapolation means here.

The figure below draws both fits across the widened range.

![Predicted margin against throughput from 170 to 320 kb/d. The shaded band is the training range, 170 to 240. The linear fit keeps rising to 27.18 at 320; the quadratic fit and the noise-free generator peak near 225 kb/d and fall to about 8.6 at 320. Stars mark each fit's search answer.](../images/ch62_extrapolation.png)

The library warns when a bound passes the training range by more than 5% of the observed span, which is the warning above. It stays silent for a round-number bound just past the sample edge, such as 170 against a smallest row of 170.2. To see the exact overshoot at any size, a small helper compares each continuous lever's bounds with the training range and reports how far outside they go, as a share of the training span:

```python
def range_report(data, decision_vars, tol=0.02):
    rows = []
    for col, spec in decision_vars.items():
        low, high = spec[0], spec[1]
        lo_obs, hi_obs = data[col].min(), data[col].max()
        span = hi_obs - lo_obs
        beyond = max(lo_obs - low, high - hi_obs, 0.0) / span
        rows.append({"variable": col, "low": low, "high": high,
                     "train_min": round(lo_obs, 3), "train_max": round(hi_obs, 3),
                     "beyond": round(beyond, 3), "outside": beyond > tol})
    return pd.DataFrame(rows)

print(range_report(refinery_data, {"throughput": (170.0, 320.0),
                                   "heavy_share": (0.05, 0.55),
                                   "light_share": (0.10, 0.40)}))
```

```text
      variable     low    high  train_min  train_max  beyond  outside
0   throughput  170.00  320.00    170.222    239.957   1.148     True
1  heavy_share    0.05    0.55      0.050      0.550   0.000    False
2  light_share    0.10    0.40      0.203      0.399   0.522     True
```

The tolerance is there because round bounds like (170, 240) sit a fraction of a kb/d outside the observed extremes, and that isn't worth a flag. A throughput bound 115% of the training span past the top is.

Light share is flagged too: the data never went below 0.203, and a bound of 0.10 invites the search to go there.

Each lever can sit inside its own range while the combination is rare.

Chapter 112's slate recommendation ran heavy share near 0.50 with throughput at 240. Count the training rows anywhere near that corner:

```python
d = refinery_data
corner = (d["heavy_share"] >= 0.45) & (d["throughput"] >= 225.0)
print(int((d["heavy_share"] >= 0.45).sum()), int((d["throughput"] >= 225.0).sum()),
      int(corner.sum()))
print(d.loc[corner, ["refinery", "heavy_share", "throughput", "crack"]].round(3))
print(int((corner & (d["crack"] >= 17.0)).sum()))
```

```text
22 75 5
    refinery  heavy_share  throughput   crack
26     north        0.460     227.841  15.860
34     north        0.455     235.608  15.343
70     north        0.485     234.935  12.778
141    coast        0.488     233.456  13.749
266   inland        0.468     226.508  11.738
0
```

22 rows had heavy share of 0.45 or more and 75 had throughput of 225 or more, but only 5 had both. All 5 had cracks under 16 $/bbl, and none came near the baseline crack of 18.

So a recommendation of heavy 0.50, throughput 240 and crack 18 asks the model about a month it has never seen. A linear fit answers by adding up slopes estimated elsewhere.

That might be fine. The data in this chapter can't confirm it.

The figure below shows both checks. The left panel places each search bound on the scale of the training range, and the right panel marks the 5 rows near the slate corner.

![Left: horizontal bars for throughput, heavy_share and light_share showing the search bounds against the training range; throughput reaches 1.148 of the span beyond the data, light_share 0.522 and heavy_share 0.000. Right: scatter of heavy crude share against throughput with the 5 corner rows in red and the Chapter 112 answer at 240 kb/d and 0.50 marked by a star.](../images/ch62_range_and_corner.png)

> **Tip:** Put `range_report` in front of every search and print the corner count for the recommended row. Both checks take milliseconds; a plant trial at a combination the model never saw does not.

## Prediction is not intervention

The last limit applies even inside the range. `optimize_inputs` finds the row with the best **predicted** outcome. The plan assumes that if you set the lever to that value, margin moves the way the fit says. That's a causal claim, and a fit built to predict doesn't make it.

Chapter 116 built `short_fit`, which leaves out the crack spread. Search heavy share alone on it and on the full fit:

```python
short_fit = (workflow()
             .add_formula("margin ~ heavy_share + light_share + throughput + cargoes + unit_mode")
             .add_model(linear_reg()).fit(refinery_data))
lever = {"heavy_share": (0.05, 0.55)}
for name, fit in (("short", short_fit), ("full", margin_fit)):
    r = optimize_inputs(fit, baseline, lever)
    print(name, r.method, r.best_inputs, round(r.predicted, 3), round(r.improvement, 3))
```

```text
short linprog {'heavy_share': 0.05} 21.13 1.114
full linprog {'heavy_share': 0.55} 22.568 2.575
```

The 2 fits recommend opposite ends of the range. The short fit says cut heavy crude to 0.05 and gain 1.114 $/bbl. The full fit says raise it to 0.55 and gain 2.575.

Which one is right? With real data you can't read that off either fit. With synthetic data you can, because the generator is in the first code block.

Hold the market where the baseline puts it and compute the margin the generator would produce, without noise, averaged over the 3 refineries' heavy-crude gains:

```python
def true_margin(row):
    gain = np.mean([4.0, 6.0, 1.5])
    return (2.0 + 0.55 * row["crack"] + 0.35 * row["diff"] * row["heavy_share"] / 0.3
            + gain * row["heavy_share"] + 1.5 * row["light_share"]
            + 0.03 * row["throughput"] - 0.0015 * (row["throughput"] - 215.0) ** 2
            - 0.12 * row["cargoes"] + 0.8 * (row["unit_mode"] == "max_distillate"))

for h in (0.30, 0.05, 0.55):
    print(h, round(true_margin({**baseline, "heavy_share": h}), 3))
```

```text
0.3 20.662
0.05 17.954
0.55 23.371
```

The short fit's plan loses 2.708 $/bbl against the baseline (20.662 down to 17.954). It promised a gain of 1.114. The full fit's direction is right, and its gain of 2.575 is close to the true 2.709 (23.371 minus 20.662).

The figure below lines up what each fit promised against what the generator gives.

![Grouped bars of margin change against the baseline in dollars per barrel. The short fit promises +1.11 by setting heavy share to 0.05 while the generator gives -2.71. The full fit promises +2.57 by setting it to 0.55 and the generator gives +2.71.](../images/ch62_promised_vs_true_gain.png)

The short fit's slope is a fair summary of the training rows, where heavy crude and weak cracks arrived together:

```python
bands = d.assign(heavy_band=pd.cut(d["heavy_share"], [0.0, 0.2, 0.4, 0.6]))
print(bands.groupby("heavy_band", observed=True)[["crack", "margin"]].mean().round(3))
s = short_fit.extract_outputs()[2]
print(round(s.loc[s["metric"] == "r_squared", "value"].iloc[0], 3))
```

```text
             crack  margin
heavy_band                
(0.0, 0.2]  22.193  21.537
(0.2, 0.4]  17.971  20.541
(0.4, 0.6]  14.015  20.484
0.519
```

The figure below plots the two columns by band. Crack falls as heavy share rises, and margin stays flat.

![Left: mean crack spread by heavy share band, 22.2, 18.0 and 14.0 dollars per barrel. Right: mean margin in the same bands, 21.5, 20.5 and 20.5 dollars per barrel.](../images/ch62_heavy_bands_confounding.png)

Rows with more heavy crude had lower margins, and they also had cracks about 8 $/bbl weaker. Ask "what margin goes with a heavy slate?" and the short fit answers well. Ask "what margin follows if I choose a heavy slate?" and it answers a different question with the same number.

So the full fit got the direction right because the one confounder in the generator, crack, is in its formula. That's the whole argument for trusting it, and with real data you'd have to make that argument from engineering and market knowledge.

`r_squared` can't make it for you. The full fit does score higher here (0.783 against 0.519 for `short_fit`), but adding a column that the lever itself moves would also raise `r_squared` while bending the lever's slope.

> **Coming from R?** The same distinction runs through the causal inference literature as prediction versus intervention, or "seeing" versus "doing". tidymodels doesn't claim causal meaning for `predict()` either. In this library, `py_causal` holds the estimators built for effects; `optimize_inputs` searches whatever `predict()` returns.

Here's what a responsible optimiser run needs before anyone acts on it:

| Check | Tool in this Part | What it catches |
|---|---|---|
| Lever is something the refiner sets | the 3 refusals above | outcome, outcome lags, forecast fits |
| Lever has an effect in the fit | coefficient table, `improvement` of 0.0 | unused or misspelt levers |
| Bounds inside the data | `range_report`, corner counts | extrapolation, rare combinations |
| Direction matches the physics | `expected_signs`, `sign_check` (Chapter 116) | confounded slopes |
| Context columns are in the model | your own causal argument | slopes that proxy for the market |

The last row has no function. It's a conversation between the modeller and whoever knows the plant.

## Where to go next

That closes Part XI. Chapter 110 set up the decision problem on one lever, Chapters 111 and 112 added integer and categorical inputs and plant limits, Chapter 113 compared the exact solvers with search, Chapter 116 checked directions with expected signs, Chapter 117 ran the search per refinery, and Chapter 118 traded margin against sulphur. This chapter marked the edges.

Every answer in the Part is a point: one row, one predicted margin. Chapter 134, Sensitivity Analysis, asks how the prediction responds across each input's range, with partial dependence, ICE curves and tornado charts.

Run it on the fit before you search it. Chapter 130 does that on the bundled `refinery_margins` file (correlation, support and `fit.sensitivity`), and Chapter 131 turns this chapter's checks into an audit you run on every answer. A curve that bends inside the range tells you the linear corner is suspect, and one that's flat tells you the lever won't pay.

And once a plan is running, Chapter 34, Evaluating a Forecast by the Decision It Drives, shows how to score a model by what its decisions cost. That's the check on whether the optimum held up.

## Summary

- `optimize_inputs` refuses the outcome as a decision variable, refuses `<outcome>_lag_<n>` when the fit's recipe lags the outcome, and refuses any raw-path time-series fit (31 model types, plus anything with `fit_raw`), including ARIMA with an exogenous lever. `optimize_path(..., scorer="forecast")` is the route to a lever search on such a fit.
- A lag of a predictor is ordinary context. On a one-row frame, an outcome lag reads the last training month, whatever margin you put in the baseline.
- The outcome-lag guard needs both the name and the lag step. A lever the fit never reads is accepted and returns an improvement of 0.0, with a warning when the name isn't in the training data.
- The search trusts your bounds. On `margin_fit`, throughput bounds of (170, 320) give 320 kb/d and a promised 7.191 $/bbl, while the quadratic fit predicts 8.619 $/bbl at 320. The library warns when a bound passes the training range by more than 5% of its span. Compare bounds with the training range yourself for smaller overshoots, and count training rows near the recommended combination.
- An optimum over a fitted prediction answers "which row scores best". Leaving crack out of the formula turned a true gain of 2.709 $/bbl from more heavy crude into a recommendation to cut it.

## Exercises

1. Build the lever dict from `refinery_data.columns`, dropping only `refinery`. Which error do you get first, and in what order does `optimize_inputs` run its checks? Use the source in `py_optimize/optimize.py` to confirm.
2. Fit `lag_rec` with `step_lag(["margin"], lags=[1, 2])` and check whether `margin_lag_2` is refused. Then build last month's margin yourself in pandas as a column called `last_margin`, fit `margin ~ throughput + crack + last_margin` and search `last_margin`. Does the guard catch it now, and what does that tell you about guards that work by name?
3. Fit `exp_smoothing()` on the north series and call `optimize_inputs` on it. Then run a what-if the supported way: build 2 future frames with throughput at 200 and 240 and compare forecasts from a regression workflow on `throughput + crack`.
4. Extend `range_report` to integer levers and to lists of levels, flagging any level that doesn't appear in the training data. Test it with `{"unit_mode": ["max_gasoline", "max_jet"]}`.
5. Write a `corner_count(data, row, widths)` function that counts training rows within a given distance of the recommended row on each lever and context column. Run it on the slate recommendation from Chapter 112 with crack at 18 and at 13.
6. Refit `short_fit` with `diff` added but `crack` still left out, and repeat the causal comparison. Then add `crack` back. At each step, compare the search's recommendation with `true_margin` and say which column made the difference.
