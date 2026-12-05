# Chapter 118: Margin against sulphur with desirability

Every chapter so far has chased one number: margin in $/bbl. A real planner watches at least 2. The diesel pool has a sulphur spec, and the crude that earns the most margin (heavy, sour crude) is also the crude that loads the most sulphur into the pool.

So the question changes. Which slate gives a margin you're happy with **and** a sulphur level you're happy with, and when you can't have the best of both, how much of one do you give up for the other?

Desirability answers that by turning each response into a score between 0 and 1. A score of 1 means "as good as I need it to be"; 0 means "unacceptable". Then it blends the scores into one number and searches for the inputs that make that number as high as it can go.

The blend has one property a planner should know before trusting it. If any single response scores 0, the whole blend is 0. No amount of extra margin buys back a sulphur level you've called unacceptable.

This chapter runs `optimize_desirability` on the refinery scenario. You'll see the ramps, the blend, how weights shift the trade-off, and a case where the search gives up without saying so.

## Learning Objectives

- Map each response to a 0-1 Derringer-Suich ramp with `goal`, `low`, `high` and `exponent`
- Combine ramps with a weighted geometric mean and explain zero tolerance
- Run `optimize_desirability` and read `predicted` as the composite, then recover each response's prediction
- Shift the trade-off with `weights` and `exponent`, and use `goal="target"`
- Recognise refusals: exact methods, nested fits, mismatched names, missing target

## Two numbers the planner cares about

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

`margin_fit` predicts 19.994 $/bbl for the baseline month. The `sulphur` column (ppm in the diesel pool) has been sitting in the data since Chapter 110, unused. This chapter gives it a model.

## The sulphur model

Sulphur gets its own `linear_reg` workflow. Its formula leaves out the market columns. Crack spread and the crude differential change what a barrel is worth, and sulphur depends on what's in the barrel.

```python
dv_slate = {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40), "throughput": (170.0, 240.0)}
slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}
sulphur_fit = workflow().add_formula("sulphur ~ heavy_share + light_share + throughput + unit_mode") \
    .add_model(linear_reg()).fit(refinery_data)
coefs, stats = sulphur_fit.extract_outputs()[1:3]
print(coefs[["variable", "coefficient", "std_error"]].round(4))
print(stats.loc[stats["metric"].isin(["rmse", "r_squared"]), ["metric", "value"]].to_string(index=False))

fits = {"margin": margin_fit, "sulphur": sulphur_fit}

def responses(row):
    frame = pd.DataFrame([row])
    return {name: round(float(fit.predict(frame)[".pred"].iloc[0]), 3) for name, fit in fits.items()}

print(responses(baseline))
```

```text
                    variable  coefficient  std_error
0                  Intercept       7.6848     0.3110
1                heavy_share      28.2118     0.2649
2                light_share      -0.1361     0.4626
3                 throughput       0.0139     0.0013
4  unit_mode[T.max_gasoline]      -1.5056     0.0538
   metric     value
     rmse   0.50625
r_squared  0.971693
{'margin': 19.994, 'sulphur': 17.379}
```

Each point of heavy share adds about 0.28 ppm of sulphur (28.21 per unit of share). The same point adds about 0.10 $/bbl of margin (10.30 per unit, from Chapter 110's coefficient table). That's the whole trade-off in 2 slopes: heavy crude pays, and it fouls the diesel.

Running the distillate mode adds 1.51 ppm (the `max_gasoline` dummy is -1.5056), and it adds 0.90 $/bbl of margin. Throughput nudges both up.

`responses()` is a small helper used for the rest of the chapter. It predicts both fits on one row and returns a dict. The baseline month sits at 19.994 $/bbl and 17.379 ppm.

## Ramps

A ramp says how good a value is, on a 0-1 scale, between 2 limits you choose. For margin the planner says: below 20 $/bbl the month is a failure, and anything from 25 up is as good as it gets. For sulphur: 22 ppm or more is off spec, and 15 or less earns full marks.

Those 2 sentences are the whole spec:

```python
des = {"margin": {"goal": "maximize", "low": 20.0, "high": 25.0},
       "sulphur": {"goal": "minimize", "low": 15.0, "high": 22.0}}
```

Here's the maths. For `goal="maximize"` with limits $L$ and $H$ and exponent $s$ (default 1):

$$
d(y) = \begin{cases} 0 & y \le L \\ \left(\dfrac{y - L}{H - L}\right)^{s} & L < y < H \\ 1 & y \ge H \end{cases}
$$

`goal="minimize"` flips it: 1 at or below $L$, 0 at or above $H$, and $\left((H - y)/(H - L)\right)^{s}$ between. An exponent above 1 bends the ramp so it only pays out near the good end. Below 1 it pays out early.

The library computes ramps for you. Writing one by hand once is the fastest way to trust it:

```python
def ramp(y, goal, low, high, exponent=1.0, target=None):
    if goal == "maximize":
        return 0.0 if y <= low else 1.0 if y >= high else ((y - low) / (high - low)) ** exponent
    if goal == "minimize":
        return 1.0 if y <= low else 0.0 if y >= high else ((high - y) / (high - low)) ** exponent
    if y <= low or y >= high:
        return 0.0
    if y <= target:
        return ((y - low) / (target - low)) ** exponent
    return ((high - y) / (high - target)) ** exponent

r0 = responses(baseline)
print({name: round(ramp(r0[name], **des[name]), 4) for name in r0})
```

```text
{'margin': 0.0, 'sulphur': 0.6601}
```

At baseline, sulphur scores 0.66: 17.379 ppm is about two-thirds of the way from 22 down to 15. Margin scores 0. The baseline month misses the 20 $/bbl floor by 0.006 $/bbl, less than a cent.

The figure below draws the two ramps and marks where the baseline sits.

![Left: the margin ramp rising from 0 at 20 dollars per barrel to 1 at 25, with a dashed tent for a target of 23 used later in the chapter, and the baseline at 19.99 on the zero floor. Right: the sulphur ramp falling from 1 at 15 ppm to 0 at 22 ppm with the baseline at 17.38 ppm.](../images/ch61_ramps.png)

## The composite and its floor

The ramps are combined with a weighted geometric mean. With ramp scores $d_i$ and weights $w_i$:

$$
D = \exp\!\left(\frac{\sum_i w_i \log d_i}{\sum_i w_i}\right) = \left(\prod_i d_i^{\,w_i}\right)^{1 / \sum_i w_i}
$$

With equal weights and 2 responses, that's $\sqrt{d_1 d_2}$. If any response with a positive weight scores 0, $D$ is 0. That's the zero tolerance: a failure on one response can't be averaged away by the others.

The table below puts the geometric mean next to the plain average for 4 pairs of scores:

```python
def composite(d, w=None):
    w = w or {k: 1.0 for k in d}
    if any(w[k] > 0 and d[k] <= 0 for k in d):
        return 0.0
    return float(np.exp(sum(w[k] * np.log(d[k]) for k in d) / sum(w.values())))

pairs = [(0.5, 0.5), (0.9, 0.1), (1.0, 0.0), (0.0, 0.66)]
table = pd.DataFrame([{"d_margin": a, "d_sulphur": b, "arithmetic": (a + b) / 2,
                       "geometric": round(composite({"margin": a, "sulphur": b}), 4)}
                      for a, b in pairs])
print(table.to_string(index=False))
```

```text
 d_margin  d_sulphur  arithmetic  geometric
      0.5       0.50        0.50        0.5
      0.9       0.10        0.50        0.3
      1.0       0.00        0.50        0.0
      0.0       0.66        0.33        0.0
```

The figure below plots the same four pairs. The geometric bar vanishes whenever either score is zero.

![Paired bars comparing the arithmetic and geometric mean for four pairs of ramp scores. Both give 0.50 for (0.5, 0.5); the geometric mean gives 0.30 for (0.9, 0.1) and 0.00 for (1.0, 0.0) and (0.0, 0.66).](../images/ch61_geometric_vs_arithmetic.png)

Two rows matter. The pair (0.9, 0.1) averages to 0.5 but scores 0.3 on the geometric mean, so a lopsided answer is marked down. And (0.0, 0.66) is the baseline: half-decent sulphur, failed margin, composite 0.

> **Note:** The composite at the baseline is 0, so `baseline_predicted` will be 0.0 and `improvement` will equal the composite at the answer. That's a property of these limits. Pick a margin floor of 19 and the baseline would score above 0.

> **Coming from R?** The `desirability2` package in R builds the same ramps with `d_max()`, `d_min()` and `d_target()` and combines them with `d_overall()`, a geometric mean. The ramp shapes and the zero tolerance match. Here the ramps are dicts, and the search over inputs is part of the call.

## Searching the composite

`optimize_desirability` takes a dict of fits and a dict of ramp specs with the same keys. The rest of the arguments are the ones `optimize_inputs` uses: a baseline, decision variables, constraints and a seed. The levers here are the slate, throughput and unit mode, under the slate budget from Chapter 112.

```python
levers = {**dv_slate, "unit_mode": ["max_gasoline", "max_distillate"]}
res = optimize_desirability(fits, des, baseline, levers, constraints=slate, seed=5)
print(res.method)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in res.best_inputs.items()})
print(round(res.predicted, 4), res.baseline_predicted, round(res.improvement, 4))
print(res.n_evals, res.converged)
print(res.warnings)
```

```text
enumeration+differential_evolution+polish
{'heavy_share': 0.169, 'light_share': 0.4, 'throughput': 240.0, 'unit_mode': 'max_distillate'}
0.6399 0.0 0.6399
449 False
['No expected signs were provided; optimisation used bounds and constraints only.']
```

The answer: heavy share 0.169, light share at its cap of 0.40, throughput at 240 kb/d, and distillate mode. The composite is 0.6399. `converged` is `False` because at least one of the short searches inside a unit mode ran out of budget before SciPy called it done, the rule Chapter 113 sets out for this path.

`method` reads `enumeration+differential_evolution+polish`. The 2 unit modes are tried one at a time, and inside each the 3 continuous levers go to the derivative-free search. The composite is a product of ramps with kinks at their limits, so it isn't a straight line in the levers and the exact solvers from Chapter 113 don't apply.

### Getting margin and sulphur back

`predicted` on this result is the composite score. The two responses the planner reads in a report are on the result too: `res.responses` holds each fit's prediction at `best_inputs`, and `history` has a `pred_margin` and a `pred_sulphur` column next to the composite. The helper from the start of the chapter gives an independent check on the same row:

```python
best_row = {**baseline, **res.best_inputs}
r1 = responses(best_row)
d1 = {name: round(ramp(r1[name], **des[name]), 4) for name in r1}
print({name: round(value, 3) for name, value in res.responses.items()})
print(r1)
print(d1, round(composite(d1), 4))
print(res.history.columns.tolist())
print((res.history["predicted"] == res.history["objective"]).all())
```

```text
{'margin': 22.287, 'sulphur': 15.734}
{'margin': 22.287, 'sulphur': 15.734}
{'margin': 0.4574, 'sulphur': 0.8951} 0.6399
['eval', 'feasible', 'violation', 'predicted', 'objective', 'heavy_share', 'light_share', 'throughput', 'unit_mode', 'pred_margin', 'pred_sulphur']
True
```

Margin rises to 22.287 $/bbl and sulphur falls to 15.734 ppm, and the two lines agree to 3 decimals. Both moved the right way, which is only possible because the search used the other levers: light crude and throughput lift margin cheaply in sulphur terms, so heavy share can drop.

The hand-built composite of the 2 ramps, $\sqrt{0.4574 \times 0.8951}$, matches the library's 0.6399.

> **Warning:** Report the responses, never the composite alone. A composite of 0.64 means nothing to a plant manager. 22.29 $/bbl at 15.7 ppm does.

### Why heavy share lands at 0.169

With light share, throughput and unit mode at their recommended values, both responses are straight lines in heavy share $h$. Write $h_m$ for the share where margin would hit its floor of 20, and $h_s$ for the share where sulphur would hit its ceiling of 22. Then

$$
d_{\text{margin}} \propto (h - h_m), \qquad d_{\text{sulphur}} \propto (h_s - h)
$$

and maximising $w_m \log(h - h_m) + w_s \log(h_s - h)$ gives

$$
h^\ast = \frac{w_m h_s + w_s h_m}{w_m + w_s}.
$$

With equal weights that's the midpoint of the 2 roots. The ramp widths (5 and 7) drop out, because a constant factor inside a log only shifts the sum.

```python
c_m = margin_fit.extract_outputs()[1].set_index("variable")["coefficient"]["heavy_share"]
c_s = coefs.set_index("variable")["coefficient"]["heavy_share"]
at_zero = responses({**best_row, "heavy_share": 0.0})
h_m = (20.0 - at_zero["margin"]) / c_m
h_s = (22.0 - at_zero["sulphur"]) / c_s

def h_star(w_m, w_s):
    return (w_m * h_s + w_s * h_m) / (w_m + w_s)

print(round(h_m, 4), round(h_s, 4), round(h_star(1, 1), 4), round(res.best_inputs["heavy_share"], 4))
```

```text
-0.053 0.3913 0.1691 0.1691
```

The formula and the search agree to 4 decimals. The formula holds only while both responses stay strictly inside their ramps. When one hits a limit, the kink takes over, which is what happens in the next section.

The figure below sweeps heavy share and shows the composite peaking where the two ramps trade off.

![Margin ramp rising, sulphur ramp falling and their geometric mean, the composite, against heavy share. The composite peaks at 0.169 with a value of 0.6399, marked by a star and a dashed line; it drops to zero where sulphur reaches 22 ppm near 0.39.](../images/ch61_composite_vs_heavy.png)

## Weights and exponents

Weights say which response matters more. A weight of 3 on sulphur means a 1% drop in sulphur's score costs as much as a 3% drop in margin's. An exponent of 3 on sulphur's ramp bends it so that only a low sulphur value scores well.

```python
def run(label, d=des, w=None):
    r = optimize_desirability(fits, d, baseline, levers, weights=w, constraints=slate, seed=5)
    resp = responses({**baseline, **r.best_inputs})
    return {"run": label, "heavy_share": round(r.best_inputs["heavy_share"], 3),
            "unit_mode": r.best_inputs["unit_mode"], "margin": resp["margin"],
            "sulphur": resp["sulphur"], "composite": round(r.predicted, 4)}

cubed = {**des, "sulphur": {**des["sulphur"], "exponent": 3.0}}
runs = pd.DataFrame([run("equal"),
                     run("sulphur x3", w={"margin": 1.0, "sulphur": 3.0}),
                     run("margin x3", w={"margin": 3.0, "sulphur": 1.0}),
                     run("sulphur exponent 3", d=cubed)])
print(runs.to_string(index=False))
```

```text
               run  heavy_share      unit_mode  margin  sulphur  composite
             equal        0.169 max_distillate  22.287   15.734     0.6399
        sulphur x3        0.143 max_distillate  22.020   15.000     0.7972
         margin x3        0.280 max_distillate  23.431   18.868     0.6167
sulphur exponent 3        0.143 max_distillate  22.020   15.000     0.6355
```

Light share stays at 0.40, throughput at 240 and the unit in distillate mode in all 4 runs (not shown, to keep the table narrow). Only heavy share moves.

Weighting margin 3 to 1 pushes heavy share up to 0.280: margin 23.431, sulphur 18.868. The formula predicts that number: $h^\ast = (3 \times 0.3913 - 0.0530)/4 = 0.280$.

Weighting sulphur 3 to 1 pulls heavy share down to 0.143, and sulphur lands on exactly 15.000. The formula would say 0.058.

The search stops at 0.143 because that's where sulphur reaches its `low` of 15 and its ramp tops out at 1. Below that point, cutting heavy share costs margin and buys nothing.

The figure below places the four runs on the trade-off line the heavy share sweeps out.

![Gross margin against diesel sulphur as heavy share is swept from 0 to 0.55, a rising line. The equal-weight run sits at 15.7 ppm, the margin-weighted run at 18.9 ppm and 23.4 dollars per barrel, and the sulphur-weighted and sulphur-exponent runs coincide at 15.0 ppm. Shaded zones mark where a ramp scores zero.](../images/ch61_weights_tradeoff.png)

```python
print(round(h_star(3, 1), 4), round(h_star(1, 3), 4))
print(round(runs.loc[1, "composite"] ** 4, 4), round(runs.loc[3, "composite"] ** 2, 4))
```

```text
0.2802 0.058
0.4039 0.4039
```

The figure below sweeps the sulphur weight and compares the formula with the search. They agree until sulphur reaches 15 ppm near a heavy share of 0.143.

![Best heavy share against sulphur weight on a log axis. Search results follow the formula from 0.280 at weight 1/3 to 0.169 at weight 1, then sit flat at 0.143 for larger weights while the unfloored formula keeps falling toward 0.036.](../images/ch61_weight_vs_heavy_share.png)

The second line shows why the last 2 runs pick the same inputs. In the composite, an exponent $s$ on a ramp turns $\log d$ into $s \log d$, which is exactly what a weight of $s$ does. The 2 runs maximise the same product $d_m d_s^3$.

They report it under different roots: the 4th root for the weighted run (weights sum to 4) and the square root for the exponent run (weights sum to 2). Raise each composite back up and both give 0.4039.

> **Tip:** Use weights to say "this response matters more" and exponents to say "this ramp should only pay out near its good end". On the inputs they act the same way, as shown above. On the reported composite they don't, so compare composites only across runs with the same weights and exponents.

## Aiming at a target margin

Sometimes more isn't better. A planner hedging a margin forward might want 23 $/bbl, no more, no less. `goal="target"` builds a tent: 0 at `low`, rising to 1 at `target`, falling back to 0 at `high`. The target must sit strictly between `low` and `high`.

```python
aim = {**des, "margin": {"goal": "target", "low": 20.0, "target": 23.0, "high": 25.0}}
rt = optimize_desirability(fits, aim, baseline, levers, constraints=slate, seed=5)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in rt.best_inputs.items()})
print(round(rt.predicted, 4), responses({**baseline, **rt.best_inputs}))
```

```text
{'heavy_share': 0.169, 'light_share': 0.4, 'throughput': 240.0, 'unit_mode': 'max_distillate'}
0.8262 {'margin': 22.287, 'sulphur': 15.734}
```

Same inputs as the equal-weight run, same 22.287 $/bbl, and a higher composite (0.8262 against 0.6399). The answer never reaches the target.

At 22.287 margin is on the rising side of the tent, where the ramp is $(y - 20)/3$ instead of $(y - 20)/5$. That's the same straight line times a constant, and the $h^\ast$ formula showed constants drop out of the argmax. Only the score changes.

The tent's falling side would bite only if the trade-off wanted margin above 23. Here sulphur holds it below.

## When every candidate scores zero

Zero tolerance has a cost for the search. Tighten the sulphur window to 10-12 ppm and see what comes back:

```python
tight = {**des, "sulphur": {"goal": "minimize", "low": 10.0, "high": 12.0}}
rz = optimize_desirability(fits, tight, baseline, levers, constraints=slate, seed=5)
print(rz.best_inputs)
print(rz.predicted, rz.improvement, rz.n_evals, rz.converged)
print(rz.warnings)
print(rz.history["objective"].max())
```

```text
{'heavy_share': 0.3, 'light_share': 0.3, 'throughput': 200.0, 'unit_mode': 'max_gasoline'}
0.0 0.0 281 True
['No expected signs were provided; optimisation used bounds and constraints only.', 'Every evaluated candidate scored a composite desirability of 0, so the returned inputs are not an optimum and a region scoring above 0 may still exist. Start from a baseline that scores above 0, or loosen the low/high limits.']
0.0
```

All 281 evaluations scored 0. The result hands back the baseline inputs and `converged` is `True`. That `True` is honest about the solver: on a composite that's 0 everywhere, each inner search's population has nothing to tell apart, so it stops at once and reports success.

The second warning is the one to act on. It says every candidate scored 0 and that a region above 0 may still exist.

Read without that warning, the result says "no slate meets both limits". That's wrong. A grid over the same levers finds rows that score above 0:

```python
import itertools
grid = pd.DataFrame(list(itertools.product(np.linspace(0.05, 0.55, 51), np.linspace(0.20, 0.40, 21),
                                           np.linspace(170.0, 240.0, 15), levers["unit_mode"])),
                    columns=["heavy_share", "light_share", "throughput", "unit_mode"])
grid = grid[grid["heavy_share"] + grid["light_share"] <= 0.70].assign(crack=18.0, diff=6.0, cargoes=5)
grid["margin"] = margin_fit.predict(grid)[".pred"].to_numpy()
grid["sulphur"] = sulphur_fit.predict(grid)[".pred"].to_numpy()
grid["composite"] = [composite({k: ramp(row[k], **tight[k]) for k in tight})
                     for _, row in grid[["margin", "sulphur"]].iterrows()]
print(len(grid), (grid["composite"] > 0).sum())
print(grid.nlargest(1, "composite")[["heavy_share", "light_share", "throughput", "unit_mode",
                                     "margin", "sulphur", "composite"]].round(4).to_string(index=False))
```

```text
22620 56
 heavy_share  light_share  throughput    unit_mode  margin  sulphur  composite
        0.06          0.4       240.0 max_gasoline 20.2595  11.1496     0.1486
```

56 of the 22,620 grid rows score above 0. They form a thin sliver of the space, heavy share near its floor with light share and throughput near their caps in gasoline mode, scores up to about 0.15. The search's random starting population never landed in it, and a composite that's 0 everywhere else gives it no slope to follow.

The figure below maps the composite over the slate and shows how thin the sliver is.

![Heatmap of the composite desirability for the 10 to 12 ppm sulphur window over heavy share and light share, at 240 kb/d in gasoline mode. Everything is zero except a narrow wedge at heavy share 0.05 to 0.09 and light share above 0.25. The baseline and the search's returned point both sit in the zero region, away from the dashed slate budget line.](../images/ch61_zero_sliver.png)

One fix is to start the search inside the sliver. The baseline row is always evaluated, once per unit mode, so a baseline in the good region seeds every run:

```python
inside = {**baseline, "heavy_share": 0.05, "light_share": 0.40, "throughput": 240.0}
ri = optimize_desirability(fits, tight, inside, levers, constraints=slate, seed=5)
print(ri.best_inputs, round(ri.predicted, 4))
```

```text
{'heavy_share': 0.05, 'light_share': 0.4, 'throughput': 240.0, 'unit_mode': 'max_gasoline'} 0.1331
```

That finds a composite of 0.1331 at the corner. The grid's best row, at heavy share 0.06, scores 0.1486, so the search didn't climb all the way from the corner to it. The other fix is to loosen the limits until the baseline scores above 0, then tighten them in steps.

> **Warning:** A composite of 0 with `converged` `True` doesn't prove that no input meets your limits, which is what the all-zero warning says. Before you report "infeasible", run a coarse grid like the one above, or check that the baseline itself scores above 0.

## Sign checks on a trade-off

`expected_signs` works here exactly as in Chapter 116. Declare that more heavy crude should raise margin and the check flags the recommendation:

```python
rs = optimize_desirability(fits, des, baseline, levers, constraints=slate, seed=5,
                           expected_signs={"heavy_share": 1})
print(rs.sign_check.round(3).to_string(index=False))
print(rs.warnings)
```

```text
   variable  baseline  recommended  expected_sign  direction  contradicts
heavy_share       0.3        0.169              1         -1         True
[]
```

Heavy share moves from 0.30 down to 0.169 against a declared `+1`, so `contradicts` is `True`. Nothing is wrong with either slope. The cut comes from the trade-off with sulphur, the same way the slate budget flagged light share in Chapter 116.

So when you read a flag on a desirability result, ask first whether another response pulled the lever. Here the sign describes margin alone, and the search is balancing 2 responses.

## Refusals

`optimize_desirability` checks its inputs before it searches. Four mistakes and their messages:

```python
cases = {
    "exact method": dict(method="linprog"),
    "missing spec": dict(desirabilities={"margin": des["margin"]}),
    "target without target": dict(desirabilities={**des, "margin": {"goal": "target", "low": 20.0, "high": 25.0}}),
    "unknown weight": dict(weights={"margin": 1.0, "emissions": 2.0}),
}
for label, change in cases.items():
    args = dict(fits=fits, desirabilities=des, baseline=baseline, decision_vars=levers,
                constraints=slate, seed=5)
    args.update(change)
    try:
        optimize_desirability(**args)
    except ValueError as err:
        print(f"{label}: {err}")
```

```text
exact method: optimize_desirability maximises a composite of several responses. Use method='auto' or method='differential_evolution'.
missing spec: fits and desirabilities must name the same responses; missing specs for ['sulphur'], unknown specs []
target without target: desirability for 'margin' with goal='target' needs target=
unknown weight: weights names responses that are not being optimised: ['emissions']
```

The exact solvers are refused because the composite isn't affine in the levers, so `method` takes only `"auto"` or `"differential_evolution"`. The names in `fits`, `desirabilities` and `weights` must line up, and a weight for a response you aren't scoring is an error, which catches typos.

Nested fits from Chapter 117 are refused unless you say which group to optimise:

```python
import warnings
sulphur_formula = "sulphur ~ heavy_share + light_share + throughput + unit_mode"
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    nested_margin = workflow().add_formula(formula).add_model(linear_reg()) \
        .fit_nested(refinery_data, group_col="refinery", per_group_prep=False)
    nested_sulphur = workflow().add_formula(sulphur_formula).add_model(linear_reg()) \
        .fit_nested(refinery_data, group_col="refinery", per_group_prep=False)
try:
    optimize_desirability({"margin": nested_margin, "sulphur": nested_sulphur}, des,
                          baseline, levers, constraints=slate, seed=5)
except ValueError as err:
    print(err)

coast = {"margin": nested_margin.group_fits["coast"], "sulphur": nested_sulphur.group_fits["coast"]}
rc = optimize_desirability(coast, des, baseline, levers, constraints=slate, seed=5)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in rc.best_inputs.items()},
      round(rc.predicted, 4))
```

```text
optimize_desirability does not accept a nested fit without group= (response 'margin'): one composite over several groups would need one shared decision vector for groups that each have their own decision. Pass group= to select one fitted group, or optimise one group's workflow. See the Composition section of the py_optimize docstring.
{'heavy_share': 0.168, 'light_share': 0.4, 'throughput': 240.0, 'unit_mode': 'max_distillate'} 0.6756
```

One composite over several refineries would need one shared lever vector for refineries that each have their own, so the call is refused. Pass `group="coast"` and every nested fit is cut down to that refinery's own model; a pooled fit in the same call is used as it is. The same choice is made by hand above: take one refinery's workflows out of the nested fits (`group_fits` holds them, one per refinery) and pass those. Coast's own models pick heavy share 0.168 and score 0.6756. Loop over the refineries if you need all 3.

> **py-tidymodels Extra:** The same Derringer-Suich ramps and geometric mean appear in `WorkflowSetResults.desirability`, which ranks fitted models by several metrics at once. There the inputs are rmse, r_squared and friends, and nothing is searched. Here the inputs are the levers.

## Summary

- A ramp maps one response to 0-1 with `goal` (`"maximize"`, `"minimize"` or `"target"`), `low`, `high` and an optional `exponent`. `goal="target"` also needs `target` strictly between `low` and `high`.
- The composite is a weighted geometric mean of the ramps. Any response with a positive weight that scores 0 makes the composite 0.
- `optimize_desirability` always searches (`method` takes `"auto"` or `"differential_evolution"`). `predicted`, `baseline_predicted`, `improvement` and `history["objective"]` carry the composite. `result.responses` and the `pred_<response>` history columns carry the responses, so the report line comes straight off the result.
- On linear fits, the best heavy share is a weighted average of the 2 shares where each response would hit its failing limit, until a ramp tops out and its kink takes over.
- An exponent $s$ on a ramp picks the same inputs as a weight of $s$. The reported composites differ because the root differs.
- A composite of 0 everywhere the search looked comes back with the baseline inputs and `converged` `True`, plus a warning that every candidate scored 0, even when a better region exists. Check with a grid or a baseline that scores above 0.
- A sign flag can come from the trade-off between responses, with nothing wrong in the slope.
- Nested fits need `group=` to select one refinery (or pass that group's workflows from `group_fits`); one composite over several groups is refused.

Chapter 119 closes the Part with the inputs the search refuses outright, what happens when the bounds run past the training data, and why an optimum over a fitted model isn't a statement about cause.

## Exercises

1. Move the margin floor from 20 to 19 and rerun the equal-weight search. What is `baseline_predicted` now, and does `best_inputs` change? Use the $h^\ast$ formula to predict the new heavy share before you run it.
2. Give sulphur a weight of 0. What does the composite reduce to, and how does the answer compare with `optimize_inputs` on `margin_fit` with the same levers and `slate`?
3. Find the smallest sulphur weight (to 1 decimal place) at which sulphur reaches its `low` of 15. Check your answer against $h^\ast$ and the share at which `sulphur_fit` predicts 15 ppm.
4. Set the margin exponent to 1.5 and the sulphur exponent to 0.5. Which run from the weights table picks the same inputs? Confirm by raising the composites to the right powers.
5. Add `cargoes` as an integer lever `(2, 8, "integer")`. Sulphur's formula doesn't use cargoes. What does the search do with it, and why?
6. Write a function that takes the arguments of an `optimize_desirability` call, runs it, and raises if `predicted` is 0 while a coarse grid over the same levers finds a row that scores above 0. Test it on the 10-12 ppm window.
