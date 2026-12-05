# Chapter 137: Shocks, tornadoes and elasticities

The desk head walks over with one question: "If distillate stocks draw 10% this month, what does the model say happens to the gasoil crack?"

You could answer with a partial dependence curve from Chapter 136 (Effect curves: partial dependence, ICE and ALE). But the question names one input and one size of move, and it wants one number back in $/bbl.

That's what the 3 methods in this chapter do. Each one takes the rows you hand it, moves one input by a set percentage, predicts again and reports how far the mean prediction moved.

One-at-a-time (OAT) sweeps a grid of moves. The tornado takes one move down and one up. Elasticity turns the answer into a percentage per percentage, so inputs in different units line up.

If you act on the numbers, the chapter gives you 2 cautions. A percentage move means something very different for stocks than for a temperature in deg C. And the rows you pass decide which weeks the answer is about.

If you build the model, the chapter covers `shock_grid`, `shock_pct`, `shock_type`, the deprecated `baseline=` argument, the 3 meanings of the `sign_elasticity` column and `tornado_chart`.

## Learning Objectives

- Run `method="oat"`, `"tornado"` and `"elasticity"` and read `importance`, `direction`, `sign_elasticity` and the `curves` rows
- Explain proportional shocks, and why a 10% shock to a temperature in deg C is a small move whose size depends on where zero sits
- Set `shock_grid` and `shock_pct`, and switch to `shock_type="additive"` or `"sd"` when a percentage is the wrong unit
- Scope a scenario to winter by passing the winter rows as `data`, and know why `baseline=` is deprecated
- Know that OAT and tornado put a slope in $/bbl into `sign_elasticity`, and only `method="elasticity"` puts a unit-free number there

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes a real hub or a real market.

A gasoil crack spread ($/bbl) is modelled weekly at 3 hubs over 120 weeks, from air temperature (deg C), gasoil demand (kb/d), distillate stocks (days of cover), tanker freight ($/t) and Brent ($/bbl). Temp and demand move almost in lockstep (r = -0.974).

The generator adds a premium when stocks are tight and the weather is cold at the same time. Temp has no term of its own; it reaches the crack only through that premium.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, boost_tree
from py_workflows import workflow

rng = np.random.default_rng(3412)
n_weeks = 120
hub = np.repeat(["nwe", "med", "usgc"], n_weeks)
week = np.tile(pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON"), 3)
season = np.tile(np.cos(2 * np.pi * np.arange(n_weeks) / 52.0), 3)   # 1 in early January
temp = 11.0 - 8.0 * season + rng.normal(0, 2.0, 3 * n_weeks)          # air temperature, deg C
demand = 640.0 - 18.0 * temp + rng.normal(0, 25.0, 3 * n_weeks)       # gasoil demand, kb/d
stocks = 34.0 - 0.012 * (demand - 440.0) + rng.normal(0, 4.0, 3 * n_weeks)  # days of cover
freight = rng.uniform(18.0, 42.0, 3 * n_weeks)                        # tanker freight, $/t
brent = np.tile(82.0 + 8.0 * np.sin(np.arange(n_weeks) / 9.0) + rng.normal(0, 2.0, n_weeks), 3)  # Brent, $/bbl
hub_gap = pd.Series(hub).map({"nwe": 0.0, "med": -1.5, "usgc": 1.0}).to_numpy()
crack = (4.0 + 0.025 * demand - 0.20 * (stocks - 34.0) + 0.06 * freight + 0.08 * brent
         + 0.08 * np.clip(34.0 - stocks, 0, None) * np.clip(12.0 - temp, 0, None)
         + hub_gap + rng.normal(0, 1.0, 3 * n_weeks))                   # gasoil crack, $/bbl
gasoil = pd.DataFrame({"hub": hub, "week": week, "crack": crack, "temp": temp,
                       "demand": demand, "stocks": stocks, "freight": freight, "brent": brent})

cutoff = pd.Timestamp("2024-08-12")                  # last 36 weeks of each hub held out
train, test = gasoil[gasoil["week"] < cutoff], gasoil[gasoil["week"] >= cutoff]
formula = "crack ~ temp + demand + stocks + freight + brent"
lin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
gbm_fit = (workflow().add_formula(formula)
           .add_model(boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1)
                      .set_mode("regression")).fit(train))
print(gasoil.shape, len(train), len(test))
print(round(gasoil["temp"].corr(gasoil["demand"]), 3))
```

```text
(360, 8) 252 108
-0.974
```

Every shock in this chapter is applied to the 108 held-out rows in `test`, or to a subset of them.

Every call passes `perturb="baked"`. All 3 methods default to `"raw"`, and on a plain formula workflow the library runs that as `"baked"`; Chapter 134 (Sensitivity analysis: how a fitted model responds to its inputs) explains the switch. On this workflow the 2 give the same numbers.

## One input at a time

In plain terms: take every test week, cut its stocks by 20%, ask the model for the crack, and average.

Do the same at -10%, -5%, 0, +5%, +10% and +20%. Subtract the unshocked average from each. That's an OAT sweep for stocks, and the library repeats it for each input in turn while holding the others as observed.

The move is proportional. Each row's value is multiplied by `(1 + shock)`, so a week at 30 days of cover goes to 24 at -20% and a week at 40 goes to 32. The source switches to an additive shock scaled by the standard deviation only when a column's mean absolute value is below 1e-8 (a dummy or a centred column); none of the scenario's inputs comes close.

### Worked example 1: the default sweep on both fits

```python
pd.set_option("display.width", 120)
oat_lin = lin_fit.sensitivity(test, method="oat", perturb="baked")
oat_gbm = gbm_fit.sensitivity(test, method="oat", perturb="baked")
print(oat_gbm)
cols = ["feature", "importance", "direction", "sign_elasticity", "importance_category"]
print(oat_lin.scores[cols].round(3).to_string(index=False))
print(oat_gbm.scores[cols].round(3).to_string(index=False))
print(oat_gbm.metadata["shock_grid"], round(oat_gbm.metadata["baseline_mean"], 3))
```

```text
SensitivityResult(method='oat', perturb='baked', features=5, curve_rows=35)
feature  importance direction  sign_elasticity importance_category
 stocks       2.633         -          -13.167            critical
 demand       1.966         +            9.831            moderate
  brent       0.895         +            4.477            moderate
freight       0.354         +            1.769               minor
   temp       0.252         -           -1.261               minor
feature  importance direction  sign_elasticity importance_category
 stocks       3.275         -          -12.583            critical
 demand       2.390         +            8.969            moderate
  brent       0.603     mixed            1.781            moderate
freight       0.569         +            2.770               minor
   temp       0.212         -           -0.985               minor
[-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2] 25.457
```

The default grid is the 7 shocks in the metadata. The baseline is the mean prediction on the unshocked rows, 25.457 $/bbl for the boosted fit.

`importance` is the largest absolute move anywhere on the grid. For stocks on the boosted fit that's 3.275 $/bbl, reached at the -20% end. Both fits put stocks first and demand second, which is the order PFI in Chapter 134 gave the boosted fit.

`sign_elasticity` is a least-squares slope of the effect on the shock. Its unit is $/bbl per unit of fractional shock: -13.167 for stocks on the linear fit means a 10% draw lifts the crack by about 1.32 $/bbl. That's a slope, and the column name will mislead you if you forget it.

The last section of the chapter puts the 3 meanings side by side.

`direction` is `'+'` or `'-'` when the effects rise or fall at every step of the grid, and `'mixed'` otherwise. Brent on the boosted fit is mixed. The curves show why:

```python
from py_sensitivity import curve_line

grid = oat_gbm.curves.pivot(index="feature_value", columns="feature", values="effect")
print(grid[["stocks", "demand", "brent", "temp"]].round(3))
fig_oat = curve_line(oat_gbm, feature="stocks")
print(fig_oat.layout.title.text, len(fig_oat.data), oat_gbm.plot().layout.title.text)
```

```text
feature        stocks  demand  brent   temp
feature_value
-0.20           3.275  -2.390  0.003  0.151
-0.10           1.555  -1.046 -0.059  0.114
-0.05           0.773  -0.453 -0.096  0.057
 0.00           0.000   0.000  0.000  0.000
 0.05          -0.549   0.434  0.235 -0.064
 0.10          -1.011   0.728  0.447 -0.133
 0.20          -1.717   1.210  0.603 -0.212
OAT curve: stocks 1 OAT curve: stocks
```

Read the brent column from 0 downwards: the effect dips to -0.096 at -5%, climbs back to -0.059 at -10% and reaches 0.003 at -20%. It turns round, so it's mixed. A 20% Brent cut drops below anything the model saw in training, and the next section shows what a tree does there.

`curve_line(oat_gbm, feature="stocks")` draws the stocks sweep as one line. Leave out `feature=` and you get the top-ranked input, which here is stocks; `oat_gbm.plot()` does the same.

![One-at-a-time sweeps of each input from -20% to +20% on the linear fit (left) and the boosted fit (right), showing the change in mean predicted crack. The linear lines are straight; the boosted curves bend, most visibly for demand and for Brent below zero.](../images/ch64_oat_curves.png)

### Worked example 2: a wider grid on stocks

The stocks column is lopsided on the boosted fit. A 20% draw adds 3.275 $/bbl; a 20% build takes off only 1.717.

The linear fit can't do that, because a straight line gives the same size of move both ways. Widen the grid to ±30% on stocks alone:

```python
wide = [-0.3, -0.15, 0.0, 0.15, 0.3]
for name, f in [("linear", lin_fit), ("boosted", gbm_fit)]:
    r = f.sensitivity(test, method="oat", variables=["stocks"], shock_grid=wide, perturb="baked")
    print(name, r.curves["effect"].round(3).tolist(), round(r.scores["sign_elasticity"].iloc[0], 3))
print(round(test["stocks"].mean(), 2), round(train["stocks"].min(), 2))
```

```text
linear [3.95, 1.975, 0.0, -1.975, -3.95] -13.167
boosted [4.663, 2.495, 0.0, -1.45, -2.269] -11.872
33.2 20.34
```

The linear line is straight and the boosted line bends. The boosted draw side climbs faster than the build side falls.

![Change in mean predicted crack for stocks shocked from -30% to +30%: the linear fit in blue is a straight line through zero, the boosted fit in orange gives +4.66 at -30% and -2.27 at +30%.](../images/ch64_stocks_wide_sweep.png)

A 30% draw lifts the boosted crack by 4.663 $/bbl and a 30% build lowers it by 2.269. That's the generator's premium at work: it only switches on below 34 days of cover, so draws hit harder than builds. The linear fit splits the difference at 3.95 each way.

The slope moved too, from -12.583 on the default grid to -11.872 here. An OAT slope is a straight line drawn through a bent curve, so it depends on how wide you sweep. Quote it with the grid.

And check where the grid lands. The test mean is 33.2 days; a 30% draw takes that to about 23.

The training minimum is 20.34, so the mean week stays inside what the model has seen, but the tightest test weeks don't. Chapter 119 (Refusals, extrapolation and what an optimum means) covers what a tree does past the edge of its data.

> **Note:** For OAT, `importance_std` is the standard deviation of the 7 effects along the grid. It measures how much the curve bends and climbs, and carries no sampling noise. `confidence_intervals()` knows that, and leaves the bounds empty for every method except PFI:

```python
ci = oat_gbm.confidence_intervals()
print(ci[["feature", "importance", "importance_std", "ci_lower", "ci_upper"]].round(3).to_string(index=False))
```

```text
feature  importance  importance_std  ci_lower  ci_upper
 stocks       3.275           1.569       NaN       NaN
 demand       2.390           1.125       NaN       NaN
  brent       0.603           0.253       NaN       NaN
freight       0.569           0.341       NaN       NaN
   temp       0.212           0.122       NaN       NaN
```

There's no randomness in an OAT run (the same rows and the same grid give the same numbers every time), so there's no interval to give. `confidence_intervals()` fills its bounds for PFI only, and Chapter 140 (How much to trust an importance ranking) explains what those cover.

## The tornado chart

A tornado is the stakeholder version of OAT. Each input gets 2 shocks, `-shock_pct` and `+shock_pct` (default 0.10), and one bar per side. Sort by the gap between the 2 ends and the widest bar goes on top, which gives the chart its shape.

In plain terms: if each input moved 10% either way, which one swings the crack furthest?

### Worked example 3: tornadoes on both fits

```python
from py_sensitivity import tornado_chart

tor_lin = lin_fit.sensitivity(test, method="tornado", perturb="baked")
tor_gbm = gbm_fit.sensitivity(test, method="tornado", perturb="baked")
for name, r in [("linear", tor_lin), ("boosted", tor_gbm)]:
    sides = r.curves.pivot(index="feature", columns="feature_value", values="effect")
    sides["gap"] = r.scores.set_index("feature")["importance"]
    print(name); print(sides.sort_values("gap", ascending=False).round(3))
fig = tornado_chart(tor_gbm, title="Gasoil crack: +-10% shocks, boosted fit")
print(type(fig).__name__, [trace.name for trace in fig.data], fig.layout.title.text)
```

```text
linear
feature_value   -0.1    0.1    gap
feature                           
stocks         1.317 -1.317  2.633
demand        -0.983  0.983  1.966
brent         -0.448  0.448  0.895
freight       -0.177  0.177  0.354
temp           0.126 -0.126  0.252
boosted
feature_value   -0.1    0.1    gap
feature                           
stocks         1.555 -1.011  2.566
demand        -1.046  0.728  1.774
freight       -0.249  0.334  0.584
brent         -0.059  0.447  0.506
temp           0.114 -0.133  0.247
Figure ['Shock -10%', 'Shock +10%'] Gasoil crack: +-10% shocks, boosted fit
```

The `curves` frame holds 2 rows per input, with `feature_value` -0.1 and +0.1. Those are the shocks; the input's own values aren't stored. `importance` is the gap between them. On the linear fit the 2 sides are mirror images and the tornado ranks exactly as OAT did.

The boosted fit tells you more. A 10% stock draw adds 1.555 $/bbl and a 10% build takes off 1.011, the same lopsided premium as before at a smaller scale.

Brent is stranger: -0.059 down and +0.447 up. Ask where -10% puts it.

```python
low_brent = test["brent"] * 0.9
print(round(train["brent"].min(), 2), round(test["brent"].mean(), 2), int((low_brent < train["brent"].min()).sum()))
```

```text
72.04 78.24 72
```

Brent in the test window sits near the bottom of its training range, so a 10% cut pushes 72 of the 108 rows below the lowest Brent the model was trained on. A boosted tree is flat past its last split, so the down side of the brent bar is close to zero. The bar is reporting the edge of the training data, and a trader reading it would think the crack shrugs off a Brent fall.

`tornado_chart` returns a plotly `Figure` with one trace per side, named from the shocks. `tor_gbm.plot()` picks the same chart. Put it in front of the desk with the brent caveat attached.

> **Tip:** `shock_pct=0.2` gives a 20% tornado. On the boosted fit the stocks gap grows to 4.993 and demand to 3.600, roughly double, while the ranking holds. Pick the size from the question ("a 10% draw") and say it on the chart title.

![Tornado bars for a 10% cut (blue) and a 10% rise (orange) in each input, linear fit left and boosted fit right. On the boosted fit the Brent bar is almost one-sided because 72 of the 108 shocked rows fall below the lowest Brent in training, where a tree is flat.](../images/ch64_tornado.png)

## Elasticity: a unit-free answer

Stocks are in days of cover and Brent is in $/bbl. A slope of -13 for one and 4.5 for the other doesn't tell you which matters more, because a 10% move is a different thing for each. Elasticity puts both on the same footing: the percentage change in the crack per percentage change in the input.

For a shock size $s$ (default `shock_pct=0.01`), mean predictions $\bar f_{+s}$ and $\bar f_{-s}$ on the shocked rows and baseline mean $\bar f_0$:

$$
e = \frac{\left(\bar f_{+s} - \bar f_{-s}\right) / \bar f_0}{2s}
$$

An elasticity of -0.5 means a 1% rise in the input lowers the crack by about 0.5%.

### Worked example 4: elasticities on both fits

```python
el_lin = lin_fit.sensitivity(test, method="elasticity", perturb="baked")
el_gbm = gbm_fit.sensitivity(test, method="elasticity", perturb="baked")
both = pd.DataFrame({"linear": el_lin.scores.set_index("feature")["sign_elasticity"],
                     "boosted": el_gbm.scores.set_index("feature")["sign_elasticity"]})
print(both.round(3)); print(el_lin.curves, el_lin.metadata["shock_pct"])
```

```text
         linear  boosted
feature                 
brent     0.175    0.087
demand    0.385    0.372
freight   0.069    0.136
stocks   -0.516   -0.555
temp     -0.049   -0.055
None 0.01
```

Stocks and demand dominate on both fits. Brent and freight swap places between them.

![Horizontal bars of elasticity for stocks, demand, brent, freight and temp on the linear fit (blue) and boosted fit (orange); stocks are near -0.52 and -0.56, demand near 0.38 and 0.37, and temp is close to zero on both.](../images/ch64_elasticity_two_fits.png)

For elasticity, `sign_elasticity` is the real elasticity and `importance` is its absolute value. There are no curves.

Stocks lead on both fits: a 1% stock build takes about 0.5% off the crack. Demand follows at about 0.38. Brent drops to fourth on the boosted fit (0.087), the same flat edge again.

To check the formula, reproduce the linear stocks number with `predict` and nothing else:

```python
s = 0.01
lo, hi = test.copy(), test.copy()
lo["stocks"], hi["stocks"] = test["stocks"] * (1 - s), test["stocks"] * (1 + s)
base = lin_fit.predict(test)[".pred"].mean()
by_hand = (lin_fit.predict(hi)[".pred"].mean() - lin_fit.predict(lo)[".pred"].mean()) / base / (2 * s)
print(round(by_hand, 3), round(base, 3))
slope = tor_lin.scores.set_index("feature").loc["stocks", "sign_elasticity"]
print(round(slope, 3), round(slope / base, 3))
```

```text
-0.516 25.531
-13.167 -0.516
```

The second line is the link between the methods.

The tornado slope, -13.167 $/bbl per unit of fractional shock, divided by the baseline mean of 25.531 $/bbl, is the elasticity. On a linear fit that holds exactly. On a curved fit it holds only near the shock size you used.

Which is why `shock_pct` matters on the boosted fit:

```python
for pct in [0.01, 0.05, 0.10]:
    r = gbm_fit.sensitivity(test, method="elasticity", shock_pct=pct, perturb="baked")
    print(pct, r.scores.set_index("feature")["sign_elasticity"].round(3).to_dict())
```

```text
0.01 {'stocks': -0.555, 'demand': 0.372, 'freight': 0.136, 'brent': 0.087, 'temp': -0.055}
0.05 {'stocks': -0.52, 'demand': 0.348, 'freight': 0.136, 'brent': 0.13, 'temp': -0.048}
0.1 {'stocks': -0.504, 'demand': 0.348, 'freight': 0.115, 'brent': 0.099, 'temp': -0.049}
```

Each input gets 3 bars, one per shock size. Brent changes most between sizes, relative to its own value.

![Grouped horizontal bars of boosted-fit elasticity for each input at shock sizes of 1%, 5% and 10%; stocks run from -0.555 to -0.504 and brent goes 0.087, 0.130, 0.099.](../images/ch64_elasticity_shock_size.png)

Stocks slide from -0.555 to -0.504 as the shock widens. Brent moves from 0.087 to 0.130 and back to 0.099.

A tree's prediction is a step function, so a 1% nudge crosses only the splits that sit close to each row's value. Run 2 or 3 sizes before you quote an elasticity from a tree.

> **Note:** If the baseline mean prediction is about 0 (below 1e-12), the source warns and returns NaN for every elasticity. A crack spread near zero would hit that.

## What a percentage shock means for temperature

Temp ranks last on every shock method in this chapter: 0.252 on the linear tornado, 0.247 on the boosted one. PFI in Chapter 134 ranked it third. Which is right?

Both rankings are correct for their own question, and the shock question here has a units problem. A 10% shock to a temperature in deg C is 10% of the distance from the freezing point of water, which has nothing to do with gasoil.

```python
print(round(test["temp"].mean(), 2), round(test["temp"].min(), 2), int((test["temp"] < 0).sum()))
```

```text
7.94 -0.75 1
```

At the test mean of 7.94 deg C, ±10% is about ±0.8 deg C, a small move in winter weather. The one week below zero gets shocked the other way: "+10%" takes -0.75 to -0.83, colder. A stocks shock of 10% is 3.3 days of cover, a big draw.

### Worked example 5: the same model in kelvin

To show the move depends only on where zero sits, refit the linear model with temp in kelvin. The predictions don't change, and the tornado does:

```python
train_k = train.assign(temp=train["temp"] + 273.15)
test_k = test.assign(temp=test["temp"] + 273.15)
lin_k = workflow().add_formula(formula).add_model(linear_reg()).fit(train_k)
same = np.abs(lin_k.predict(test_k)[".pred"].to_numpy() - lin_fit.predict(test)[".pred"].to_numpy()).max()
print(f"{same:.1e}")
for unit, f, d in [("deg C", lin_fit, test), ("kelvin", lin_k, test_k)]:
    t = f.sensitivity(d, method="tornado", variables=["temp", "stocks"], perturb="baked")
    e = f.sensitivity(d, method="elasticity", variables=["temp"], perturb="baked")
    print(unit, t.scores[["feature", "importance"]].round(3).values.tolist(), round(e.scores["sign_elasticity"].iloc[0], 3))
```

```text
1.4e-14
deg C [['stocks', 2.633], ['temp', 0.252]] -0.049
kelvin [['temp', 8.927], ['stocks', 2.633]] -1.748
```

The 2 fits agree to 1.4e-14 $/bbl on every test week.

In kelvin, temp jumps from last to first on the tornado (8.927 against 2.633) and its elasticity grows 36-fold. Nothing about the market changed; the zero moved. A 10% shock in kelvin is about 28 degrees, which is a different season.

So proportional shocks only make sense for inputs on a ratio scale, where zero means "none of it": stocks, demand, freight, Brent. Temperature in deg C or deg F isn't one. The next example shows the fix.

### Worked example 6: additive and standard-deviation shocks

For temp, ask the question in the unit a trader uses: one degree colder. `shock_type="additive"` adds the shock to the column in its own units, and `shock_pct` is then read as degrees (or days of cover, or kb/d). `shock_type="sd"` adds that many standard deviations, which is unit-free:

```python
for name, f in [("linear", lin_fit), ("boosted", gbm_fit)]:
    t = f.sensitivity(test, method="tornado", variables=["temp"], shock_type="additive",
                      shock_pct=1.0, perturb="baked")
    s_ = f.sensitivity(test, method="tornado", variables=["stocks"], shock_type="additive",
                       shock_pct=3.0, perturb="baked")
    print(name, t.curves["effect"].round(3).tolist(), s_.curves["effect"].round(3).tolist())
```

```text
linear [0.159, -0.159] [1.19, -1.19]
boosted [0.131, -0.137] [1.388, -1.004]
```

The effects come in the order -shock, +shock. One degree colder adds 0.159 $/bbl on the linear fit, the temp coefficient exactly. A 3-day stock draw adds 1.19 on the linear fit and 1.388 on the boosted one, and the boosted fit is lopsided again.

Now the Celsius and kelvin fits agree, because adding a number of units doesn't care where zero sits:

```python
for unit, f, d in [("deg C", lin_fit, test), ("kelvin", lin_k, test_k)]:
    t = f.sensitivity(d, method="tornado", variables=["temp", "stocks"], shock_type="sd",
                      shock_pct=0.5, perturb="baked")
    print(unit, t.scores[["feature", "importance"]].round(3).values.tolist())
```

```text
deg C [['stocks', 1.693], ['temp', 0.774]]
kelvin [['stocks', 1.693], ['temp', 0.774]]
```

With a half-standard-deviation shock both units give the same ranking and the same bars. Use `"proportional"` (the default) for ratio-scale inputs, `"additive"` when the desk thinks in units, and `"sd"` to compare inputs on one footing.

These are now comparable in units the desk uses. They also show the cost of holding the others fixed: in this data a cold week brings high demand with it, and a one-input shock asks the model about a cold week with the old demand. Chapter 136 covers that trap for curves, and it applies to every shock here.

![The tornado gap for stocks and temp when temperature is stored in deg C or kelvin. A proportional 10% shock (left) ranks temp last in deg C and first in kelvin (0.25 against 8.93 $/bbl). A shock of half a standard deviation (right) gives the same answer in both units.](../images/ch64_units_matter.png)

## Winter scenarios

The desk head's real question is about this winter, when stocks are tight and the weather is cold. Every result so far averaged over all 108 test weeks, July included.

The rows you pass as `data` are the rows that get shocked. So a winter scenario is a winter subset:

### Worked example 7: winter rows as data

```python
import warnings
winter = test[test["temp"] < 4]
print(len(winter), round(winter["temp"].mean(), 2), round(winter["stocks"].mean(), 2))
in_winter = gbm_fit.sensitivity(winter, method="elasticity", perturb="baked")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    via_baseline = gbm_fit.sensitivity(test, method="elasticity", baseline=winter, perturb="baked")
cmp = pd.DataFrame({"all weeks": el_gbm.scores.set_index("feature")["sign_elasticity"],
                    "winter as data": in_winter.scores.set_index("feature")["sign_elasticity"],
                    "baseline=winter": via_baseline.scores.set_index("feature")["sign_elasticity"]})
print(cmp.round(3))
print(round(in_winter.metadata["baseline_mean"], 3), round(via_baseline.metadata["baseline_mean"], 3),
      in_winter.scores["n_samples_used"].iloc[0], via_baseline.scores["n_samples_used"].iloc[0])
print([w.category.__name__ for w in caught if issubclass(w.category, DeprecationWarning)])
```

```text
28 2.29 31.93
         all weeks  winter as data  baseline=winter
feature
brent        0.087           0.241            0.241
demand       0.372           0.443            0.443
freight      0.136           0.076            0.076
stocks      -0.555          -0.928           -0.928
temp        -0.055          -0.019           -0.019
29.011 29.011 28 28
['DeprecationWarning']
```

On the 28 winter weeks (mean 2.29 deg C, 31.93 days of cover) the stocks elasticity is -0.928, about 1.7 times the all-weeks figure. That's the cold, tight-stock premium, and it's the number the desk head asked for.

`baseline=` is deprecated and now gives the same answer as passing the rows as `data`: the baseline rows are the rows that get shocked, and the call warns you to pass them as `data`. Earlier releases shocked all of `test` and only swapped the reference mean, which shifted every tornado bar down by the gap between the winter and all-weeks means.

The tornado agrees too, with no offset between the sides:

```python
tor_winter = gbm_fit.sensitivity(winter, method="tornado", perturb="baked")
print(tor_winter.curves.pivot(index="feature", columns="feature_value", values="effect").loc[["stocks", "demand", "temp"]].round(3))
```

```text
feature_value   -0.1    0.1
feature
stocks         2.244 -1.572
demand        -0.938  0.486
temp           0.031 -0.022
```

The left panel is the all-weeks tornado and the right panel is the winter one, on the same axis. Stocks grows and temp vanishes.

![Tornado bars for stocks, demand and temp on the boosted fit with a 10% cut (blue) and 10% rise (orange): over all 108 test weeks (left) and over the 28 winter weeks (right). The stocks draw bar grows from 1.56 to 2.24 $/bbl in winter and temp shrinks to almost nothing.](../images/ch64_winter_tornado.png)

With winter rows as data, a 10% stock draw adds 2.244 $/bbl, against 1.555 over all weeks.

> **Warning:** To ask "how sensitive is the crack in winter", pass the winter rows as `data`, and check `n_samples_used`.

One more check on the winter answer, in days rather than percent:

```python
for f in (gbm_fit, lin_fit):
    r = f.sensitivity(winter, method="tornado", variables=["stocks"], shock_type="additive",
                      shock_pct=3.0, perturb="baked")
    print(round(r.curves.loc[r.curves["feature_value"] < 0, "effect"].iloc[0], 3))
```

```text
2.072
1.19
```

A 3-day draw in winter adds 2.072 $/bbl on the boosted fit and 1.19 on the linear one, which gives the same 1.19 in every season because it has no way to see the premium. If the desk is trading winter tightness, the linear model's answer is more than 40% short.

![Elasticities on the boosted fit over all 108 test weeks (grey) and over the 28 winter weeks (blue). Stocks goes from -0.555 to -0.928 when only winter rows are used, while the other inputs change less.](../images/ch64_winter_elasticity.png)

## Reading `sign_elasticity`

The column has one name and 3 meanings. For the linear stocks row:

| Method | `sign_elasticity` | Unit | How it's computed |
|---|---|---|---|
| `oat` | -13.167 | $/bbl per unit fractional shock | least-squares slope of effect on shock across `shock_grid` |
| `tornado` | -13.167 | $/bbl per unit fractional shock | (high minus low) / (2 × `shock_pct`) |
| `elasticity` | -0.516 | none (% per %) | the formula above |

Divide either of the first 2 by `metadata["baseline_mean"]` to get an elasticity at that shock size. Don't put OAT or tornado `sign_elasticity` values on a slide labelled "elasticity".

These methods describe the fitted model at the rows you pass. They don't pick a level for anything.

If the desk wants the stock level that maximises the predicted crack inside some limits, that's `optimize_inputs` in Chapter 110 (Choosing inputs for a fitted model). If a lag recipe sits in front of the model, a shock to stocks also moves its lags, and Chapter 142 (Recipes, time series and the limits of sensitivity) covers what `perturb="raw"` does there.

## Summary

- OAT, tornado and elasticity shock one input on the rows in `data` (by default multiplying by `(1 + shock)`), predict and compare the mean to the unshocked mean. `shock_type="additive"` adds units and `"sd"` adds standard deviations.
- OAT sweeps `shock_grid` (default ±20%, 7 points); `importance` is the largest absolute move and `curves` holds the whole sweep. Tornado uses ±`shock_pct` (default 10%); `importance` is the gap and `tornado_chart` draws it.
- Elasticity (default `shock_pct=0.01`) is the only method that puts a unit-free number in `sign_elasticity`. On a tree it moves with the shock size, so try more than one.
- Proportional shocks depend on where zero sits. Temp in deg C ranks last on every shock method; the same model in kelvin ranks it first. Use `shock_type="additive"` or `"sd"` for inputs like temperature.
- Asymmetric tornado bars on the boosted fit come from 2 sources here: the cold, tight-stock premium (stocks) and the edge of the training data (brent).
- A winter scenario means winter rows passed as `data`. `baseline=` is deprecated and shocks the baseline rows, so pass them as `data`.

Chapter 138 (Screening every input with Morris elementary effects) moves every input across its whole range instead of a few percent around the observed rows.

## Exercises

1. Run the boosted tornado with `shock_pct=0.05` and `0.2`, and divide each stocks bar by the shock size. Does the response per unit of shock grow or shrink as the shock widens? Use the generator formula to explain why.
2. Use `variables=["brent"]` and `shock_grid=[-0.1, -0.05, 0.0, 0.05, 0.1]` on both fits. At what shock does the boosted brent curve go flat? Find the Brent value where that happens and compare it with `train["brent"].min()`.
3. Use `shock_type="additive"` to build a tornado-style table: ±1 deg C for temp, ±3 days for stocks, ±50 kb/d for demand, ±5 $/t for freight and ±5 $/bbl for brent. How does its ranking compare with the 10% tornado?
4. Build `summer = test[test["temp"] > 12]` and compare the stocks elasticity on `summer`, `winter` and all of `test` for both fits. Which fit's answer depends on the season, and why?
5. Shift demand in the winter rows by +50 kb/d and temp by -2 deg C together, then by each alone. Is the joint move the sum of the 2 single moves on each fit? What does the difference tell you about the one-at-a-time assumption?
6. Pass `baseline=test[test["hub"] == "usgc"]` to a linear tornado on all of `test` and catch the warning. Which rows were shocked? Compare `metadata["baseline_mean"]` and `n_samples_used` with a run that passes the same rows as `data`.
