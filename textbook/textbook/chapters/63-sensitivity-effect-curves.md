# Chapter 136: Effect curves: partial dependence, ICE and ALE

Permutation importance in Chapter 134 (Sensitivity analysis: how a fitted model responds to its inputs) told you that demand and stocks drive the gasoil crack. It didn't tell you how.

Does the crack climb steadily as stocks fall, or does it jump once the tanks get tight? And does it move the same way in July as in January?

An effect curve answers that. You pick one input, sweep it across its range, and watch the prediction. If you trade on the model, read the curve as "what this model expects the crack to do as this input moves", and keep in mind it's a statement about the model.

There are 3 curves in `py_sensitivity`, and they disagree on this data for a reason you can see.

Partial dependence (PDP) averages over every week. Individual conditional expectation (ICE) keeps one curve per week. Accumulated local effects (ALE) only compares weeks that look alike.

If you build the model, the chapter runs all 3 on a boosted fit, shows why PDP misreads the temp/demand pair, uses ICE to find the cold-weather interaction, and covers the 3 settings that change the answer: `grid_resolution`, `n_bins` and the ICE `sample_size`.

## Learning Objectives

- Compute PDP, ICE and ALE curves with `method="pdp"`, `"ice"` and `"ale"`, and read the `curves` frame (`feature_value`, `effect`, `observation_id`, `n_samples`)
- Explain why PDP averages over rows that never occur when inputs are correlated, using the temp/demand pair
- Use ICE spread (`importance_std` and the span of each curve) to find heterogeneity, and tie it to the cold-weather interaction
- Choose `grid_resolution`, `n_bins` and the ICE `sample_size`, and check bins with `sensitivity_caveats`
- Read `direction` and centred effects, and draw a curve with `curve_line`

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

Every curve in this chapter is read on the 108 held-out rows in `test`. Every PDP and ICE call passes `perturb="baked"`.

Those 2 methods default to `"raw"`, and on a plain formula workflow the library runs that as `"baked"`; Chapter 134 explains the switch. ALE already defaults to `"baked"`, so its calls leave the argument out.

## PDP: hold everything else at its observed values

Partial dependence asks a simple question. If every week in `test` had stocks at 30 days of cover, and everything else stayed as observed, what would the model predict on average? Repeat that for a grid of stock levels and you have a curve.

In symbols, for a feature $x_S$ and the other columns $x_C$:

$$
\hat f_S(x) = \frac{1}{n}\sum_{i=1}^{n} \hat f\left(x, x_{C,i}\right)
$$

The library then subtracts the mean of the curve, so `effect` reads as "$/bbl above or below this curve's own average". Here it is on the boosted fit, for stocks and temp, at 6 grid points:

```python
pd.set_option("display.width", 120)
pdp = gbm_fit.sensitivity(test, method="pdp", variables=["stocks", "temp"],
                          grid_resolution=6, perturb="baked")
print(pdp)
print(pdp.scores[["feature", "importance", "direction", "n_samples_used"]].round(3))
print(pdp.curves[["feature", "feature_value", "effect", "observation_id"]].round(3))
```

```text
SensitivityResult(method='pdp', perturb='baked', features=2, curve_rows=12)
  feature  importance direction  n_samples_used
0  stocks       2.017         -             108
1    temp       1.087     mixed             108
   feature  feature_value  effect  observation_id
0   stocks         23.187   4.825              -1
1   stocks         29.923   1.225              -1
2   stocks         31.815  -0.145              -1
3   stocks         34.140  -1.374              -1
4   stocks         36.710  -1.639              -1
5   stocks         44.861  -2.892              -1
6     temp         -0.753   1.185              -1
7     temp          3.227   1.195              -1
8     temp          5.536   0.880              -1
9     temp          8.675  -0.974              -1
10    temp         13.163  -1.113              -1
11    temp         17.910  -1.173              -1
```

Read the stocks curve from the top. Going from 23.2 to 29.9 days of cover takes 3.6 $/bbl off the crack, 0.54 a day.

The next 15 days of cover take off 4.1 more, 0.28 a day. The model has learned that tightness bites hardest at the bottom of the range, which is what the generator's premium does.

`observation_id` is -1 on every row. That's the marker for an averaged curve; ICE rows carry a real row number. The `importance` column is the mean absolute centred effect, so stocks scores 2.017 because its curve sits on average 2.02 $/bbl away from its own mean.

`direction` is `'-'` when every step down the grid lowers the effect, `'+'` when every step raises it, and `'mixed'` otherwise. The check is strict: one small wiggle makes a curve `'mixed'`.

The linear fit gives straight lines, as it must:

```python
pdp_lin = lin_fit.sensitivity(test, method="pdp", variables=["stocks", "temp"],
                              grid_resolution=6, perturb="baked")
print(pdp_lin.scores[["feature", "importance", "direction"]].round(3))
print(pdp_lin.curves.groupby("feature")["effect"].agg(["min", "max"]).round(3))
```

```text
  feature  importance direction
0  stocks       2.035         -
1    temp       0.840         -
          min    max
feature
stocks  -4.53  4.066
temp    -1.58  1.384
```

The boosted curves (orange) bend where the linear ones (blue) stay straight. Look at the step in the temp curve between 5.5 and 8.7 deg C.

![PDP curves for stocks (left) and temp (right) at 6 grid points: the linear fit in blue is a straight line, the boosted fit in orange bends at tight stocks and drops in a step between 5.5 and 8.7 deg C.](../images/ch63_pdp_linear_vs_boosted.png)

Both are straight lines in the feature value: a slope times the grid. The grid runs from the minimum to the maximum in quantile-spaced steps, so the ends aren't symmetric around zero. The boosted stocks curve runs from 4.83 to -2.89, steeper at the tight end. That asymmetry is the first sign of something a straight line can't hold.

> **Note:** The temp curve falls by about 2.4 $/bbl on the boosted fit, from 1.19 to -1.17. The generator gives temp no term of its own. Part of that fall is real, through the cold-and-tight premium. The rest is credit the model hands to temp because temp and demand move together. The curve describes the fitted model; it can differ from the process that made the data.

## ICE: one curve per week

A PDP is an average, and an average can hide 2 very different groups. ICE drops the averaging. Each row in `test` gets its own curve: hold that week's other inputs fixed, sweep stocks, record the prediction.

Pass `sample_size=len(test)` so every row is traced. With that, `observation_id` is the row's position in `test`, and you can join the curves back to the weather:

```python
ice = gbm_fit.sensitivity(test, method="ice", variables=["stocks"],
                          sample_size=len(test), grid_resolution=10, perturb="baked")
print(ice)
print(ice.scores[["feature", "importance", "importance_std", "direction"]].round(3))

span = ice.curves.groupby("observation_id")["effect"].agg(lambda e: e.max() - e.min())
tt = test.reset_index(drop=True)
cold = (tt["temp"] < 5).to_numpy()
print(int(cold.sum()), round(span[cold].mean(), 3), round(span[~cold].mean(), 3))
print(round(np.corrcoef(span, tt["temp"])[0, 1], 3))
```

```text
SensitivityResult(method='ice', perturb='baked', features=1, curve_rows=1080)
  feature  importance  importance_std direction
0  stocks       1.662           0.846      <NA>
40 11.242 5.644
-0.913
```

That's the finding of the chapter in 3 numbers. In the 40 test weeks colder than 5 deg C, moving stocks across the grid swings the crack by 11.2 $/bbl.

In the other 68 weeks it swings by 5.6. And the size of the swing tracks temperature closely (r = -0.913).

![Left: ICE curves for stocks on the boosted fit, one per test week; the 40 weeks colder than 5 deg C (blue) fall about twice as steeply as the other 68 (orange). Right: each week's swing across the stocks grid against its air temperature, with r = -0.913.](../images/ch63_ice_cold_vs_warm.png)

The PDP showed you one curve, the average of these 108. It couldn't tell you that the cold-week curves are twice as steep as the warm-week ones.

`importance_std` puts a number on that spread. At each grid point the library takes the standard deviation of the 108 centred effects, then averages over the grid. On the linear fit it's zero to machine precision, because a model with no interactions gives every week the same curve:

```python
ice_lin = lin_fit.sensitivity(test, method="ice", variables=["stocks"],
                              sample_size=len(test), grid_resolution=10, perturb="baked")
span_lin = ice_lin.curves.groupby("observation_id")["effect"].agg(lambda e: e.max() - e.min())
print(round(ice_lin.scores["importance"].iloc[0], 3),
      round(ice_lin.scores["importance_std"].iloc[0], 6))
print([float(v) for v in span_lin.round(3).unique()])
```

```text
1.697 0.0
[8.597]
```

Every one of the 108 linear curves spans exactly 8.597 $/bbl. The linear model can't see the cold-weather premium, so it splits the difference: steeper than the boosted fit's warm weeks, much flatter than its cold ones.

> **Tip:** ICE `direction` is always missing (`<NA>`). Each row has its own shape, so the library doesn't summarise them with one label. Read the spread instead.

Because the data are synthetic, you can check the boosted curves against the truth. On the same grid, the generator's swing for a week is the straight part, 0.20 per day of cover, plus the premium, which only grows below 34 days and below 12 deg C:

```python
lo, hi = ice.curves["feature_value"].min(), ice.curves["feature_value"].max()
true_span = 0.20 * (hi - lo) + 0.08 * max(34 - lo, 0) * np.clip(12 - tt["temp"], 0, None)
print(round(np.corrcoef(span, true_span)[0, 1], 3),
      round(true_span[cold].mean(), 3), round(true_span[~cold].mean(), 3))
coldest, warmest = tt["temp"].idxmin(), tt["temp"].idxmax()
print(tt.loc[[coldest, warmest], ["hub", "week", "temp", "stocks"]].round(2))
print(span[[coldest, warmest]].round(3).tolist())
```

```text
0.931 12.147 6.258
     hub       week   temp  stocks
89  usgc 2024-12-09  -0.75   27.81
36   med 2024-08-12  17.91   35.77
[11.022, 3.872]
```

Each dot is one test week. The cold weeks (blue) sit near 11 $/bbl on both axes, and the warm weeks (orange) sit below the dashed line.

![Scatter of the generator's swing across the stocks grid against the boosted fit's swing, one dot per test week; cold weeks (blue, 40) cluster near 11 to 12 and warm weeks (orange, 68) between 3 and 10, with correlation 0.931 and most dots below the equality line.](../images/ch63_ice_span_vs_truth.png)

The model's swings correlate 0.931 with the generator's. Both double from warm to cold.

The model undershoots both groups by roughly 8 per cent (11.2 against 12.1, 5.6 against 6.3), which fits a boosted fit with 252 training rows that has only seen a few cold, tight weeks. The coldest week in the test window, usgc on 9 December 2024, has a stocks curve 2.8 times as steep as the warmest.

## When PDP misleads: correlated inputs

Now run the same PDP on demand. At 6 grid points its top point is 678 kb/d (you'll see the curve in the next section), so the PDP sets demand to 678 kb/d in all 108 test rows, including the 28 weeks warmer than 12 deg C.

In this market, 678 kb/d only happens in cold weather. Count how often the model saw that combination in training:

```python
high = train[train["demand"] > 590]
print(len(high), int((high["temp"] > 12).sum()), round(high["temp"].max(), 2))
print(int((test["temp"] > 12).sum()))
```

```text
25 0 4.57
28
```

Zero. The 25 training weeks with demand above 590 were all colder than 4.6 deg C. A PDP point at high demand averages the model's predictions over warm weeks it never saw, and a boosted tree answers those with whatever leaf it happens to fall into.

`sensitivity_caveats` knows this pattern. It flags the pair for PDP and ICE and stays quiet for ALE:

```python
from py_sensitivity import sensitivity_caveats

for m in ["pdp", "ice", "ale"]:
    print(m, [c["code"] for c in sensitivity_caveats(m, test, target="crack")])
print(sensitivity_caveats("pdp", test, target="crack")[0]["message"])
```

```text
pdp ['correlated_features']
ice ['correlated_features']
ale []
Highly correlated features: temp~demand (0.97). PDP/ICE vary one feature with the others fixed, which creates combinations that never occur in the data; prefer ALE.
```

The caveats aren't attached to the result. You call the function yourself, on the same rows you pass to `sensitivity`. The correlation scan only covers the columns you list in `features=`, or every numeric column except `target` when you list none.

## ALE: local differences that stay on the data

ALE (Apley and Zhu) avoids the empty corner by never moving a row far. It cuts the feature into quantile bins. Within each bin it takes only the rows that fell there, moves each one from the bin's lower edge to its upper edge, and records the mean change in prediction.

Then it adds those changes up from left to right.

For bin $k$ with edges $z_{k-1}$ and $z_k$ and the $n_k$ rows inside it:

$$
\hat g_S(z_K) = \sum_{k=1}^{K} \frac{1}{n_k} \sum_{i \in k} \left[ \hat f(z_k, x_{C,i}) - \hat f(z_{k-1}, x_{C,i}) \right]
$$

The library then centres the curve so its row-weighted mean is zero. With 6 bins on `test`, a week at 618 kb/d falls in the top bin and is only moved between that bin's edges, 583 and 678 kb/d, keeping its own cold temperature. The model is never asked about a warm, high-demand week.

Here are PDP and ALE side by side on the boosted fit, at 6 points each:

```python
ale = gbm_fit.sensitivity(test, method="ale", variables=["demand", "stocks"], n_bins=6)
pdp6 = gbm_fit.sensitivity(test, method="pdp", variables=["demand", "stocks"],
                           grid_resolution=6, perturb="baked")
for f in ["demand", "stocks"]:
    p, a = pdp6.curves[pdp6.curves["feature"] == f], ale.curves[ale.curves["feature"] == f]
    print(f, "pdp", p["feature_value"].round(1).tolist(), p["effect"].round(2).tolist())
    print(f, "ale", a["feature_value"].round(1).tolist(), a["effect"].round(2).tolist())
print(ale.curves.groupby("feature")["n_samples"].apply(list).to_dict())
print(pd.concat([pdp6.scores.assign(m="pdp"), ale.scores.assign(m="ale")])
      [["m", "feature", "importance", "direction"]].round(3).to_string(index=False))
```

```text
demand pdp [276.4, 407.0, 471.1, 533.9, 572.5, 677.8] [-3.8, -1.43, -0.68, 1.43, 1.96, 2.51]
demand ale [333.3, 418.6, 479.4, 530.7, 566.2, 630.3] [-2.85, -1.49, -0.64, 0.86, 1.77, 2.36]
stocks pdp [23.2, 29.9, 31.8, 34.1, 36.7, 44.9] [4.83, 1.23, -0.14, -1.37, -1.64, -2.89]
stocks ale [26.1, 30.1, 32.3, 34.1, 36.1, 41.0] [3.42, 0.81, 0.13, -0.7, -1.44, -2.22]
{'demand': [18, 18, 18, 18, 18, 18], 'stocks': [18, 18, 18, 18, 18, 18]}
  m feature  importance direction
pdp  stocks       2.017         -
pdp  demand       1.967         +
ale  demand       1.663         +
ale  stocks       1.451         -
```

The PDP demand curve rises 6.3 $/bbl end to end; the ALE curve rises 5.2. The PDP stocks curve drops 7.7; the ALE curve drops 5.6. On both features PDP reads a bigger effect, because its extreme grid points ask the model about weeks that don't exist.

Both ALE curves are monotone, so `direction` is `'+'` for demand and `'-'` for stocks. With only 18 rows per bin, don't read the small steps between neighbouring points.

The grids differ too. PDP grid points are quantiles of the column from its minimum to its maximum, so they reach the extremes. ALE points are bin centres, and the bins are quantiles, so each one holds 18 rows (`n_samples`) and the points bunch where the data are dense (530.7 and 566.2 kb/d sit close together).

The accumulated effect is known at the bin edges. The value plotted at each centre is the mean of the values at that bin's two edges, the convention used by the R package `ALEPlot`, and the curve is then centred with the row counts as weights.

> **Coming from R?** These are the same ideas as `pdp::partial()` and `iml::FeatureEffect$new(method = "ale")`. In `py_sensitivity` all 3 run through one dispatcher and return the same `curves` frame, so the comparison above is a filter and a print.

![Partial dependence (orange, 6 grid points) and accumulated local effects (blue, 6 bins) for demand and stocks on the boosted fit, redrawn from the library's curves frame. A dashed line marks demand above 590 kb/d, where every training week was cold. The PDP reaches further at both ends than ALE.](../images/ch63_pdp_vs_ale.png)

## Bins, grids and samples

3 settings decide what the curves look like, and all 3 move the `importance` number. That matters if you compare importances across runs.

`grid_resolution` sets the number of PDP and ICE points (default 50 for PDP, 30 for ICE). `n_bins` sets the number of ALE bins (default 20). For ICE, `sample_size` caps the number of rows traced (default 50). Here's what each does on the boosted fit:

```python
for g in [6, 10, 20, 50]:
    r = gbm_fit.sensitivity(test, method="pdp", variables=["stocks", "demand", "temp"],
                            grid_resolution=g, perturb="baked")
    print("pdp grid", g, r.scores.set_index("feature")["importance"].round(3).to_dict())
for b in [6, 10, 20]:
    r = gbm_fit.sensitivity(test, method="ale", variables=["stocks", "demand", "temp"], n_bins=b)
    print("ale bins", b, r.scores.set_index("feature")["importance"].round(3).to_dict(),
          "rows/bin", sorted(set(r.curves["n_samples"])))
```

```text
pdp grid 6 {'stocks': 2.017, 'demand': 1.967, 'temp': 1.087}
pdp grid 10 {'demand': 1.8, 'stocks': 1.662, 'temp': 0.966}
pdp grid 20 {'demand': 1.618, 'stocks': 1.383, 'temp': 0.955}
pdp grid 50 {'demand': 1.61, 'stocks': 1.422, 'temp': 0.961}
ale bins 6 {'demand': 1.663, 'stocks': 1.451, 'temp': 0.868} rows/bin [18]
ale bins 10 {'demand': 1.511, 'stocks': 1.466, 'temp': 0.914} rows/bin [10, 11]
ale bins 20 {'demand': 1.46, 'stocks': 1.298, 'temp': 1.023} rows/bin [5, 6]
```

PDP stocks importance falls from 2.017 at 6 points to 1.383 at 20, and stocks drops below demand from 10 points on. The model didn't change; only the grid did.

The importance is a plain mean over grid points. With 6 points the 2 end points, where the curve sits furthest from its mean, carry a third of the weight; with 50 points they carry 4 per cent.

Compare importances only at the same `grid_resolution`.

![How the importance number depends on the setting you chose. Left: PDP importance against grid_resolution; stocks falls below demand from 10 points on. Right: ALE importance against n_bins; temp rises and demand and stocks fall as bins shrink. The model is the same in every case.](../images/ch63_importance_vs_settings.png)

ALE is steadier, but at 20 bins each bin holds 5 or 6 rows, and each local difference is the mean of 5 predictions. `sensitivity_caveats` warns about that when you pass the bin count:

```python
print(sensitivity_caveats("ale", test, target="crack", n_bins=20))
print(sensitivity_caveats("ale", test, target="crack", n_bins=6))
```

```text
[{'code': 'sparse_ale_bins', 'message': '108 rows over 20 bins is ~5.4 rows per bin; reduce n_bins (aim for >= 10 per bin).'}]
[]
```

With 108 rows, 6 to 10 bins keeps every bin at 10 rows or more. The rule of thumb in the message (10 rows a bin) is the library's default threshold, `min_rows_per_bin=10`.

The ICE default needs the most care. With `sample_size` left at 50, the library traces 50 of the 108 rows (seeded by `random_state=42`). Each curve keeps its row's position in `test` as `observation_id`, and the grid is built from all 108 rows, so only the number of curves changes:

```python
ice50 = gbm_fit.sensitivity(test, method="ice", variables=["stocks"], perturb="baked")
print(ice50.metadata["sample_size"], ice50.metadata["n_observations"],
      ice50.curves["observation_id"].nunique(), ice50.curves["feature_value"].nunique())
print(ice50.metadata["n_observations_total"], int(ice50.curves["observation_id"].max()))
print(round(ice50.curves["feature_value"].min(), 2), round(ice50.curves["feature_value"].max(), 2))
print(ice50.scores[["importance", "importance_std"]].round(3))
```

```text
50 50 50 30
108 106
23.19 44.86
   importance  importance_std
0       1.432           0.794
```

The grid is the full one, from 23.2 to 44.9 days of cover, whatever the sample. The importance still moves, from 1.662 on all 108 weeks to 1.432 on the 50 traced, because the average now rests on fewer curves.

With 108 rows there's no reason to sample. Pass `sample_size=len(data)` whenever the data fit in memory; the ids then run over every row.

> **Note:** Every engine sweeps the same PDP grid: quantile-spaced points from the column's minimum to its maximum. The sklearn path is handed that grid, so a boosted fit and a statsmodels fit sweep identical values. Here is the statsmodels linear fit on the same 6 points:

```python
sm_fit = (workflow().add_formula(formula)
          .add_model(linear_reg().set_engine("statsmodels")).fit(train))
sm_pdp = sm_fit.sensitivity(test, method="pdp", variables=["stocks"],
                            grid_resolution=6, perturb="baked")
print(sm_pdp.curves["feature_value"].round(2).tolist(), round(sm_pdp.scores["importance"].iloc[0], 3))
```

```text
[23.19, 29.92, 31.82, 34.14, 36.71, 44.86] 2.035
```

The values equal the boosted fit's grid, and the importance (2.035) equals the sklearn linear fit's.

## Plotting curves

`curve_line` draws any of these results as a plotly figure. For PDP and ALE it draws one line with markers. For ICE it draws up to `max_ice_curves` thin lines plus a bold average:

```python
from py_sensitivity import curve_line

fig_ice = curve_line(ice, feature="stocks", max_ice_curves=50)
fig_ale = curve_line(ale, feature="demand")
print(type(fig_ice).__name__, len(fig_ice.data), fig_ice.layout.title.text)
print(len(fig_ale.data), fig_ale.layout.title.text)
print(len(curve_line(ice, feature="stocks", max_ice_curves=len(test)).data))
print(len(ice.plot().data))
```

```text
Figure 51 ICE curve: stocks
1 ALE curve: demand
109
51
```

50 week lines plus the average makes 51 traces. `max_ice_curves` keeps the first IDs in order, so with the default you see the first 50 rows of `test`. Raise it to `len(test)` to draw all 108. `ice.plot()` picks `curve_line` for an ICE result and draws the same 51 traces.

To see the cold-weather split, colour the lines yourself. The `curves` frame plus `tt["temp"]` is everything you need; `curve_line` doesn't take a colour column.

## One call for any plot, and the 2-D heatmap

`curve_line` isn't the only drawing helper in `py_sensitivity`. `plot_sensitivity` is the dispatcher behind `result.plot()`: it reads `result.method` and calls the matching helper. PFI and elasticity go to `importance_bar`, PDP, ICE, ALE and OAT to `curve_line`, tornado to `tornado_chart`, Morris to `morris_ee_scatter` and the 2-D methods to `heatmap_2d`.

Pass `plot_type=` to override the choice, and any other keyword goes through to that helper. Here it is on a PFI result and on the ALE result from earlier:

```python
from py_sensitivity import plot_sensitivity

pfi = gbm_fit.sensitivity(test, method="pfi", target="crack", n_repeats=5)
for res in (pfi, ale):
    fig = plot_sensitivity(res)
    print(res.method, type(fig.data[0]).__name__, fig.layout.title.text)

fig_stocks = plot_sensitivity(ale, plot_type="curve_line", feature="stocks")
print(fig_stocks.layout.title.text)
try:
    plot_sensitivity(ale, plot_type="pie")
except ValueError as err:
    print(err)
```

```text
pfi Bar Feature importance (pfi)
ale Scatter ALE curve: demand
ALE curve: stocks
Unknown plot_type='pie'. Use 'importance_bar', 'curve_line', 'heatmap', 'tornado_chart', or 'morris_ee_scatter'.
```

The PFI result draws a bar trace and the ALE result a line, each with a title that names the method. `feature="stocks"` went through to `curve_line` and chose the stocks curve instead of the top-ranked demand curve. An unknown `plot_type` raises a `ValueError` that lists the 5 valid names.

The figures are plotly objects, so the images below are drawn with matplotlib from each figure's own trace data. The numbers are the ones the helpers draw.

![Two panels: a permutation importance bar chart with stocks and demand far above the other three inputs, and an ALE curve for demand that rises from about -2.9 to +2.4 dollars per barrel](../images/ch63_plot_sensitivity_dispatch.png)

Stocks and demand lead the importance bars, and the demand curve climbs across the whole range.

`heatmap_2d` draws a `pdp_2d` or `ale_2d` result as a colour grid. Chapter 139 builds those results. Here is one pair on the boosted fit, with `feature=None` so the helper takes the top-ranked pair:

```python
from py_sensitivity import heatmap_2d

pdp2 = gbm_fit.sensitivity(test, method="pdp_2d", pairs=[("stocks", "temp")], grid_resolution=8)
heat = heatmap_2d(pdp2)
z = heat.data[0]
print(type(z).__name__, heat.layout.title.text)
print(heat.layout.xaxis.title.text, heat.layout.yaxis.title.text, z.z.shape)
print(heat.layout.height, heatmap_2d(pdp2, title="Stocks by temp", height=300).layout.height)
try:
    heatmap_2d(ale)
except ValueError as err:
    print(err)
print(plot_sensitivity(pdp2).layout.title.text)
grid = pd.DataFrame(z.z, index=np.round(z.y, 1), columns=np.round(z.x, 1))
print(grid.iloc[[0, -1], [0, -1]].round(2))
```

```text
Heatmap PDP_2D surface: stocks:temp
stocks temp (8, 8)
450 300
heatmap needs a 2-D curves frame with feature_value_2 (use method='pdp_2d' or 'ale_2d').
PDP_2D surface: stocks:temp
       23.2  44.9
-0.8   0.94 -0.31
 17.9 -1.10  0.38
```

The trace is a plotly `Heatmap` with an 8 by 8 grid, titled from the method and the pair. `x` is the first input and `y` the second. `height` defaults to 450 and `title` replaces the default. A result with no `feature_value_2` column, like the 1-D ALE result, raises a `ValueError` that names the two methods that work. `plot_sensitivity` sends a `pdp_2d` result to the same helper.

The corner table reads the surface. With tight stocks (23.2 days) and the coldest weeks (-0.8 deg C) the effect is +0.94 $/bbl. With the same stocks and the warmest weeks (17.9 deg C) it is -1.10.

![Heatmap of the PDP surface for stocks against temp: tight stocks and cold weather are blue, tight stocks and warm weather are red, and loose stocks sit near zero](../images/ch63_heatmap_stocks_temp.png)

The colour flips with temperature on the left side of the grid and stays within 0.4 of zero where stocks are loose. That is the cold-weather premium from the generator, found by the model.

One more helper sits next to these in `py_visualize`. `chart_fact_sheet` turns the `outputs` frame from `extract_outputs()` into a few statistics and a one-sentence alt text, with no plotting library involved. Here it reads the boosted fit's training residuals:

```python
from py_visualize import chart_fact_sheet

outputs, _, _ = gbm_fit.extract_outputs()
sheet = chart_fact_sheet("residuals", outputs)
print(sheet["n"], round(sheet["std"], 3), round(sheet["acf_lag1"], 3), round(sheet["durbin_watson"], 3))
print(sheet["alt_text"])
try:
    chart_fact_sheet("scatter", outputs)
except ValueError as err:
    print(err)
```

```text
252 0.766 0.414 1.169
residuals of 252 residuals: mean -0.00063, std 0.766, range -2.36 to 2.05; positive lag-1 autocorrelation of 0.41.
No fact sheet for plot_type 'scatter'. Supported: ['residuals', 'acf', 'pacf', 'diagnostics', 'forecast']
```

`split` defaults to `"train"`, and `split=None` uses every row. This frame holds only training rows, because the fit was never evaluated on `test`. A lag-1 autocorrelation of 0.414 and a Durbin-Watson of 1.169 say the residuals still carry serial structure, which is plausible with 3 hubs stacked in one frame. The supported `plot_type` values are `residuals`, `acf`, `pacf`, `diagnostics` and `forecast`.

## Summary

- PDP sweeps one input and averages the prediction over every row. It's easy to read, and it misleads when the input is tied to another one: on this data it asks the model about warm weeks at 678 kb/d, a combination with 0 training rows.
- ICE keeps one curve per row. The spread of those curves (`importance_std`, or the span per `observation_id`) finds interactions. Here cold weeks swing 11.2 $/bbl across the stocks grid and warm weeks 5.6.
- ALE compares each row only with itself a small step away, inside quantile bins. It gives smaller, more believable effects for demand and stocks, and `sensitivity_caveats` doesn't flag it for correlation.
- `importance` from these methods is the mean absolute value of the centred average curve (for ICE, the average of the row-centred curves), and it moves with `grid_resolution`, `n_bins` and the ICE `sample_size`. Compare it only between runs with the same settings.
- The curves describe the fitted model. Temp's curve falls by about 2.4 $/bbl on the boosted fit even though the generator gives it no term of its own.

Chapter 137 (Shocks, tornadoes and elasticities) reads single points off these curves as shocks. Chapter 139 (Finding interactions: 2-D PDP, 2-D ALE and the H-statistic) puts stocks and temp on one surface.

For a per-prediction view of the same question, the SHAP dependence plot in Chapter 58 (Explaining Models and Predictions) is the closest relative. Chapter 119 (Refusals, extrapolation and what an optimum means) covers what happens when a search leaves the training range, the same trap the PDP fell into here.

## Exercises

1. Run PDP and ALE for temp on the boosted fit at `grid_resolution=6` and `n_bins=6`. How far does each curve fall, end to end? Which part of that fall comes from the generator's premium, and which from demand?
2. Repeat the ICE stocks example on `lin_fit` and on `gbm_fit` with `grid_resolution=30`. Does the cold versus warm span ratio change? Does `importance_std` change more than `importance`?
3. Build ICE curves for demand instead of stocks. Do the spans also split by temperature? Use the generator formula to explain what you see.
4. Run `sensitivity_caveats("pdp", test, features=["stocks", "freight"], target="crack")`. Why is the list empty, and what does that tell you about passing `features=`?
5. Draw the stocks ICE figure with `max_ice_curves=len(test)`, then build your own plotly figure from `ice.curves` with the 40 cold weeks in one colour and the rest in another.
6. Fit the boosted model on the nwe hub only and compare its stocks PDP and ALE with the pooled fit. Which curve changes more when you remove 2 hubs' worth of rows?
