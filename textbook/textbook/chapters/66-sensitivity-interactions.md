# Chapter 139: Finding interactions: 2-D PDP, 2-D ALE and the H-statistic

The gasoil desk has a rule of thumb: cold weather hurts more when stocks are tight. A cold snap with full tanks is a shrug. The same cold snap with 26 days of cover sends the crack up.

That's a claim about 2 inputs acting together, and the curves in Chapter 136 (Effect curves: partial dependence, ICE and ALE) can't show it. They move one input at a time. The Morris `sigma` in Chapter 138 (Screening every input with Morris elementary effects) can hint at it, but it can't say which partner is involved.

This chapter moves 2 at once. If you act on the model, here's the short version: the boosted fit has learned the cold-and-tight premium, but only about 40% of it, and one of the 3 tools in this chapter can't tell that premium apart from 2 inputs that have nothing to do with each other.

If you build the model, the chapter runs `method="pdp_2d"` and `method="ale_2d"` on both fits, computes Friedman's H with `h_statistic`, and uses freight and Brent, a pair the generator never lets interact, as the floor every score has to clear.

## Learning Objectives

- Run `pdp_2d` and `ale_2d` with `pairs=` and read the `feature_value` / `feature_value_2` grid in the `curves` frame
- Explain how `pdp_2d` and `ale_2d` both leave the main effects out, and why `ale_2d` also stays on the data
- Call `h_statistic` directly or as `method="h_statistic"`, and read `h_squared`, `h_stat` and `interaction_variance`
- Turn H back into $/bbl so a small ratio on a big surface isn't mistaken for a small effect
- Use a known null pair as a floor before trusting any interaction score
- Scan every pair with `pairs=None` and know what it costs

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes a real hub or a real market.

A gasoil crack spread ($/bbl) is modelled weekly at 3 hubs over 120 weeks, from air temperature (deg C), gasoil demand (kb/d), distillate stocks (days of cover), tanker freight ($/t) and Brent ($/bbl). Temp and demand move almost in lockstep (r = -0.974).

The generator adds `0.08 * (34 - stocks)+ * (12 - temp)+` to the crack. Below 34 days of cover and below 12 deg C, the 2 shortfalls multiply.

Temp has no term of its own. Freight and Brent each add a small straight line and never meet anything else.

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

Every result below is read on the 108 held-out rows in `test`. Both 2-D methods default to `perturb="baked"`, so none of the calls in this chapter trigger the raw-to-baked warning Chapter 134 (Sensitivity analysis: how a fitted model responds to its inputs) describes.

## A check you can run by hand

Before any library method, ask the desk's question directly. Set every test week to tight stocks (26 days) and then to comfortable stocks (36 days), and see how far the average prediction moves. Do it once at 2 deg C and once at 14 deg C.

If the 2 inputs don't interact, the stock effect is the same in both weathers. The gap between them is the interaction, in $/bbl.

```python
def corner_mean(fit, stocks, temp):
    rows = test.copy()
    rows["stocks"], rows["temp"] = stocks, temp
    return fit.predict(rows)[".pred"].mean()

for name, fit in [("linear", lin_fit), ("boosted", gbm_fit)]:
    cold = corner_mean(fit, 26, 2) - corner_mean(fit, 36, 2)
    warm = corner_mean(fit, 26, 14) - corner_mean(fit, 36, 14)
    print(f"{name:8s} tight minus full: cold {cold:6.3f}  warm {warm:6.3f}  gap {cold - warm:6.3f}")
```

```text
linear   tight minus full: cold  3.966  warm  3.966  gap  0.000
boosted  tight minus full: cold  7.540  warm  4.921  gap  2.619
```

The linear fit gives the same 3.97 $/bbl in both weathers. It has one slope for stocks, so it can't do anything else.

The boosted fit says tight stocks are worth 7.5 $/bbl in the cold and 4.9 in the warm. That 2.6 gap is the premium as the model sees it.

The generator's own gap at those corners is 6.4 (`0.08 * 8 * 10` at 2 deg C, and 0 at 14 deg C, where the premium is switched off). So the boosted fit has the right sign and about 40% of the size. With 252 training rows and few cold, tight weeks among them, that's what it could learn.

![Bars of the crack lift from tight stocks (26 against 36 days of cover) at 2 deg C and 14 deg C. The linear fit gives 3.97 in both weathers; the boosted fit gives 7.54 in the cold and 4.92 in the warm.](../images/ch66_hand_check_corners.png)

The linear bars match. The boosted bars differ, and that difference is the learned interaction.

> **Note:** Hand checks like this one put every row at the same corner. The corners exist in the data (6 test weeks are below 4 deg C with stocks under 28 days), but a check at a corner the data never visit would only tell you what the trees do off the map. Chapter 119 (Refusals, extrapolation and what an optimum means) covers that trap.

The rest of the chapter turns this 4-number check into a full surface, and asks which summary of that surface you can trust.

## The joint partial dependence surface

Partial dependence in 2 dimensions is the 1-D version with a second loop. Pick a grid for stocks and a grid for temp. For each pair of grid values, set every row to that pair, predict, and average:

$$\mathrm{PD}_{12}(a, b) = \frac{1}{n} \sum_{i=1}^{n} \hat f(x_1 = a, x_2 = b, x_{C,i})$$

`pdp_2d` builds each grid from evenly spaced percentiles of the column, 20 points by default (`grid_resolution=20`), and takes every combination. The library then subtracts each feature's own 1-D partial dependence (computed on the same grids) and centres the result, so the surface holds the interaction only. `importance` is the mean absolute value of that surface.

Pass the pairs you care about as a list of tuples:

```python
pd.set_option("display.width", 100)
pairs = [("stocks", "temp"), ("freight", "brent")]
pdp_lin = lin_fit.sensitivity(test, method="pdp_2d", pairs=pairs)
pdp_gbm = gbm_fit.sensitivity(test, method="pdp_2d", pairs=pairs)
cols = ["feature", "importance", "importance_std", "n_samples_used"]
print(pdp_lin.perturb, pdp_lin.metadata["grid_resolution"])
print(pdp_lin.scores[cols].round(3))
print(pdp_gbm.scores[cols].round(3))
```

```text
baked 20
         feature  importance  importance_std  n_samples_used
0  freight:brent         0.0             0.0             108
1    stocks:temp         0.0             0.0             108
         feature  importance  importance_std  n_samples_used
0    stocks:temp       0.361           0.415             108
1  freight:brent       0.138           0.152             108
```

The linear fit scores exactly 0 for both pairs. With the main effects removed, a model that adds a stocks term to a temp term has nothing left. The boosted fit scores 0.361 for stocks:temp and 0.138 for freight:brent. `importance_std` is the standard deviation of the surface cells (no resampling is involved).

Had the surface kept both main effects, a linear fit with no interaction would score 1.626 here. Removing them makes the score an interaction score.

The `curves` frame holds the surface, one row per grid cell:

```python
surf = pdp_gbm.curves[pdp_gbm.curves["feature"] == "stocks:temp"]
print(len(surf))
print(surf[["feature_1", "feature_value", "feature_2", "feature_value_2", "effect"]]
      .head(3).round(3))
print(pdp_gbm.scores.set_index("feature")["empty_cell_share"].round(3).to_dict())
```

```text
400
  feature_1  feature_value feature_2  feature_value_2  effect
0    stocks         23.187      temp           -0.753   0.929
1    stocks         23.187      temp            1.206   0.924
2    stocks         23.187      temp            2.590   0.927
{'stocks:temp': 0.768, 'freight:brent': 0.748}
```

400 rows: 20 stock levels times 20 temperatures. `feature_value` belongs to the first name in the pair and `feature_value_2` to the second. `n_samples` counts the test weeks whose nearest grid cell this is, and `empty_cell_share` is the share of cells with none. A joint PDP is defined for every cell, so empty cells keep their value, but they tell you where the model is being asked about weeks that don't exist: 77% of the stocks:temp cells here.

The surface has had its 1-D curves taken out, so row means and column means should explain little of it. Check by taking the row means and column means of the grid, adding them, and looking at what's left:

```python
def split_surface(result, pair):
    grid = (result.curves[result.curves["feature"] == pair]
            .pivot(index="feature_value", columns="feature_value_2", values="effect"))
    z = grid.to_numpy()
    additive = z.mean(axis=1, keepdims=True) + z.mean(axis=0, keepdims=True) - z.mean()
    return np.std(z), np.std(z - additive)

for name, res in [("linear", pdp_lin), ("boosted", pdp_gbm)]:
    for pair in ["stocks:temp", "freight:brent"]:
        total, leftover = split_surface(res, pair)
        print(f"{name:8s} {pair:14s} surface sd {total:.3f}  non-additive sd {leftover:.3f}")
```

```text
linear   stocks:temp    surface sd 0.000  non-additive sd 0.000
linear   freight:brent  surface sd 0.000  non-additive sd 0.000
boosted  stocks:temp    surface sd 0.415  non-additive sd 0.409
boosted  freight:brent  surface sd 0.152  non-additive sd 0.151
```

On the linear fit both numbers are 0. On the boosted fit, stocks:temp has a surface sd of 0.415 $/bbl and keeps 0.409 of it after the row and column means come out: nearly all of the surface is structure that no pair of 1-D curves can draw. Freight:brent has 0.152 and keeps 0.151.

Hold on to that second number. The generator gives freight and Brent no interaction, so 0.151 is what tree noise looks like on this fit.

## Second-order ALE

The PDP surface has the same weakness as the 1-D PDP in Chapter 136. To fill the corner at 1 deg C and 44 days of cover, it predicts on rows that never occur together.

Accumulated local effects avoid that. `ale_2d` cuts each input into quantile bins (15 by default, `n_bins=15`), which makes a grid of cells. Inside each cell it takes only the rows that live there and computes a mixed difference at the 4 cell corners:

$$\Delta_{jk} = \frac{1}{n_{jk}} \sum_{i \in \text{cell } jk} \big[\hat f(u_j, v_k) - \hat f(u_j, v_{k-1}) - \hat f(u_{j-1}, v_k) + \hat f(u_{j-1}, v_{k-1})\big]$$

where $u$ and $v$ are the bin edges, and the other columns stay at each row's observed values. For any model that adds a stocks term to a temp term, the 4 corners cancel exactly. Only an interaction survives.

The engine then sums the $\Delta$ cumulatively along both axes and subtracts the count-weighted mean.

```python
ale_lin = lin_fit.sensitivity(test, method="ale_2d", pairs=pairs)
ale_gbm = gbm_fit.sensitivity(test, method="ale_2d", pairs=pairs)
print(ale_lin.scores[cols].round(3))
print(ale_gbm.scores[cols].round(3))
```

```text
         feature  importance  importance_std  n_samples_used
0    stocks:temp         0.0             0.0             108
1  freight:brent         0.0             0.0             108
         feature  importance  importance_std  n_samples_used
0    stocks:temp       0.495           0.515             108
1  freight:brent       0.212           0.233             108
```

The linear fit scores exactly 0 for both pairs, as it did for `pdp_2d`. The difference between the 2 methods is where they evaluate the model, as the empty-cell count below shows.

The boosted fit scores stocks:temp at 0.495 and freight:brent at 0.212. The true interaction beats the null pair by a factor of 2.3. That's a clear win, though not a landslide.

### The bin count changes the score

`importance` is the mean absolute height of the ALE surface. How tall that surface gets depends on how finely you cut it:

```python
rows = []
for nb in [4, 5, 6, 8, 10, 15]:
    sc = gbm_fit.sensitivity(test, method="ale_2d", pairs=pairs, n_bins=nb).scores
    imp = dict(zip(sc["feature"], sc["importance"]))
    rows.append({"n_bins": nb, "stocks:temp": imp["stocks:temp"],
                 "freight:brent": imp["freight:brent"],
                 "ratio": imp["stocks:temp"] / imp["freight:brent"]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

```text
 n_bins  stocks:temp  freight:brent  ratio
      4        1.097          0.244  4.503
      5        1.249          0.272  4.599
      6        1.195          0.271  4.410
      8        1.248          0.202  6.176
     10        1.029          0.220  4.677
     15        0.495          0.212  2.332
```

The score for stocks:temp runs from 0.495 to 1.249 depending on a setting you chose. Only the ratio to the null pair carries meaning across settings, and it stays between 2.3 and 6.2 for every bin count tried.

![Left: ale_2d importance for the stocks:temp pair (blue) and the null freight:brent pair (red dashed) at bin counts from 4 to 15. Right: the ratio of the two, which stays between 2.3 and 6.2 even as the raw score falls from 1.25 to 0.50.](../images/ch66_ale2d_bin_count.png)

The default 15 bins is the weakest showing. With 108 rows spread over 225 cells, most cells are empty:

```python
for ft, g in ale_gbm.curves.groupby("feature"):
    weighted = (g["effect"].abs() * g["n_samples"]).sum() / g["n_samples"].sum()
    share = ale_gbm.scores.set_index("feature").loc[ft, "empty_cell_share"]
    print(f"{ft:14s} cells {len(g)}  empty {(g['n_samples'] == 0).sum()} ({share:.3f})  "
          f"mean of filled cells {g['effect'].abs().mean():.3f}  row-weighted {weighted:.3f}")
```

```text
freight:brent  cells 225  empty 133 (0.591)  mean of filled cells 0.210  row-weighted 0.212
stocks:temp    cells 225  empty 140 (0.622)  mean of filled cells 0.498  row-weighted 0.495
```

140 of the 225 stocks:temp cells hold no test week (`empty_cell_share` 0.622). Their `effect` comes back as NaN with `n_samples` 0, so the surface has holes where the data don't go. `importance` and `importance_std` are weighted by the row count over the filled cells only, which is the row-weighted figure printed above (0.495); the unweighted mean of the filled cells is 0.498.

Check `n_samples` in `curves`.

> **Tip:** Pick `n_bins` so that most cells hold a few rows. With 108 rows, 5 bins gives 25 cells and about 4 rows per cell. With 10,000 rows, the default 15 is fine.

### Reading the ALE surface

At 5 bins the surface fits on a page. Pivot it, and pivot the row counts next to it:

```python
ale5 = gbm_fit.sensitivity(test, method="ale_2d", pairs=[("stocks", "temp")], n_bins=5)
grid5 = ale5.curves.pivot(index="feature_value", columns="feature_value_2", values="effect")
grid5.index = grid5.index.round(1)
grid5.columns = grid5.columns.round(1)
print(grid5.round(2))
print(ale5.curves.pivot(index="feature_value", columns="feature_value_2",
                        values="n_samples").to_numpy())
```

```text
feature_value_2  1.2   4.4   7.1   10.9  15.5
feature_value                                
26.6            -1.44 -1.61 -0.50 -0.50 -0.50
30.9            -1.44 -1.51  1.05  1.05  1.05
33.0            -1.44 -1.32  1.30  1.30  1.42
35.4            -1.48 -1.35  1.26  1.26  1.39
40.8            -1.48 -1.35  1.26  1.21  1.37
[[ 6  5  6  3  2]
 [ 5  3  4  4  5]
 [ 4  5  4  8  1]
 [ 4  6  5  2  4]
 [ 3  2  3  4 10]]
```

Rows are stock bins (centres in days of cover) and columns are temperature bins (centres in deg C).

Read down a column. In the 2 cold columns, moving from the tightest bin (26.6 days) to the next one (30.9) leaves the surface almost unchanged. In the 3 warm columns, the same move raises it by about 1.5 $/bbl.

Then compare with the 1-D picture. The stocks curve in Chapter 136 already says that rebuilding stocks lowers the crack.

The 2-D ALE says how that move differs by weather: rebuilding from 26.6 to 30.9 days takes about 1.5 $/bbl more off the crack in the cold columns than in the warm ones.

Tight stocks matter more when it's cold. That's the desk's rule.

Below 31 days is where the action is. From 33 days of cover up, the rows are close to identical, which fits a generator whose premium switches off at 34.

> **Coming from R?** `ALEPlot::ALEPlot(..., J = c(1, 2))` and `iml::FeatureEffect$new(method = "ale", feature = c("a", "b"))` compute the same second-order ALE. Implementations differ in how they centre the surface, so compare shapes across packages, and treat the cell values as specific to the package that made them.

![Left: the 2-D PDP interaction surface for stocks and temp with main effects removed. Centre: the 5 by 5 second-order ALE surface. Right: how many test weeks stand behind each ALE cell. Both surfaces show the cold, tight-stocks corner; some cells hold only 1 or 2 weeks.](../images/ch66_interaction_surfaces.png)

## Friedman's H

Friedman and Popescu's H-statistic asks what share of the joint PDP surface the 2 one-at-a-time curves can't explain:

$$H^2_{12} = \frac{\operatorname{Var}\big(\mathrm{PD}_{12} - \mathrm{PD}_1 - \mathrm{PD}_2\big)}{\operatorname{Var}\big(\mathrm{PD}_{12}\big)}$$

with every PD centred. $H^2$ runs from 0 (purely additive) to 1 (all interaction), and `h_stat` is its square root.

Friedman and Popescu take the variances over the observed rows. `h_statistic` takes them over the percentile grid instead (`grid_resolution=20` points per axis, the same grid `pdp_2d` uses), so each grid cell counts once however many weeks sit near it. The function clips the ratio to the range 0 to 1 and returns 0 when the joint surface is flat.

`h_statistic` is exported from the package and is also a dispatcher method, `method="h_statistic"`, which takes `pairs=` and `grid_resolution=` and scores each pair with `importance` equal to H squared. The function infers `target` from the fit:

```python
from py_sensitivity import h_statistic

h_m = gbm_fit.sensitivity(test, method="h_statistic", pairs=pairs)
print(h_m.scores[["feature", "importance", "interaction_variance"]].round(3).to_string(index=False))
h_f = h_statistic(gbm_fit, test, pairs)
print(np.allclose(h_f["h_squared"], h_m.scores.set_index("feature").loc[["stocks:temp", "freight:brent"], "h_squared"]))
```

```text
      feature  importance  interaction_variance
freight:brent       0.042                 0.023
  stocks:temp       0.041                 0.172
True
```

Both routes give the same H squared. The function returns one row per pair with the same columns and no ranking:

```python
for name, fit in [("linear", lin_fit), ("boosted", gbm_fit)]:
    h = h_statistic(fit, test, pairs)
    print(name)
    print(h.round(3).to_string(index=False))
```

```text
linear
feature_1 feature_2  h_squared  h_stat  interaction_variance  n_samples
   stocks      temp        0.0     0.0                   0.0        108
  freight     brent        0.0     0.0                   0.0        108
boosted
feature_1 feature_2  h_squared  h_stat  interaction_variance  n_samples
   stocks      temp      0.041   0.203                 0.172        108
  freight     brent      0.042   0.204                 0.023        108
```

The linear fit gives 0, as it should. (Unrounded, the values are around 1e-29: floating-point dust.)

The boosted fit gives stocks:temp an H squared of 0.041. Freight:brent gets 0.042. **The true interaction and the null pair tie.** (Both rows carry `interaction_variance` too; it is read below.)

### Why H can't separate them

H is a share. Stocks has a big main effect, so the stocks:temp surface is tall, and a real interaction is a small slice of a big variance. Freight and Brent have small main effects, so a little tree noise is a similar small slice of a small variance.

Undo the division and the 2 pairs come apart. `h_statistic` reports the numerator on its own as `interaction_variance`, in squared $/bbl. H squared has no noise floor: a tiny joint variance can still produce a sizeable ratio, so read the two together.

```python
h_gbm = h_statistic(gbm_fit, test, pairs)
for r in h_gbm.itertuples():
    print(f"{r.feature_1}:{r.feature_2:8s} H2 {r.h_squared:.3f}  interaction variance {r.interaction_variance:.3f}  "
          f"interaction sd {np.sqrt(r.interaction_variance):.3f} $/bbl")
```

```text
stocks:temp     H2 0.041  interaction variance 0.172  interaction sd 0.415 $/bbl
freight:brent    H2 0.042  interaction variance 0.023  interaction sd 0.152 $/bbl
```

In $/bbl the stocks:temp interaction has a standard deviation of 0.415 across the grid, 2.7 times the 0.152 of freight:brent. That matches the standard deviation of the `pdp_2d` surface, because `pdp_2d` now plots exactly the interaction part.

> **Warning:** Don't rank pairs by H alone. A pair with weak main effects can post a high H from noise, and a pair with strong main effects can hide a real interaction behind a low one. Read `interaction_variance` next to H squared, or read `ale_2d`, before you call a pair interesting.

## Checking against a null pair

Every number in this chapter is an estimate from a finite set of trees evaluated on 108 rows. None of them comes with a sampling error. So the question for any interaction score is: how big is it next to a pair you know is empty?

Freight and Brent are that pair here. The generator never lets them interact, and they don't move with anything else. Put the 3 tools side by side:

```python
def by_pair(result):
    return dict(zip(result.scores["feature"], result.scores["importance"]))

ale_5bins = gbm_fit.sensitivity(test, method="ale_2d", pairs=pairs, n_bins=5)
h2 = dict(zip(["stocks:temp", "freight:brent"], h_gbm["h_squared"]))
iv = dict(zip(["stocks:temp", "freight:brent"], h_gbm["interaction_variance"]))
table = {}
for pair in ["stocks:temp", "freight:brent"]:
    table[pair] = [by_pair(pdp_gbm)[pair], split_surface(pdp_gbm, pair)[1],
                   by_pair(ale_gbm)[pair], by_pair(ale_5bins)[pair],
                   h2[pair], np.sqrt(iv[pair])]
floor = pd.DataFrame({
    "tool": ["pdp_2d importance", "pdp_2d non-additive sd", "ale_2d importance (15 bins)",
             "ale_2d importance (5 bins)", "H squared", "H in $/bbl"], **table})
floor["ratio"] = floor["stocks:temp"] / floor["freight:brent"]
print(floor.round(3).to_string(index=False))
```

```text
                       tool  stocks:temp  freight:brent  ratio
          pdp_2d importance        0.361          0.138  2.624
     pdp_2d non-additive sd        0.409          0.151  2.703
ale_2d importance (15 bins)        0.495          0.212  2.332
 ale_2d importance (5 bins)        1.249          0.272  4.599
                  H squared        0.041          0.042  0.994
                 H in $/bbl        0.415          0.152  2.734
```

Every value in the frame is recomputed from the result objects above, so the table can't drift from them.

H squared is no use for this question, at a ratio of 1. The rest put the true pair 2.3 to 4.6 times above the floor.

![Horizontal bars of the stocks:temp score divided by the freight:brent score for each tool. H squared sits at 1.0, level with the null pair; every other tool is between 2.3 and 4.6.](../images/ch66_null_pair_floor.png)

A bar at 1 means the tool cannot tell the true pair from the empty one.

On real data you won't know which pairs are empty. Pick a pair that you have a physical reason to believe can't interact (2 inputs from unrelated markets, or a predictor and a column of random noise you add on purpose) and run it alongside. If your candidate doesn't clear it by a wide margin, you haven't found an interaction.

> **Tip:** Adding a noise column costs one line before the fit: `train = train.assign(noise=rng.normal(size=len(train)))`, and the same for `test`, with `noise` in the formula. Any pair involving `noise` is then a floor you built yourself.

## Scanning every pair

`pairs=None` (the default) runs every pair of resolved variables. With 5 predictors that's 10 pairs.

The cost grows with the square of the grid: `pdp_2d` makes `grid_resolution ** 2` prediction calls per pair, each over every row of `data`. At the default 20 that's 4,000 calls per scan; on this machine the full scan took over 20 seconds. A coarse grid is fine for a first look:

```python
scan_pdp = gbm_fit.sensitivity(test, method="pdp_2d", grid_resolution=4)
print(scan_pdp.metadata["n_pairs"], len(scan_pdp.curves))
print(scan_pdp.scores.sort_values("importance", ascending=False)
      [["feature", "importance"]].round(3).to_string(index=False))
```

```text
10 160
       feature  importance
 demand:stocks       0.726
   temp:stocks       0.456
stocks:freight       0.215
   temp:demand       0.170
 freight:brent       0.158
  stocks:brent       0.110
demand:freight       0.102
    temp:brent       0.099
  demand:brent       0.096
  temp:freight       0.066
```

Pair labels follow the formula order, so the scan writes `temp:stocks` where the earlier calls wrote `stocks:temp`.

Because the main effects are subtracted, this ranks interactions. Demand:stocks (0.726) and temp:stocks (0.456) lead, and stocks:freight (0.215) follows. Four pairs sit above the freight:brent floor of 0.158, and temp:demand clears it by only 0.012. The other 5 are at or below it.

![Horizontal bars of pdp_2d importance for all 10 input pairs from the 4-point scan. The freight:brent null pair is red with a dashed floor line; demand:stocks, temp:stocks, stocks:freight and temp:demand sit above it.](../images/ch66_pdp_pair_scan.png)

Look at how far the top two pairs clear the dashed line. The next two clear it by a small margin.

The ALE scan asks the same question on weeks that exist. `ale_2d` needs 4 prediction calls per non-empty cell, so at 5 bins it finishes in a couple of seconds:

```python
scan_ale = gbm_fit.sensitivity(test, method="ale_2d", n_bins=5)
print(scan_ale.scores.sort_values("importance", ascending=False)
      [["feature", "importance"]].round(3).to_string(index=False))
```

```text
       feature  importance
 demand:stocks       1.550
   temp:stocks       1.249
stocks:freight       0.593
   temp:demand       0.337
  demand:brent       0.283
 freight:brent       0.272
    temp:brent       0.259
demand:freight       0.209
  temp:freight       0.152
  stocks:brent       0.151
```

Two pairs clear the freight:brent floor (0.272) by a wide margin: demand:stocks (1.550) and temp:stocks (1.249). Stocks:freight (0.593) sits at about twice the floor; temp:demand (0.337) and demand:brent (0.283) are just above it, and the other 4 are below.

Demand:stocks beats temp:stocks, even though the generator's premium uses temp. Demand and temp move together at r = -0.974, so the trees could split on either one to reach the cold weeks, and they used both. The interaction credit gets divided between the 2 partners, the same way permutation importance divided main-effect credit in Chapter 134.

So read the top of the scan as "stocks interacts with the cold-weather block", and remember that demand and temp are close to one input on this data.

> **Note:** The scan scores depend on `n_bins`, as the bin table showed. Rerun it at 2 or 3 bin counts before you report a ranking. The pairs that stay above the floor every time are the ones worth a closer look.

![Left: ale_2d importance for all 10 input pairs on the boosted fit; stocks:temp (blue) sits well above the null pair freight:brent (red, dashed floor). Right: H squared is about 0.04 for both stocks:temp and freight:brent, while the interaction standard deviation in $/bbl separates them.](../images/ch66_pair_scan_and_h.png)

### Unknown names are skipped with a warning

Both 2-D methods and `h_statistic` skip a pair whose name doesn't resolve, and warn when they do:

```python
import warnings

typo = [("stocks", "stock"), ("freight", "brent")]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    r = gbm_fit.sensitivity(test, method="pdp_2d", pairs=typo, grid_resolution=5)
    h = h_statistic(gbm_fit, test, typo)
print(r.scores["feature"].tolist(), r.metadata["n_pairs"], r.metadata["skipped_pairs"])
print(h["feature_1"].tolist())
for w in caught:
    if "skipping pair" in str(w.message):
        print(str(w.message))
```

```text
['freight:brent'] 1 [('stocks', 'stock')]
['freight']
2D PDP: skipping pair ('stocks', 'stock'); ['stock'] did not resolve to a variable of this fit.
h_statistic: skipping pair ('stocks', 'stock'); ['stock'] is not a baked column of this fit.
```

One misspelt pair, 1 row back, and the metadata counts the 1 pair that was scored and lists the one it skipped. Turn the warning into an error with `warnings.simplefilter("error")` when a typo should stop the run.

## Drawing the surface

`result.plot()` draws a heatmap for a `pdp_2d` or `ale_2d` result. `feature=` names a pair (default: the top-ranked one), and cells with no observation stay blank on the ALE surface. `plot_type="importance_bar"` gives the pair ranking instead:

```python
heat_ale = ale5.plot()
heat_pdp = pdp_gbm.plot(plot_type="heatmap", feature="stocks:temp")
print(heat_ale.data[0].type, heat_ale.layout.xaxis.title.text, heat_ale.layout.yaxis.title.text)
print(heat_pdp.data[0].type, np.asarray(heat_pdp.data[0].z).shape)
bar = ale5.plot(plot_type="importance_bar")
print(type(bar).__name__, bar.layout.title.text, len(bar.data))
```

```text
heatmap stocks temp
heatmap (20, 20)
Figure Feature importance (ale_2d) 1
```

Each heatmap is a plotly `Figure`; call `.show()` in a notebook. The x axis is the first name of the pair and the y axis the second. Plot `n_samples` as a second heatmap next to the ALE one so the reader can see which cells rest on 1 or 2 weeks.

Both surfaces now show only the interaction. The bend near the cold, tight corner is what is left once the main effects are out.

## Summary

- A 4-corner hand check with `fit.predict` answers "does the effect of A depend on B?" in $/bbl. The boosted fit's stock effect is 7.5 $/bbl in the cold and 4.9 in the warm; the linear fit's is 3.97 in both.
- `pdp_2d` returns the joint surface with `feature_value` and `feature_value_2` in `curves`, minus both 1-D partial dependences. The linear fit's stocks:temp scores exactly 0, the boosted fit's 0.361, and `empty_cell_share` says how much of the grid has no weeks nearby.
- `ale_2d` cancels main effects inside each cell. The linear fit scores exactly 0. The boosted fit's score depends on `n_bins` (0.495 at 15, 1.249 at 5); compare it with a null pair at the same setting. Empty cells are NaN and left out of the weighted score.
- `h_statistic` is exported from `py_sensitivity` and runs as `method="h_statistic"`; `target` is inferred. As a ratio it ties the real interaction with the null pair (0.041 and 0.042). `interaction_variance` gives $/bbl back: a standard deviation of 0.415 against 0.152.
- A known null pair is the floor. Freight and Brent here; a column of added noise on real data.
- `pairs=None` scans all pairs. `pdp_2d` ranks main effects; `ale_2d` at a small bin count ranks interactions. Correlated inputs split interaction credit, as demand and temp do here.
- Misspelt pair names are dropped with a warning, and `metadata["skipped_pairs"]` lists them.

For a per-prediction view of interactions, SHAP interaction values in Chapter 58 (Explaining Models and Predictions) split each prediction into pairwise parts. Chapter 140 (How much to trust an importance ranking) asks whether a ranking holds up across seeds and time windows, and the same question applies to the interaction scan above.

## Exercises

1. Repeat the 4-corner hand check at stocks of 30 and 36 days instead of 26 and 36. How much of the cold-weather gap is left? Compare with what the generator gives at those corners.
2. Run `ale_2d` on demand:stocks and temp:stocks at `n_bins` of 4, 6 and 8. Does demand:stocks beat temp:stocks at every setting?
3. Refit `gbm_fit` with demand dropped from the formula, then rescan with `ale_2d` at 5 bins. Where does the demand:stocks credit go?
4. Add a `noise` column to `train` and `test` as in the Extra box, refit the boosted model, and compute `h_statistic` for every pair involving `noise`. How high does H squared get on pure noise?
5. Compute the H-statistic for stocks:temp at `grid_resolution` of 5, 10 and 20, and convert each to $/bbl with `interaction_variance`. Which of the 2 numbers is more stable?
6. Build the ALE heatmap and the `n_samples` heatmap for stocks:temp at 5 bins. Which cell's value would you trust least, and why?
