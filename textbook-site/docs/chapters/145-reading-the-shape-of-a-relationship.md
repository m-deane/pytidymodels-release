# Chapter 60: Reading the shape of a relationship

Importance says that a predictor matters. The shape says how: a straight line, a curve, a threshold, or a different slope for different rows. This chapter reads shape off PDP, ICE and ALE curves from `py_sensitivity`, with a simple numeric test so the call "linear" or "non-linear" does not rest on eyeballing a plot.

## Learning Objectives

- Compute PDP, ICE and ALE curves with `fit.sensitivity(method=...)` and read the long `curves` frame
- Test whether a curve is a line, a bend, or flat, with two fitted polynomials
- Use ICE spread to detect an interaction that a PDP hides
- Use `partial_effects()` for a quick native curve and know its scale
- Match each shape to a plain-language sentence

## The data

The same simulated set as chapter 59 (seed 7, 1,200 rows, 900 for training), `y = 2*x1 + 1.5*x2**2 + 1.0*x3 + 1.2*x3*x4 + noise`. Four shapes are hidden in it: `x1` a line with slope 2, `x2` a U-shaped curve, `x3` a line whose slope depends on `x4`, and `x4` no effect of its own. The model is a random forest (`rand_forest(trees=300, min_n=5, mtry=4)`); the curves are drawn from the held-out 300 rows.

## What the curve frames contain

`fit.sensitivity(data, method="pdp"|"ice"|"ale", target="y")` returns a `SensitivityResult`. Its `.curves` frame is long, with the columns `feature`, `baked_feature`, `observation_id`, `feature_value`, `effect`, `n_samples`, `method`, `model`, `model_id`, `group`. I ran each method and checked the sizes: PDP gave 100 rows for two features, ALE 40 rows for two, and ICE 3,000 rows for two (50 curves of 30 points each, which I confirmed by counting `observation_id` per feature at 50). A PDP row has `observation_id = -1`; an ICE row carries the id of the row that curve belongs to, and in this run the ids were positions in the test frame (0 to 299).

## A numeric test for shape

For each feature, fit a straight line and a quadratic to its PDP or ALE curve and compare how much of the curve each explains (R²). Read the range first, because a flat curve has no shape worth testing.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4")


def shape_table(curves):
    rows = []
    for feat, g in curves.groupby("feature"):
        x, e = g["feature_value"].to_numpy(float), g["effect"].to_numpy(float)

        def r2(deg):
            c = np.polyfit(x, e, deg)
            return 1 - (e - np.polyval(c, x)).var() / e.var()

        rows.append({"feature": feat, "range": e.max() - e.min(), "R2_line": r2(1), "R2_quad": r2(2)})
    return pd.DataFrame(rows).set_index("feature").round(2)


pdp = shape_table(rf.sensitivity(test, method="pdp", target="y").curves)
ale = shape_table(rf.sensitivity(test, method="ale", target="y").curves)
print(pd.concat({"pdp": pdp, "ale": ale}, axis=1).to_string())
```

```text
          pdp                   ale                
        range R2_line R2_quad range R2_line R2_quad
feature                                            
x1       8.86    0.98    0.99  6.88    0.99    0.99
x2       9.64    0.00    0.91  7.02    0.00    0.97
x3       3.91    0.97    0.97  3.04    0.97    0.98
x4       0.41    0.37    0.47  0.27    0.02    0.63
```

How to read it:

| Pattern | Reading | Here |
|---|---|---|
| Large range, `R2_line` near 1 | straight line | `x1`, `x3` |
| Large range, `R2_line` near 0, `R2_quad` high | a bend (U-shape or hill) | `x2` |
| Small range | the model barely moves with this predictor on average | `x4` |

The two methods agree on the verdict for every feature. Their `range` values differ because the grids differ (I did not trace how each method places its grid), so compare the shape columns and not the ranges. The R² columns for `x4` are not meaningful: the curve is nearly flat, so the R² divides small numbers. Always check `range` first.

The forest is conservative on the line slopes. A fit of the PDP line gave a slope of 1.96 for `x1` (truth 2) and 0.83 for `x3` (truth 1.0). The linear model of chapter 59 recovered 1.96 and 0.97. A flexible model draws the shape right and shrinks the size a little.

## A bend that a coefficient cannot show

`x2` has a coefficient of 0.211 in the linear model of chapter 59 and an importance near the top in the forest. Its PDP has a line R² of 0.00 and a quadratic R² of 0.91. The curve is a U: the same average effect on the left and the right of zero, so a slope averages to nothing. The PDP of `x2` correlated 0.94 with `x2**2` (the true form) on the grid I computed.

Never say "x2 has no relationship" because a slope is small. Draw the curve.

## ICE: when the average hides the rows

The PDP is an average. When the effect of a predictor differs from row to row, an average can look flat while no single row is. ICE draws one curve per row. The spread of the slopes across rows is the signal.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4")

ice = rf.sensitivity(test, method="ice", variables=["x1", "x3"], target="y")
print("ICE curves per feature:", ice.curves.groupby("feature")["observation_id"].nunique().to_dict())


def slope(g):
    return np.polyfit(g["feature_value"].to_numpy(float), g["effect"].to_numpy(float), 1)[0]


slopes = ice.curves.groupby(["feature", "observation_id"]).apply(slope).rename("slope").reset_index()
print(slopes.groupby("feature")["slope"].agg(["mean", "std", "min", "max"]).round(3).to_string())

s3 = slopes[slopes["feature"] == "x3"].set_index("observation_id")["slope"]
x4_of_row = test["x4"].to_numpy()[s3.index.to_numpy()]
print("corr(ICE slope of x3, x4 of the same row) =", round(float(np.corrcoef(s3.to_numpy(), x4_of_row)[0, 1]), 3))
```

```text
ICE curves per feature: {'x1': 50, 'x3': 50}
          mean    std    min    max
feature                            
x1       1.906  0.166  1.404  2.304
x3       0.635  0.568 -0.210  2.089
corr(ICE slope of x3, x4 of the same row) = 0.796
```

Reading it:

- `x1` has an ICE slope of 1.91 with a spread of 0.17. The 50 curves run nearly parallel. One slope tells the story.
- `x3` has a mean slope of 0.64 and a spread of 0.57. Some rows slope down (min -0.21), some steeply up (max 2.09). The same predictor works in opposite directions on different rows.
- That spread follows `x4`: the slope of `x3` and the value of `x4` in the same row correlate at 0.80. The library did not tell us "interaction"; we found the partner by correlating the slope with the other columns. Chapter 61 gives a direct test (the H-statistic).

The observation-id mapping is my reading: the ids ran from 18 to 297 and are positions in the test frame. A wrong mapping would give a correlation near zero, so the 0.80 supports it, but I have not checked this in the source.

The last number to read is how far the forest got to the truth. The true slope of `x3` is `1 + 1.2*x4`. A regression of the ICE slopes on `x4` gave a gradient of 0.39 per unit of `x4`, against a true 1.2. The model sees the direction and the existence of the interaction and understates the size. That is the usual price of a forest on 900 rows.

## One figure for all four

![Four panels, one per predictor x1 to x4. Grey lines are ICE curves for 50 rows, a blue line is the PDP. x1 slopes upward almost in parallel. x2 is a U. x3 rises on average with grey lines fanning out. x4's blue line is flat and the grey lines fan out widely.](../images/ch145_relationship_shapes.png)

Figure: the output of the block below. The `x4` panel is the lesson: a flat blue line (no average effect) over a fan of grey lines (a large effect on each row, in both directions).

```python
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4")

ice = rf.sensitivity(test, method="ice", target="y").curves
pdp = rf.sensitivity(test, method="pdp", target="y").curves

fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=False)
for ax, feat in zip(axes, ["x1", "x2", "x3", "x4"]):
    for _, g in ice[ice["feature"] == feat].groupby("observation_id"):
        ax.plot(g["feature_value"], g["effect"], color="0.75", lw=0.6)
    p = pdp[pdp["feature"] == feat]
    ax.plot(p["feature_value"], p["effect"], color="C0", lw=2.2)
    ax.set_title(feat)
    ax.set_xlabel(feat)
axes[0].set_ylabel("predicted y")
fig.suptitle("ICE (grey) and PDP (blue) from a random forest on simulated data")
fig.tight_layout()
fig.savefig("ch145_relationship_shapes.png", dpi=110)
print("saved", fig.get_size_inches().tolist())
```

```text
saved [14.0, 3.4]
```

## A quick native curve: `partial_effects`

`partial_effects(fit, feature=..., grid_resolution=...)` from `py_interpret` is the short route to one PDP table. Chapter 62 covers its two engines and scales.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_interpret import partial_effects

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train = df.iloc[:900]
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4")

pe = partial_effects(rf, feature="x2", grid_resolution=7)
print(pe.round(2).to_string(index=False))
print(pe["method"].iloc[0], pe.attrs.get("pdp_scale"))
```

```text
feature  x_grid  y_effect method
     x2   -1.56      3.88    pdp
     x2   -1.01      1.19    pdp
     x2   -0.46      0.40    pdp
     x2    0.09      0.24    pdp
     x2    0.64      0.58    pdp
     x2    1.18      1.48    pdp
     x2    1.73      4.43    pdp
pdp average_prediction
```

Seven grid points are enough to see the U. The effect is on the `average_prediction` scale (the average prediction on each grid value, so it does not average to zero); the `engine="sensitivity"` form is centred.

## Shape to sentence

| What you see | Sentence for a stakeholder | Caution |
|---|---|---|
| Straight line, slope `b` | "Each extra unit of X goes with about `b` more Y" | "goes with", not "causes" |
| U or hill | "Y falls and then rises as X grows; the low point is around X = c" | the model has data only inside the range shown |
| Step or plateau | "Nothing happens until X passes c, then Y jumps" | a tree draws steps whatever the truth |
| Flat PDP, fanned ICE | "X matters for individual cases in opposite directions; on average they cancel" | go find the partner |
| Flat PDP, parallel ICE | "X has no effect in this model" | not the same as "no effect in the world" |

## When to use which curve

- Use PDP for the average story and the default plot. It fails with strongly correlated predictors, because it asks the model about rows that never occurred; chapter 136 shows this.
- Use ICE when the PDP looks flat or when you suspect different groups of rows behave differently.
- Use ALE when predictors are correlated, since it uses local differences on real data. It reads more cleanly there but takes more care with bin counts (chapter 136; chapter 143 explains the sparse-bin caveats).

Pros and cons: all three describe the fitted model, not the world; all three need a held-out frame with enough rows (the library raises a small-sample caveat below 100 rows, per `sensitivity_caveats`'s `min_rows=100` default); none shows an interaction between two named predictors by itself. For that, see the next chapter.

## Dashboard

The Relationships view of the Explain tab draws these curves for one feature of the selected model. Pick a Feature, a Plot Type (PDP, ICE or ALE) and press Generate. A rug of observed values sits under the PDP and ICE curves, so you can see where the data actually is, and notes under the plot report caveats from `py_sensitivity.sensitivity_caveats`.

![The dashboard Explain page, Relationships view, plot type PDP for the feature brent. A partial-dependence curve with a rug of observed values and two caveat notes about the number of rows and the correlation of brent with other inputs.](../images/dash/dash_explain_pdp_brent.png)

Figure: PDP of `brent` for a model fitted on the refinery-margins data. The two notes beneath the curve (a short sample, and correlation with `dubai` and `wti`) are the same kinds of caveat as the `correlated_features` code seen in chapter 59.

The dashboard computes the curve server-side from the stored fitted model, so a run loaded from an imported file, which has no backend job, shows a notice and no curve. Chapter 65 covers the whole tab.

## Summary

- Read shape numerically: range first, then line R² against quadratic R².
- A small coefficient does not mean a small effect. Draw the curve.
- A flat PDP over a fanned ICE is the fingerprint of an interaction.
- The forest got the shape and shrank the size: a typical trade.

## Exercises

1. Change the true form of `x2` to `1.5 * np.abs(x2)` (a V instead of a U), refit, and report `R2_line` and `R2_quad`. Which fit explains the V better, and does the verdict change?
2. Make a copy of the first block that uses `linear_reg()` on the same data and look at `x2`'s PDP. What shape does a linear model draw?
3. Compute the ICE slope spread for `x2` and `x4`. Which has the larger spread, and does it match the figure?
4. Replace `rand_forest` with `boost_tree` and compare the gradient of ICE slope on `x4` against the true 1.2.
