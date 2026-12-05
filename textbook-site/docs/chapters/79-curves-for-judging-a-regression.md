# Chapter 14: Curves for judging a regression

Chapter 13 gave you single numbers: RMSE, MAE, R-squared. A single number hides the shape of the errors. Two models can share a mean error and still differ on the months you care about, such as a cold January when Henry Hub doubles.

This chapter adds curves. Each one answers a different question about a monthly Henry Hub price model: how often is it within 50 cents, does it lean low or high, are its residuals believable, does it rank the spike months first, and which training months are pulling the fit around.

If you use the model's output, here's the short version. Read the REC curve for "how often is the miss small enough to act on", the RROC curve for "which way does it miss", and the gain chart for "if I can only look at 20% of months, how many spikes do I catch".

On this data the forest beats the linear model on every average-error score. The linear model still ranks the spike months better, with an average precision of 0.948 against 0.907. That's the reason to draw the curves: one table of RMSE would have hidden it.

If you build the model, the rest of the chapter reads each function's source contract, shows the identities that tie the scores to MAE and variance, and ends with hat values and Cook's distance for the linear fit.

## Learning Objectives

- Draw and read a REC curve with `rec_curve()` and score it with `rec_aoc()`
- Draw and read an RROC curve with `rroc_curve()` and `rroc_aoc()`
- Check residual shape with `halfnormal()`, `trend_score()` and `ecdf_residuals()`
- Turn a regression into a ranking problem with a binary spike target, and read `pr_curve()`, `auprc()`, `gain_curve()` and `lift_curve()`
- Draw all 7 plots in `py_visualize` and know what each one takes
- Flag influential training months with `influence_outliers()`, rebuild the columns with `ols_influence()` and `append_influence_columns()`, and draw `plot_influence()`

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes the real Henry Hub market.

Henry Hub ($/MMBtu) is modelled monthly over 240 months from heating degree days, the storage gap against the 5-year average (bcf), LNG feedgas (bcf/d) and WTI ($/bbl). The generator adds a cold-and-tight premium that only fires when a cold month meets a storage deficit. A straight line can't bend to it.

The first 150 months train both models and the last 90 are held out. Every score below is computed on the held-out 90 months, except the influence diagnostics, which belong to the training rows by design.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow

rng = np.random.default_rng(7931)
n = 240                                                       # 20 years of monthly data
month = pd.date_range("2005-01-01", periods=n, freq="MS")
winter = np.cos(2 * np.pi * (month.month - 1) / 12)           # 1 in January, -1 in July
hdd = 450 + 400 * winter + rng.normal(0, 60, n)               # heating degree days
storage_gap = 150 * np.sin(np.arange(n) / 19.0) + rng.normal(0, 70, n)   # bcf vs 5-year average
lng = 2.0 + 0.05 * np.arange(n) / 12 + rng.normal(0, 0.25, n)            # LNG feedgas, bcf/d
oil = 70 + 15 * np.sin(np.arange(n) / 31.0) + rng.normal(0, 6, n)        # WTI, $/bbl
cold_tight = (np.clip(hdd - 700, 0, None) * np.clip(-storage_gap - 40, 0, None)) / 4500
hh = (3.0 + 0.0022 * (hdd - 450) - 0.0042 * storage_gap + 0.35 * lng + 0.012 * (oil - 70)
      + 1.0 * cold_tight + rng.normal(0, 0.55, n))            # Henry Hub, $/MMBtu
gas = pd.DataFrame({"month": month, "hh": np.clip(hh, 1.2, None), "hdd": hdd,
                    "storage_gap": storage_gap, "lng": lng, "oil": oil})

train, test = gas.iloc[:150].copy(), gas.iloc[150:].copy()    # last 90 months held out
formula = "hh ~ hdd + storage_gap + lng + oil"
lin = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
forest = (workflow().add_formula(formula)
          .add_model(rand_forest(trees=300, min_n=5).set_mode("regression")).fit(train))

y = test["hh"].to_numpy()
pred = {"linear": lin.predict(test)[".pred"].to_numpy(),
        "forest": forest.predict(test)[".pred"].to_numpy()}
print(gas.shape, len(train), len(test))
print(gas["hh"].describe().round(2).loc[["mean", "min", "max"]])
for name, p in pred.items():
    print(f"{name:6s} RMSE {np.sqrt(np.mean((y - p) ** 2)):.3f}  MAE {np.mean(np.abs(y - p)):.3f}")
```

```text
(240, 6) 150 90
mean     4.18
min      1.20
max     15.88
Name: hh, dtype: float64
linear RMSE 1.405  MAE 0.814
forest RMSE 1.075  MAE 0.670
```

The linear model's RMSE is 1.405 and the forest's is 1.075. The forest wins on average, so the question for the rest of the chapter is where and how.

`pred` holds the held-out predictions of both models as plain arrays. Every curve function takes `truth` first and `estimate` second, and silently drops non-finite pairs.

## REC: how often is the miss small enough

A regression error characteristic (REC) curve answers a practical question. For each tolerance, what share of months did the model land within that tolerance?

Put the tolerance on the x axis and the share on the y axis. A better model's curve climbs faster. It's the empirical CDF of the absolute errors, evaluated at 0 and at every distinct error.

```python
from py_yardstick.curves import rec_curve, rec_aoc

for name, p in pred.items():
    c = rec_curve(y, p)
    row = {tol: float(c.loc[c["tolerance"] <= tol, "accuracy"].iloc[-1]) for tol in (0.25, 0.5, 1.0)}
    print(name, c.shape, {k: round(v, 3) for k, v in row.items()},
          round(c.attrs["aoc"], 4), round(float(rec_aoc(y, p)["value"].iloc[0]), 4))
print(rec_aoc(y, pred["linear"], error="squared").round(3))
```

```text
linear (91, 2) {0.25: 0.311, 0.5: 0.511, 1.0: 0.756} 0.8145 0.8145
forest (91, 2) {0.25: 0.311, 0.5: 0.556, 1.0: 0.811} 0.6697 0.6697
    metric  value
0  rec_aoc  1.975
```

Read the dict as `{tolerance: share within it}`. Within 25 cents, both models hit 31.1% of months. Within 50 cents the forest gets 55.6% and the linear model 51.1%. Within $1 it's 81.1% against 75.6%.

So the two curves start together and then separate. The forest's edge sits on the mid-sized misses, and the tiny ones are a tie.

The area over the curve is the single-number summary, and it has an exact identity. For absolute error it equals the mean absolute error, which is why `rec_aoc` shows 0.8145 for the linear model and 0.6697 for the forest. Those match the MAE column in the first block (0.814 and 0.670). With `error="squared"` the area over the curve is the mean squared error: 1.975 is 1.405 squared.

`rec_aoc()` returns the standard yardstick frame with `metric` and `value` columns. `rec_curve()` returns `tolerance` and `accuracy`, and keeps the area in `attrs["aoc"]`.

If you need the answer in the unit of the decision, use the curve and not the area. A scheduler who can tolerate a 50-cent miss wants "55.6% of months", not "0.67".

## RROC: which way does it miss

REC treats a $1 overshoot and a $1 undershoot alike. For gas that's often wrong. Under-forecasting a winter spike costs more than over-forecasting a shoulder month.

The regression ROC (RROC) curve splits the error by sign. Take the errors `e = estimate - truth`. Shift every prediction by `s`. Then `OVER(s)` is the sum of the positive shifted errors and `UNDER(s)` is the sum of the negative ones.

Sweep `s` and you trace a curve from "never over-estimate" at one end to "never under-estimate" at the other. The model as fitted sits at shift 0, and the curve tells you what a constant bias correction would buy.

```python
from py_yardstick.curves import rroc_curve, rroc_aoc

for name, p in pred.items():
    r = rroc_curve(y, p)
    print(name, r.shape, "over", round(r.attrs["over"], 1), "under", round(r.attrs["under"], 1),
          "aoc", round(r.attrs["aoc"], 1))
print(rroc_aoc(y, pred["forest"]).round(1))
print(rroc_curve(y, pred["linear"]).iloc[[0, -1]].round(2))
```

```text
linear (90, 3) over 26.4 under -46.9 aoc 7787.9
forest (90, 3) over 24.0 under -36.3 aoc 4607.3
     metric   value
0  rroc_aoc  4607.3
    shift    over   under
0   -1.62    0.00 -166.58
89   8.31  727.71    0.00
```

At shift 0 the linear model over-estimates by a total of 26.4 and under-estimates by 46.9. The forest is 24.0 over and 36.3 under. Both lean low, in total, because the spike months are far above any prediction and the quiet months are only a little below.

The two end rows of the linear curve show the sweep. At a shift of -1.62 there's no over-estimation at all and the under-estimation total is 166.58. At +8.31 the under-estimation is gone and the over-estimation is 727.71.

The area over the RROC curve equals `n^2 * var(e) / 2`, where `e` is the signed error. That's why the numbers are in the thousands: with n = 90, n squared is 8,100. Compare the two models' areas to each other (7,787.9 against 4,607.3) and ignore the absolute size.

Because the area depends on the variance of the signed error, a model whose errors are all one-sided but tight has an RROC area near 0 and still a large MAE. A forecast that's always $1 too high scores 0 here, and a constant shift fixes it. Check the over and under totals before you read the area.

![REC curves climbing with tolerance for the linear model and the forest, and RROC curves of total over-estimate against total under-estimate, drawn from rec_curve() and rroc_curve() on the held-out months](../images/ch79_rec_rroc.png)

*Left: the forest's REC curve pulls ahead between 25 cents and $1.50, then both flatten. Right: the RROC curves with the shift-0 point marked; the forest sits closer to the corner.*

## Half-normal: are the residuals believable

A half-normal plot sorts the absolute residuals and compares each to what a normal sample of the same size would give. It also simulates an envelope. A model whose errors really are normal keeps about 95% of points inside the band.

`halfnormal()` takes residuals or a fitted model. For a fit it uses internally studentized residuals when it can: statsmodels results through `get_influence()`, or sklearn linear models through the hat matrix of the training design. For anything else it standardizes by the sample standard deviation.

```python
from py_yardstick.curves import halfnormal

h = halfnormal(lin, n_sim=199, seed=1)
print(h.attrs["residual_type"], round(h.attrs["coverage"], 3), round(h.attrs["score"], 1))
print(h.tail(3)[["order", "theoretical", "residual", "upper", "inside", "observation"]].round(2))
hf = halfnormal(forest, n_sim=199, seed=1)
print(hf.attrs["residual_type"], round(hf.attrs["coverage"], 3))
ht = halfnormal(y - pred["linear"], n_sim=199, seed=1)
print(ht.attrs["residual_type"], round(ht.attrs["coverage"], 3))
```

```text
studentized 0.513 60.6
     order  theoretical  residual  upper  inside  observation
147    148         2.38      4.01   2.83   False           72
148    149         2.55      4.72   3.18   False           84
149    150         2.87      4.76   3.72   False          108
standardized 0.467
standardized 0.233
```

The linear fit has 51.3% of its points inside the envelope, far under the 95% a well-specified normal model would give. The last 3 rows are the largest residuals, all well above their upper bounds. Their `observation` values 72, 84 and 108 are positions in the training rows, and they're the January 2011, 2012 and 2014 months. The influence section below flags the same 3.

The `score` in `attrs` sums how far each point sits from the middle of its simulated distribution. Lower is better, and it's useful for comparing fits on the same data.

`residual_type` tells you what you got. The linear fit reports `studentized`. The forest fit reports `standardized`, because a forest has no hat matrix. The raw array of held-out residuals is also `standardized`. Don't compare coverage across the two types as if they were the same quantity: studentized residuals on training rows and standardized residuals on held-out rows come from different samples.

## Trend and ECDF: what is left in the residuals

Two quick checks finish the residual story. `trend_score()` correlates the residuals with the observation order, or with a variable you pass as `by=`. A score near 0 means no monotone trend is left. The default method is Spearman, and it also returns a p-value.

`ecdf_residuals()` gives the two-sided empirical CDF: negative and positive residuals each get their own CDF of magnitude. If the two curves match, misses are symmetric. If the positive side runs far longer, the model has a long upside tail.

```python
from py_yardstick.curves import trend_score, ecdf_residuals

resid = {name: y - p for name, p in pred.items()}
for name, r in resid.items():
    by_time = trend_score(r)
    by_gap = trend_score(r, by=test["storage_gap"].to_numpy())
    print(f"{name:6s} by order: rho {by_time['value'].iloc[0]:+.3f} p {by_time['value'].iloc[1]:.3g}"
          f" | by storage_gap: rho {by_gap['value'].iloc[0]:+.3f} p {by_gap['value'].iloc[1]:.3g}")
e = ecdf_residuals(resid["linear"])
print(e.groupby("sign")["residual"].agg(["count", "min", "max"]).round(2))
print(ecdf_residuals(y, estimate=pred["linear"]).shape)
```

```text
linear by order: rho -0.072 p 0.499 | by storage_gap: rho +0.074 p 0.489
forest by order: rho +0.240 p 0.0228 | by storage_gap: rho -0.424 p 3.06e-05
          count   min   max
sign                       
negative     49 -1.62 -0.00
positive     41  0.04  8.31
(90, 3)
```

The linear model's residuals show nothing monotone with time (rho -0.072, p 0.499) or with the storage gap (rho +0.074, p 0.489).

The forest's residuals do. They correlate with the storage gap at rho -0.424 (p 3e-05) and with time at +0.240 (p 0.023). The held-out storage gaps sit inside the training range (-258 to 274 bcf against -298 to 304), so this isn't extrapolation. A forest approximates the smooth storage effect in steps, and with 150 training months the steps leave a slope behind in the residuals. The linear model carries that part of the signal as a straight line, so it leaves none.

This is why a model with the better MAE isn't automatically the safer one. A trend in the residuals against a driver you can forecast is a place the model will go wrong next year.

The ECDF table shows the asymmetry for the linear model: 49 negative residuals reaching -1.62 and 41 positive ones reaching +8.31. Prices that run above prediction run a lot higher than prices that run below it. That's the spike tail again.

![Half-normal plot of the linear fit's studentized residuals against a simulated envelope, and the two-sided ECDF of the held-out residuals, drawn from halfnormal() and ecdf_residuals()](../images/ch79_residual_checks.png)

*Left: three large residuals sit far above the envelope, and the bulk of the points fall below it. Right: the positive residuals run out to 8.31 while the negative ones stop at 1.62.*

`trend_score(truth, estimate=yhat)` works metric-style too, and `ecdf_residuals(y, estimate=...)` subtracts the estimate for you, as the last line of the block shows.

## Spike months: a binary target for ranking

Regression metrics weigh every month equally. A desk often asks something sharper: of all the months that will spike, how many are in the top of my ranking?

To ask that, make a binary target. Here a spike month is one above the training 90th percentile, a cut that doesn't use any held-out data. The score that ranks months is the model's own predicted price. It's a score, not a probability, and the curve functions only need the ordering.

```python
from py_yardstick.curves import pr_curve, auprc

cut = float(train["hh"].quantile(0.9))              # spike month: above the training 90th percentile
spike = (y > cut).astype(int)
print(f"cut {cut:.2f}  spikes {spike.sum()} of {len(spike)}  prevalence {spike.mean():.3f}")
for name, p in pred.items():
    c = pr_curve(spike, p)
    print(name, c.shape, round(c.attrs["auprc"], 3), round(float(auprc(spike, p)["value"].iloc[0]), 3))
print(pr_curve(spike, pred["forest"]).head(4).round(3))
```

```text
cut 5.25  spikes 16 of 90  prevalence 0.178
linear (91, 3) 0.948 0.948
forest (91, 3) 0.907 0.907
   threshold  recall  precision
0        inf   0.000        1.0
1      9.189   0.062        1.0
2      8.754   0.125        1.0
3      8.438   0.188        1.0
```

The cut is $5.25/MMBtu, which gives 16 spike months out of 90 held out, a prevalence of 17.8%. A random ranking would have a precision of 0.178 at every recall, so that's the floor for the PR curve.

`pr_curve()` returns `threshold`, `recall` and `precision`, starting at the point (recall 0, precision 1). Average precision (`auprc()`) is 0.948 for the linear model and 0.907 for the forest.

So the model with the worse RMSE ranks the spikes better. Both curves start with a run of real spikes at the top of the ranking, with precision at 1.0 for the first 5 recall steps. The gap between them opens further down, where the forest lets in a non-spike month earlier.

`auprc()` takes `estimate_prob` as its second argument and `positive_class` as its third. Pass `positive_class=` when your labels aren't 0 and 1.

## Gain and lift

A gain chart answers the desk's question directly. Rank months by score, take the top 10%, then 20%, and so on. At each cut, what share of all the spikes have you caught?

Lift is the same curve divided by the share tested. A random ranking has lift 1. A ranking that finds 56% of spikes in the top 10% has lift 5.6.

```python
from py_yardstick.curves import gain_curve, lift_curve

g = gain_curve(spike, pred["forest"], n_bins=10)
l = lift_curve(spike, pred["forest"], n_bins=10)
print(g.attrs["mode"])
print(g.assign(lift=[np.nan] + l["lift"].tolist()).round(2).to_string(index=False))
gl = gain_curve(spike, pred["linear"], n_bins=10)
print("top 20% finds:", {"forest": float(g.loc[g.percent_tested == 20, "percent_found"].iloc[0]),
                         "linear": float(gl.loc[gl.percent_tested == 20, "percent_found"].iloc[0])})
```

```text
classification
 n  n_events  percent_tested  percent_found  lift
 0       0.0             0.0           0.00   NaN
 9       9.0            10.0          56.25  5.62
18      14.0            20.0          87.50  4.38
27      15.0            30.0          93.75  3.12
36      15.0            40.0          93.75  2.34
45      16.0            50.0         100.00  2.00
54      16.0            60.0         100.00  1.67
63      16.0            70.0         100.00  1.43
72      16.0            80.0         100.00  1.25
81      16.0            90.0         100.00  1.11
90      16.0           100.0         100.00  1.00
top 20% finds: {'forest': 87.5, 'linear': 93.75}
```

In the top 10% of months, which is 9 months, the forest catches 9 spikes, or 56.25% of the 16. Lift there is 5.62. By the top 20% it has 14 of 16 (87.5%), and by 50% it has all of them.

The last line compares the two models at the 20% cut: 87.5% for the forest and 93.75% for the linear model. In months, that's 15 spikes against 14 among the 18 months each model ranks highest.

![Precision-recall curves for the linear model and the forest on the 16 spike months, and the cumulative gain chart against a random ranking, drawn from pr_curve() and gain_curve()](../images/ch79_spike_ranking.png)

*Left: both rankings hold precision at 1.0 for the first 11 of 16 spikes, then the forest gives it up sooner. Right: the two gain curves track each other to the top 10%, then the linear model is slightly ahead.*

Gain and lift also work for a plain regression. With `mode="regression"`, `percent_found` is the share of the outcome's total that sits in the top-ranked months. `mode="auto"` picks classification for a binary truth and regression otherwise, so you'd see the difference only if you pass a numeric truth with more than 2 values.

```python
gr = gain_curve(y, pred["forest"], mode="regression", n_bins=5)
print(gr.attrs["mode"])
print(gr.round(1).to_string(index=False))
print(gain_curve(y, pred["linear"], mode="regression", n_bins=5)["percent_found"].round(1).tolist())
print(lift_curve(y, pred["forest"], mode="regression", n_bins=5)["lift"].round(2).tolist())
```

```text
regression
 n  n_events  percent_tested  percent_found
 0       0.0             0.0            0.0
18     137.0            20.0           34.0
36     218.9            40.0           54.4
54     290.1            60.0           72.0
72     353.3            80.0           87.7
90     402.7           100.0          100.0
[0.0, 34.6, 54.4, 73.0, 89.1, 100.0]
[1.7, 1.36, 1.2, 1.1, 1.0]
```

The column is still called `n_events`, but here it's the running sum of the price. The top 20% of months by predicted price hold 34.0% of the total price for the forest, and 34.6% for the linear model. A random ranking would hold 20%. The total price isn't a physical quantity, so use this form as a loose check on whether the ranking sorts big from small. It makes no dollar claim.

`gain_curve()` and `lift_curve()` raise a `ValueError` if the total is not positive: no events for a classification, or a non-positive sum of truth for a regression. A price spread that goes negative isn't a fit for the regression form.

## The 7 plots

`py_visualize` wraps each curve in a Plotly figure. All of them take a `theme=` and `height=`, and they return a `go.Figure`.

| Plot | Takes | Draws |
|---|---|---|
| `plot_rec(truth, estimate, error="absolute")` | truth, one estimate or a dict of them | REC curve per model, area over the curve in the legend |
| `plot_rroc(truth, estimate)` | same | RROC curve per model, plus a marker at shift 0 |
| `plot_halfnormal(x, n_sim=99, seed=None, level=0.95)` | residuals or a fit | points, median and the envelope, coloured by inside or outside |
| `plot_pr(truth, prob, positive_class=1)` | truth, one score or a dict | PR curve per model, dashed prevalence line |
| `plot_gain(truth, estimate, positive_class=1, mode="auto", n_bins=None)` | same | gain per model, random diagonal, perfect ranking |
| `plot_lift(truth, estimate, ..., n_bins=10)` | same | lift per model, with a lift = 1 line |
| `plot_ecdf_residuals(residuals)` | residuals | the 2 sides of the residual ECDF |

Pass a dict `{model_name: estimate}` to overlay models. That's why `pred` is a dict. A single array draws one curve named `model`.

Note the default of `n_bins`: `plot_lift` uses 10 (deciles), `plot_gain` uses none (every observation). Pass the same value to both if you want their points to line up.

```python
import os, tempfile, matplotlib
matplotlib.use("Agg")
from py_visualize import (plot_rec, plot_rroc, plot_halfnormal, plot_pr, plot_gain,
                          plot_lift, plot_ecdf_residuals)

figs = {
    "rec": plot_rec(y, pred),
    "rroc": plot_rroc(y, pred),
    "halfnormal": plot_halfnormal(lin, n_sim=199, seed=1),
    "pr": plot_pr(spike, pred),
    "gain": plot_gain(spike, pred, n_bins=10),
    "lift": plot_lift(spike, pred),
    "ecdf": plot_ecdf_residuals(resid["linear"]),
}
outdir = tempfile.mkdtemp()
for key, fig in figs.items():
    fig.write_html(os.path.join(outdir, f"{key}.html"))
    print(f"{key:10s} traces {len(fig.data)}  title {fig.layout.title.text!r}")
print([t.name for t in figs["rec"].data])
```

```text
rec        traces 2  title 'REC curve'
rroc       traces 4  title 'RROC curve'
halfnormal traces 4  title 'Half-normal plot (coverage 51%)'
pr         traces 2  title 'Precision-recall curve'
gain       traces 4  title 'Cumulative gain'
lift       traces 2  title 'Cumulative lift'
ecdf       traces 2  title 'Two-sided residual ECDF'
['linear (AOC=0.814)', 'forest (AOC=0.67)']
```

The halfnormal title carries the coverage (51%), and the legend of `plot_rec` carries each model's area over the curve. `plot_gain` has 4 traces: the 2 models, the random diagonal and the perfect ranking. `plot_rroc` has 4 because each model adds a line and a marker for its shift-0 point.

The block writes each figure to HTML in a temporary directory, so it needs no image library. In a notebook, show the figure with `fig.show()`.

Two cautions on the plots. First, `plot_halfnormal` takes a fit or an array, and for an array it standardizes, so the plotted residual scale is in standard deviations whatever your price unit is. Second, `plot_pr` computes prevalence by comparing `truth` to `positive_class`, so with a label other than 1 you have to pass it to the plot too.

## Influence: which training months pull the fit

The curves above judge predictions on new months. The last diagnostic looks the other way, at the training months themselves. An influential month is one where removing it would move the fit. 3 quantities describe that:

- **Hat value** (the `leverage` column) is how unusual the month's inputs are. It's the diagonal of the hat matrix, and it sums to the number of coefficients.
- **Studentized residual** is the residual scaled by a standard deviation that leaves the month out.
- **Cook's distance** combines both: a month matters when it is unusual in its inputs and badly fitted.

A linear fit computes all 3 as part of `extract_outputs()`. They're added to the `outputs` frame as `leverage`, `cooks_d` and `student_resid`, on training rows only.

`influence_outliers()` flags a training row when any active rule fires: Cook's distance above `4/n` by default, `|student_resid|` above 3, and optionally the hat value above a threshold. It accepts a fit or an `outputs` frame.

```python
from py_parsnip.utils.influence import influence_outliers

outputs, coefs, stats = lin.extract_outputs()
print([c for c in outputs.columns if c in ("leverage", "cooks_d", "student_resid")])
print(outputs[["leverage", "cooks_d", "student_resid"]].describe().round(3).loc[["mean", "max"]])
flagged = influence_outliers(lin)
print(len(flagged), "of", (outputs["split"] == "train").sum(), "training months flagged")
show = flagged.assign(month=flagged["date"].dt.strftime("%Y-%m"))
print(show[["month", "actuals", "fitted", "leverage", "cooks_d", "student_resid",
            "flag_cooks", "flag_resid"]].head(5).round(3).to_string())
```

```text
['leverage', 'cooks_d', 'student_resid']
      leverage  cooks_d  student_resid
mean     0.033     0.01          0.010
max      0.087     0.42          5.161
7 of 150 training months flagged
       month  actuals  fitted  leverage  cooks_d  student_resid  flag_cooks  flag_resid
108  2014-01   11.138   6.396     0.085    0.420          5.161        True        True
84   2012-01   11.675   6.876     0.048    0.225          5.112        True        True
72   2011-01   10.917   6.849     0.053    0.179          4.239        True        True
83   2011-12    9.819   7.088     0.059    0.092          2.763        True       False
107  2013-12    9.219   6.361     0.043    0.071          2.873        True       False
```

7 of the 150 training months are flagged. The top one is January 2014, with a Cook's distance of 0.420 and a studentized residual of 5.161: the actual price was $11.14 and the model fitted $6.40.

All of the top 3 are Januaries, and they're the same 3 months the half-normal plot put at the top (observations 72, 84 and 108). That agreement is the point of using both views. The half-normal plot says the residuals have a fat tail. The influence table names the months.

The flagged frame has the `flag_cooks`, `flag_resid` and `flag_leverage` columns, sorted by descending Cook's distance, with the original index kept so you can join back to the training data. A row flagged only on Cook's distance (December 2011 here) is mildly unusual. A row flagged on both is the one to look at first.

Flagging a month isn't a reason to drop it. These months are the cold-and-tight premium the generator put in on purpose. A model that treats them as noise will miss the next real one.

### Rebuilding the columns

The columns come from 3 helpers you can call yourself. `hat_values_from_design()` gives the hat values from a design matrix. `ols_influence()` turns hat values and residuals into Cook's distance and studentized residuals by the closed-form leave-one-out identities, with no refitting. `append_influence_columns()` writes them into an `outputs` frame, with NaN on every non-training row.

This matters when your model has no built-in influence columns. A forest doesn't, and `influence_outliers()` says so instead of returning nothing.

```python
from py_parsnip.utils.influence import (hat_values_from_design, ols_influence,
                                        append_influence_columns, influence_outliers)

X = train[["hdd", "storage_gap", "lng", "oil"]].to_numpy()
h = hat_values_from_design(X)
infl = ols_influence(h, outputs.loc[outputs["split"] == "train", "residuals"].to_numpy())
bare = outputs.drop(columns=["leverage", "cooks_d", "student_resid"])
rebuilt = append_influence_columns(bare.copy(), infl)
print(round(h.sum(), 3), np.allclose(rebuilt["cooks_d"], outputs["cooks_d"], equal_nan=True),
      np.allclose(rebuilt["student_resid"], outputs["student_resid"], equal_nan=True))
print(len(influence_outliers(rebuilt, cooks_threshold="4/n", resid_threshold=3.0)),
      len(influence_outliers(rebuilt, cooks_threshold=None, resid_threshold=None,
                             leverage_threshold="2p/n")))
try:
    influence_outliers(forest)
except ValueError as exc:
    print("forest:", str(exc)[:60])
```

```text
5.0 True True
7 5
forest: rand_forest fit (engine 'sklearn') has no influence columns
```

The hat values sum to 5.0: the intercept plus 4 predictors. The rebuilt columns equal the ones the fit produced (`True True`).

The 2 counts show the rules are separate. The default rules flag 7 months. Turning off the other rules and using only `leverage_threshold="2p/n"` flags 5 months, a different set, because a high hat value and a large residual are different things. A month with unusual inputs can still fit well.

The last line is the guard for the forest: asked for influence columns it doesn't have, `influence_outliers()` raises a `ValueError` that names the engines that produce them. Don't compute the linear hat matrix and attach it to a forest. The numbers would run and mean nothing for that model.

### The influence plot

`plot_influence()` puts the hat value on the x axis, the studentized residual on the y axis, and sizes each bubble by Cook's distance. Reference lines mark the residual cut-offs and the hat-value cut-off (`2p/n` by default). Flagged rows get their own trace.

```python
from py_visualize import plot_influence

fig = plot_influence(lin)
print([t.name for t in fig.data], fig.layout.title.text)
print(len(fig.data[0].x), len(fig.data[1].x))
```

```text
['Observations', "Flagged (Cook's D / |resid|)"] Influence plot (bubble area ~ Cook's distance)
143 7
```

There are 143 ordinary points and 7 flagged ones. The `leverage_threshold` argument only draws the vertical reference line. Flagging uses the Cook's and residual rules.

![Influence plot of hat value against studentized residual for the 150 training months, bubble area proportional to Cook's distance, flagged months in red; redrawn in matplotlib from the trace data of plot_influence()](../images/ch79_influence.png)

*Redrawn from the `plot_influence()` trace data. The three Januaries sit at the top, well above the +3 line; the months with the highest hat values fit well and are not flagged.*

## Reading the curves together

| Question | Curve | Function | What a good answer looks like |
|---|---|---|---|
| How often is the miss within my tolerance? | REC | `rec_curve()` | Climbs fast at the tolerance you care about |
| Which way does it miss? | RROC | `rroc_curve()` | Over and under totals close to each other |
| Are the errors believable? | Half-normal | `halfnormal()` | Most points inside the envelope |
| Is anything left in the residuals? | Trend | `trend_score()` | Correlation near 0, large p-value |
| Are misses symmetric? | ECDF | `ecdf_residuals()` | The two sides match |
| Does it rank the spikes first? | PR, gain, lift | `pr_curve()`, `gain_curve()`, `lift_curve()` | High average precision, lift well above 1 at the top |
| Which training months drive the fit? | Influence | `influence_outliers()` | Few flags, each one explained |

On this data the picture is consistent. The forest has the smaller average miss and the better mid-range hit rate. Its residuals carry a trend against the storage gap, and the linear model ranks spikes slightly better. Neither model is clearly the one to deploy. Which to prefer depends on whether you act on the level or on the ranking.

## When the curves mislead

**One holdout, 90 months.** Every curve above comes from one split. With 16 spike months, one month moving rank changes average precision in the second decimal. Treat gaps of 0.04 in AUPRC as small until you repeat the comparison on other folds. Chapter 13 covers the metric functions you'd run on each fold.

**Ties in the ranking.** Gain and lift sort with a stable order. If a model gives many months the same score, as a shallow tree does, the curve depends on the input order within each tie.

**The spike cut is a choice.** Moving the cut from the 90th to the 95th percentile changes the prevalence, the PR floor, and possibly which model wins. State the cut next to every curve.

**Overlapping or serial data.** The half-normal envelope assumes independent normal errors. Monthly gas prices are autocorrelated, so a model that passes the envelope can still have dependent errors. `trend_score()` against time catches only a monotone drift.

**REC and RROC ignore the cost of a miss.** Both treat the dollar as the loss. If a missed spike costs 10 times a missed shoulder month, none of these curves prices that. Chapter 34 covers evaluating by the decision.

**Influence is a training-set tool.** It tells you which fitted months matter. It says nothing about next January's forecast. It also only exists for the linear and GLM engines.

## Summary

- `rec_curve()` and `rec_aoc()` give the share of months within each tolerance, and the area over the curve equals the mean error
- `rroc_curve()` and `rroc_aoc()` split the error by sign and show what a bias shift would buy
- `halfnormal()`, `trend_score()` and `ecdf_residuals()` check residual shape, trend and symmetry
- A binary spike target turns the model into a ranker: `pr_curve()`, `auprc()`, `gain_curve()` and `lift_curve()` score the ranking and not the level
- The 7 `py_visualize` plots take a dict of models to overlay them
- `influence_outliers()` names the training months that pull the fit, and `ols_influence()` with `append_influence_columns()` rebuild the columns

Related chapters:

- [Chapter 13: Judging model effectiveness](09-judging-model-effectiveness.md) for the single-number metrics
- [Chapter 34: Evaluating by the decision](49-evaluating-by-the-decision.md) for pricing the cost of a miss
- [Chapter 136: Effect curves](63-sensitivity-effect-curves.md) for how the model responds to its inputs
