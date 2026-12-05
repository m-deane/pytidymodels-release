# Chapter 151: Blending, uncertainty and when a stack loses

Chapter 150 built a stack of 3 gasoline models and printed its scorecard. The scorecard says the stack beats every member. The 52 held-out weeks say the boosted model alone was better.

So which one do you ship? And whatever you ship, how wide should the band around next week's pump price be?

If you have to act on the result, here's the short version.

Judge a stack only on weeks its meta-learner never saw, because `compare_to_candidates()` scores it on the rows it was fitted to. On this year the boosted model wins on rmse (8.214 against 9.081 cents/gal) and the stack wins narrowly on mae. For a band, calibrate a `SimpleEnsemble` on a later window you held back, then check how often the real price lands inside. A `BlendedStack` draws a band too, with `predict(type="pred_int")`.

If you build the model, the rest of the chapter checks the stack fold by fold, finds the week that decides the ranking, sweeps the penalty, works through the split-conformal maths behind `SimpleEnsemble.calibrate()` line by line, measures coverage at 4 levels, and refits before forecasting.

## Learning Objectives

- Explain why `compare_to_candidates()` and `get_metrics()` are in-sample for the meta-learner, and what their warning means
- Estimate a stack's out-of-sample error by refitting its meta-learner fold by fold
- Compare the stack, the equal-weight mean and the best member on the held-out year, and find which weeks decide the ranking
- Trace how `penalty` and `mixture` move the weights and the held-out error
- Build split-conformal intervals with `SimpleEnsemble.calibrate()` and `predict(type="pred_int")`, and compute the half-width by hand from `get_calibration_residuals()`
- Measure coverage with `interval_coverage()`, refit with `refit()` and forecast with `forecast()`
- Draw a band for a `BlendedStack` with `predict(type="pred_int")` and compare it with one built by hand from out-of-fold residuals

## The scenario

The data are **synthetic**: every column comes from a seeded random number generator, so each number in this chapter reruns exactly. Nothing here is a real pump price.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from Brent, the RBOB crack, US gasoline stocks, refinery utilisation and demand. Below 222 million bbl of stocks a convex tight-stock premium kicks in, which the linear model can't bend to. The first 208 weeks are `train` and the last 52 are `test`.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest, boost_tree
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(1307)
n = 260                                                              # 5 years of weekly data
week = pd.date_range("2020-01-06", periods=n, freq="W-MON")
season = np.sin(2 * np.pi * (np.arange(n) - 10) / 52.0)              # peaks in the driving season
brent = 72.0 + 8.0 * np.sin(np.arange(n) / 23.0) + rng.normal(0, 3.0, n)   # Brent, $/bbl
crack = 22.0 + 9.0 * season + rng.normal(0, 3.0, n)                  # RBOB crack, $/bbl
stocks = 232.0 - 12.0 * season + rng.normal(0, 6.0, n)               # US gasoline stocks, million bbl
util = np.clip(90.0 + 3.0 * season + rng.normal(0, 2.0, n), 78, 97)  # refinery utilisation, %
demand = 8.9 + 0.5 * season + rng.normal(0, 0.15, n)                 # gasoline demand, million b/d
retail = (95.0 + 2.38 * brent + 1.9 * crack - 0.35 * (stocks - 232.0)
          + 1.4 * np.clip(222.0 - stocks, 0, None) ** 1.5               # tight-stock premium
          - 1.2 * (util - 90.0) + rng.normal(0, 4.0, n))                # retail gasoline, cents/gal
gasoline = pd.DataFrame({"week": week, "retail": retail, "brent": brent, "crack": crack,
                         "stocks": stocks, "util": util, "demand": demand})
units = {"brent": "$/bbl", "crack": "$/bbl", "stocks": "million bbl", "util": "%",
         "demand": "million b/d", "retail": "cents/gal"}

train, test = gasoline.iloc[:208].copy(), gasoline.iloc[208:].copy()  # last 52 weeks held out
formula = "retail ~ brent + crack + stocks + util + demand"
specs = {"linear": linear_reg(),
         "forest": rand_forest(trees=300, min_n=5).set_mode("regression"),
         "boost": boost_tree(trees=300, tree_depth=3, learn_rate=0.05).set_mode("regression")}
fits = {name: workflow().add_formula(formula).add_model(spec).fit(train) for name, spec in specs.items()}
folds = vfold_cv(train, v=5, seed=1307)
wf_set = WorkflowSet.from_cross(formulas=[formula], models=specs)
print(gasoline.shape, len(train), len(test), len(folds))
print(gasoline[["retail", "brent", "stocks"]].describe().round(1).loc[["mean", "min", "max"]])
```

```text
(260, 7) 208 52 5
      retail  brent  stocks
mean   311.9   72.4   232.3
min    248.0   60.2   206.9
max    414.0   85.4   255.7
```

The stack is rebuilt exactly as in Chapter 150: out-of-fold predictions from `fit_resamples` (they carry the outcome), one candidate per model and the default blend. This block refits 15 models, so it's the slowest in the chapter.

```python
import warnings
from py_tune import fit_resamples
from py_stacks import stacks, SimpleEnsemble

res = {n: fit_resamples(workflow().add_formula(formula).add_model(s), resamples=folds,
                        control={"save_pred": True}) for n, s in specs.items()}
cands, st = {}, stacks()
for n in specs:
    d = res[n].collect_predictions()
    cands[n] = pd.DataFrame({".pred": d[".pred"].values, "actual": d["retail"].values,
                             ".fold": d[".resample"].values})
    st = st.add_candidates(cands[n], name=n, fitted_models={n: fits[n]})
blended = st.blend_predictions()
truth = cands["linear"]["actual"]                       # the outcome, in out-of-fold order
print(blended.get_model_weights().round(3))
```

```text
         model  weight  contribution_pct
0        boost   0.579            54.395
1       linear   0.319            29.970
2       forest   0.166            15.635
3  (Intercept) -20.006               NaN
```

## The stack's own scorecard

In plain terms: the stack's weights were chosen to fit 208 rows of out-of-fold predictions as closely as possible. Scoring it on those same 208 rows is marking your own homework.

### Worked example 1: the in-sample scoreboard

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    board = blended.compare_to_candidates()
print(board.round(3))
print(len(caught), "warnings:", caught[0].message)
print(blended.get_metrics().round(3))
```

```text
      model   rmse    mae  r_squared
0  Ensemble  6.754  4.788      0.932
3     boost  7.387  5.152      0.919
2    forest  8.885  6.559      0.883
1    linear  8.939  6.226      0.881
2 warnings: get_metrics() / compare_to_candidates() report in-sample meta-learner performance. Use a held-out validation set for unbiased estimates.
      metric  value
0       rmse  6.754
1        mae  4.788
2  r_squared  0.932
```

The same warning fires twice because `compare_to_candidates()` warns and then calls `get_metrics()`, which warns again. Both read the meta-features with `_prepare_meta_features()` and score `meta_learner.predict()` on them (stacks.py:922-1010).

The table mixes 2 kinds of number.

Each member row scores that model's out-of-fold predictions, so boost's 7.387 is a fair cross-validated estimate. The `Ensemble` row scores a meta-learner on the rows it was fitted to. Sorting them together flatters the stack.

### Worked example 2: scoring the meta-learner on rows it never saw

You can get a fair number for the stack from the same 208 rows. Refit the meta-learner 5 times, each time leaving out one fold's rows, and predict the rows left out. `blended.meta_learner` is the fitted sklearn `ElasticNet`, and `meta_columns` is the column order it was trained on.

```python
from sklearn.base import clone

X = pd.DataFrame({n: cands[n][".pred"].values for n in blended.meta_columns})
y_oof, fold = truth.to_numpy(), cands["linear"][".fold"].to_numpy()
stack_oof = np.empty(len(y_oof))
for f in np.unique(fold):
    meta = clone(blended.meta_learner).fit(X[fold != f], y_oof[fold != f])
    stack_oof[fold == f] = meta.predict(X[fold == f])
print(type(blended.meta_learner).__name__, blended.meta_columns)
print("stack, meta-learner out of fold:", round(float(np.sqrt(np.mean((y_oof - stack_oof) ** 2))), 3))
print("boost, out of fold:", round(float(np.sqrt(np.mean((y_oof - X["boost"]) ** 2))), 3))
```

```text
ElasticNet ['linear', 'forest', 'boost']
stack, meta-learner out of fold: 7.123
boost, out of fold: 7.387
```

The in-sample 6.754 becomes 7.123 once the meta-learner has to predict rows it didn't fit. That's still better than boost's 7.387 on the training years. On the evidence available at fit time, stacking looked like the right call.

> **Note:** This check only refits the meta-learner. The members' predictions were already out of fold, so the members don't need refitting. A fully nested version would also tune the penalty inside each fold, which Chapter 150's defaults don't do.

## The held-out year

Now the 52 held-out weeks. In plain terms: this is the closest thing to next year you have.

### Worked example 3: every candidate on the held-out weeks

```python
from py_yardstick import rmse, mae, r_squared

def score(y, p):
    y, p = pd.Series(np.asarray(y)), pd.Series(np.asarray(p))
    return [rmse(y, p)["value"].iloc[0], mae(y, p)["value"].iloc[0], r_squared(y, p)["value"].iloc[0]]

y_test = test["retail"].to_numpy()
preds = {n: f.predict(test)[".pred"].to_numpy() for n, f in fits.items()}
preds["mean"] = SimpleEnsemble(models=fits).predict(test)[".pred"].to_numpy()
preds["median"] = SimpleEnsemble(models=fits, type="median").predict(test)[".pred"].to_numpy()
preds["stack"] = blended.predict(test)[".pred"].to_numpy()
held = pd.DataFrame({n: score(y_test, p) for n, p in preds.items()},
                    index=["rmse", "mae", "r_squared"]).T
held["bias"] = [float(np.mean(y_test - p)) for p in preds.values()]
print(held.round(3).sort_values("rmse"))
```

```text
          rmse    mae  r_squared   bias
boost    8.214  5.441      0.905  1.008
stack    9.081  5.373      0.884  1.106
mean    10.170  5.413      0.854  0.033
median  11.050  6.007      0.828  0.247
forest  11.585  6.499      0.810 -1.098
linear  12.625  7.315      0.775  0.189
```

Boost wins on rmse by 0.867 cents/gal. The stack wins on mae, by 0.068. Both statements are true, and which one matters depends on how your desk pays for errors: rmse punishes a few big misses, mae treats every cent the same.

The stack still beats the equal-weight mean by more than a cent of rmse, and the mean beats 2 of its 3 members.

So averaging helped. Learned weights helped more. Neither beat the best model.

![Two bar charts of RMSE in cents/gal. Left, the 208 training weeks: the stack scored on its own fitting rows 6.75, the stack with the meta-learner out of fold 7.12, boost 7.39, forest 8.89 and linear 8.94. Right, the 52 held-out weeks: boost 8.21, stack 9.08, equal-weight mean 10.17, forest 11.58, linear 12.63.](../images/ch71_scorecard_vs_heldout.png)

### Worked example 4: which weeks decide it

A gap of 0.867 in rmse over 52 weeks could come from every week or from one. Check.

```python
err = pd.DataFrame({"week": test["week"].dt.date.values, "retail": y_test.round(1),
                    "stocks": test["stocks"].round(1).values})
for n in ["boost", "stack", "mean"]:
    err[n] = (y_test - preds[n]).round(1)
print(err.reindex(err["stack"].abs().sort_values(ascending=False).index).head(3).to_string(index=False))
print("training stocks min", round(train["stocks"].min(), 2), "| training retail max", round(train["retail"].max(), 1))

quarter = np.repeat(["Q1", "Q2", "Q3", "Q4"], 13)
keep = (test["week"] != pd.Timestamp("2024-06-17")).to_numpy()
tab = pd.DataFrame({n: [rmse(pd.Series(y_test[quarter == q]), pd.Series(preds[n][quarter == q]))["value"].iloc[0]
                        for q in ["Q1", "Q2", "Q3", "Q4"]] for n in ["boost", "stack", "mean"]},
                   index=["Q1", "Q2", "Q3", "Q4"])
tab.loc["without 2024-06-17"] = [rmse(pd.Series(y_test[keep]), pd.Series(preds[n][keep]))["value"].iloc[0]
                                 for n in ["boost", "stack", "mean"]]
print(tab.round(3))
```

```text
      week  retail  stocks  boost  stack  mean
2024-06-17   414.0   206.9   41.3   46.4  52.6
2024-05-06   389.5   209.7   14.5   24.4  33.1
2024-08-05   307.8   218.4  -17.0  -16.1 -15.2
training stocks min 209.26 | training retail max 393.5
                     boost   stack    mean
Q1                   4.051   3.905   4.111
Q2                  13.329  15.328  18.075
Q3                   7.364   6.902   6.791
Q4                   4.646   5.662   4.899
without 2024-06-17   5.939   6.475   7.160
```

One week, 2024-06-17, has stocks at 206.9 million bbl. That's below anything in training (209.26), and the premium there pushes retail to 414.0 cents/gal, above the training maximum of 393.5. Boost, the stack and the mean all undershoot it by 41 cents or more.

![Grouped bars of held-out RMSE by quarter for boost, the stack and the equal-weight mean, plus a group for the year without the 2024-06-17 week. The second quarter is far higher than the others, at 13.3, 15.3 and 18.1.](../images/ch71_rmse_by_quarter.png)

*The table above as bars. The stack is lower than boost in the first and third quarters only, and the second quarter dominates every model.*

On that week boost misses by least of the 3 members: 41.3 cents, against 54.0 for forest and 62.3 for linear. The stack gives 0.319 of its weight to the straight line, which can't bend to the premium at all, and 0.166 to forest, so it misses by 5 cents more than boost. The stack wins Q1 and Q3, and loses the tight-stock spring.

Drop that week and boost still wins (5.939 against 6.475). So the ranking survives losing its worst week, but the size of the gap depends heavily on it. On another year with no stock squeeze, the stack could easily come out ahead.

![Top, absolute error by week over the held-out year for boost, the stack and the equal-weight mean; all three spike on 2024-06-17, where the error is 41 to 53 cents/gal. Bottom, US gasoline stocks over the same weeks, with the 222 million bbl premium threshold and the training minimum of 209.26 marked; the spike week sits below that minimum.](../images/ch71_squeeze_week_errors.png)

## Shrinking the weights

`penalty` is ElasticNet's `alpha` and `mixture` is its `l1_ratio`. With \(m\) out-of-fold rows, member predictions \(x_{ik}\) and outcome \(y_i\), the meta-learner solves

\[
\min_{w_0,\,w \ge 0}\; \frac{1}{2m}\sum_{i=1}^{m}\Big(y_i - w_0 - \sum_k w_k x_{ik}\Big)^2
+ \lambda\Big(\rho\,\lVert w\rVert_1 + \tfrac{1-\rho}{2}\lVert w\rVert_2^2\Big),
\]

with \(\lambda\) = `penalty`, \(\rho\) = `mixture` and the \(w \ge 0\) constraint from `non_negative=True` (sklearn's `positive=True`, stacks.py:366-373). The intercept \(w_0\) is never penalised.

### Worked example 5: a penalty sweep

```python
rows = []
for pen in [0.0001, 0.01, 1.0, 10.0, 100.0, 1000.0]:
    b = st.blend_predictions(penalty=pen)
    w = b.get_model_weights().set_index("model")["weight"]
    rows.append({"penalty": f"{pen:g}", "boost": w["boost"], "linear": w["linear"], "forest": w["forest"],
                 "intercept": w["(Intercept)"],
                 "test_rmse": rmse(test["retail"], b.predict(test)[".pred"])["value"].iloc[0]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
for mix in [0.0, 0.5]:
    b = st.blend_predictions(penalty=10.0, mixture=mix)
    w = b.get_model_weights().set_index("model")["weight"].round(3)
    print(mix, w.to_dict(), round(rmse(test["retail"], b.predict(test)[".pred"])["value"].iloc[0], 3))
```

```text
penalty  boost  linear  forest  intercept  test_rmse
 0.0001  0.579   0.319   0.166    -20.012      9.081
   0.01  0.579   0.319   0.166    -20.006      9.081
      1  0.583   0.319   0.159    -19.144      9.077
     10  0.626   0.322   0.087    -10.948      9.040
    100  0.606   0.260   0.000     41.937     10.302
   1000  0.000   0.000   0.000    314.014     28.631
0.0 {'boost': 0.493, 'linear': 0.327, 'forest': 0.249, '(Intercept)': -21.546} 9.31
0.5 {'boost': 0.539, 'linear': 0.324, 'forest': 0.192, '(Intercept)': -17.304} 9.213
```

Up to a penalty of 1 nothing much happens: the predictions are in cents, so the squared-error term dwarfs a penalty that small.

At 10 the lasso starts squeezing forest out, and held-out rmse improves a little to 9.040. At 100 forest is gone, the weights shrink so far that the intercept has to carry 41.9 cents, and rmse jumps to 10.302. At 1000 every weight is 0 and the stack predicts the training mean, 314.0, for every week.

No penalty on the sweep gets the stack below boost's 8.214. Picking 10 because it scored best on `test` would also spend the held-out year on tuning, and then you'd need another held-out year to report.

Moving toward ridge (`mixture=0.0`) spreads weight back onto forest and costs about 0.3 cents.

![Left, the three meta-learner weights against the penalty on a log scale from 0.0001 to 1000: flat to a penalty of 1, forest reaching zero at 100, everything zero at 1000. Right, the held-out RMSE of the stack against the same penalties on a log axis, always above the dashed line for boost alone at 8.21.](../images/ch71_penalty_sweep.png)

> **Tip:** `blend_predictions()` fits exactly the one `penalty` you pass. To compare penalties without touching `test`, run the fold-by-fold check from worked example 2 once per penalty and keep the lowest out-of-fold rmse.

## Intervals from calibration residuals

In plain terms: look at how far off the ensemble was on weeks it hadn't seen, find the miss size that covers 90% of those weeks, and draw that distance either side of every new forecast.

`SimpleEnsemble.predict(type="pred_int", alpha=)` adds `.pred_lower` and `.pred_upper`. Where the residuals come from is the whole story.

### Worked example 6: in-sample residuals, then calibrated ones

Without `calibrate()`, `get_calibration_residuals()` falls back to the ensemble's in-sample training residuals from each member's `extract_outputs()`.

```python
from py_yardstick import interval_coverage, interval_width
from py_stacks.stacks import _conformal_abs_quantile

ens = SimpleEnsemble(models=fits)
import textwrap
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pi_in = ens.predict(test, type="pred_int", alpha=0.1)
print(textwrap.fill(str(caught[0].message), 90))
print(pi_in.head(3).round(2))
print(len(ens.get_calibration_residuals()), "in-sample residuals, half-width",
      round(float((pi_in[".pred_upper"] - pi_in[".pred"]).iloc[0]), 2))
y_s = test["retail"].reset_index(drop=True)
print(interval_coverage(y_s, pi_in[".pred_lower"], pi_in[".pred_upper"])["value"].iloc[0].round(3))
```

```text
Prediction intervals use the members' in-sample training residuals because calibrate() has
not been called. In-sample residuals are smaller than out-of-sample errors, so these bands
under-cover. Call calibrate(holdout) with weeks the members were not trained on.
    .pred  .pred_lower  .pred_upper
0  286.82       280.90       292.73
1  305.66       299.74       311.57
2  303.81       297.89       309.72
208 in-sample residuals, half-width 5.92
0.788
```

A 90% band that holds 78.8% of the held-out weeks. In-sample residuals are too small, because the forest and boost members have partly memorised their training rows, and the `UserWarning` above says so every time the fallback is used.

The fix is to hold a window back. Fit the members on weeks 1 to 156, and let `calibrate()` store the ensemble's residuals on weeks 157 to 208:

```python
early, calib = train.iloc[:156], train.iloc[156:]
early_fits = {n: workflow().add_formula(formula).add_model(s).fit(early) for n, s in specs.items()}
ens_early = SimpleEnsemble(models=early_fits)
hw_before = _conformal_abs_quantile(ens_early.get_calibration_residuals(), 0.1)
ens_cal = ens_early.calibrate(calib)
print(ens_cal is ens_early, len(ens_cal.get_calibration_residuals()), "calibration residuals")
pi_cal = ens_cal.predict(test, type="pred_int", alpha=0.1)
print("half-width before", round(hw_before, 2), "after", round(float((pi_cal[".pred_upper"] - pi_cal[".pred"]).iloc[0]), 2))
print(interval_coverage(y_s, pi_cal[".pred_lower"], pi_cal[".pred_upper"])["value"].iloc[0].round(3),
      interval_width(pi_cal[".pred_lower"], pi_cal[".pred_upper"])["value"].iloc[0].round(2))
```

```text
False 52 calibration residuals
half-width before 6.21 after 10.94
0.846 21.88
```

The band nearly doubles, from 6.21 to 10.94 cents either side, and coverage rises to 84.6%. That's closer to 90% and still short of it.

> **Note:** `calibrate()` returns a new ensemble, the way `refit()` does, and leaves the one you called it on alone (`ens_cal is ens_early` is `False`). Keep the return value: `ens = ens.calibrate(holdout)`. A call whose result you drop calibrates nothing. If 2 parts of a notebook share one ensemble, calibrating in one place no longer changes the other's intervals.

### Worked example 7: the half-width by hand

Let \(r_1, \dots, r_n\) be the calibration residuals and \(\alpha\) the two-sided tail. Standard split conformal sets

\[
k = \lceil (n+1)(1-\alpha) \rceil, \qquad \hat q = \text{the } k\text{-th smallest of } |r_1|, \dots, |r_n|,
\]

and the band \(\hat y \pm \hat q\) covers a new exchangeable point with probability at least \(1-\alpha\). When \(k > n\) the standard band is infinite.

`_conformal_abs_quantile` (stacks.py) sorts the absolute residuals and returns the \(k\)-th smallest. Check it on the 52 residuals:

```python
r = ens_cal.get_calibration_residuals()
n_cal, a = len(r), 0.1
k = int(np.ceil((n_cal + 1) * (1 - a)))
abs_sorted = np.sort(np.abs(r))
print(n_cal, k)
print("largest 6 |r|:", abs_sorted[-6:].round(2))
print("k-th smallest:", round(float(abs_sorted[k - 1]), 2),
      "| library:", round(_conformal_abs_quantile(r, a), 2),
      "| plain 0.9 quantile:", round(float(np.quantile(np.abs(r), 0.9)), 2))
for a2 in [0.05, 0.01]:
    k2 = int(np.ceil((n_cal + 1) * (1 - a2)))
    textbook = float(abs_sorted[k2 - 1]) if k2 <= n_cal else np.inf
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lib = round(_conformal_abs_quantile(r, a2), 2)
    print(a2, k2, round(textbook, 2), lib, "| warned" if caught else "")
```

```text
52 48
largest 6 |r|: [ 9.96 10.94 11.2  11.66 15.76 19.29]
k-th smallest: 10.94 | library: 10.94 | plain 0.9 quantile: 9.75
0.05 51 15.76 15.76
0.01 53 inf 19.29 | warned
```

The plain 0.9 quantile (9.75) would undercover; the \((n+1)\) correction is what pushes the band out, to the 48th smallest residual, 10.94. The library returns exactly that.

At \(\alpha = 0.05\) it's the 51st smallest, 15.76. At \(\alpha = 0.01\), \(k = 53 > n\) and the textbook band is infinite. The library returns the largest residual (19.29) and raises a `UserWarning` that the finite-sample coverage guarantee doesn't hold there. With 52 residuals, any \(\alpha\) below \(1/53 \approx 0.019\) is in that regime.

## Coverage on the held-out year

A guarantee from conformal prediction assumes the calibration weeks and the future weeks are exchangeable: the same distribution, in any order. A year with the tightest stocks in the data breaks that.

### Worked example 8: 4 levels, 2 sources of residuals

```python
rows = []
for a2 in [0.05, 0.1, 0.2, 0.5]:
    ins = ens.predict(test, type="pred_int", alpha=a2)
    cal = ens_cal.predict(test, type="pred_int", alpha=a2)
    rows.append({"alpha": a2, "target": 1 - a2,
                 "in_sample_hw": (ins[".pred_upper"] - ins[".pred"]).iloc[0],
                 "in_sample_cov": interval_coverage(y_s, ins[".pred_lower"], ins[".pred_upper"])["value"].iloc[0],
                 "calib_hw": (cal[".pred_upper"] - cal[".pred"]).iloc[0],
                 "calib_cov": interval_coverage(y_s, cal[".pred_lower"], cal[".pred_upper"])["value"].iloc[0]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

```text
 alpha  target  in_sample_hw  in_sample_cov  calib_hw  calib_cov
  0.05    0.95         7.891          0.827    15.761      0.962
  0.10    0.90         5.917          0.788    10.940      0.846
  0.20    0.80         4.395          0.712     5.683      0.750
  0.50    0.50         2.109          0.385     2.978      0.558
```

In-sample bands miss their target at every level, by 9 to 12 points. Calibrated bands get close: 96.2% at a 95% target, 84.6% at 90%, 75.0% at 80%, 55.8% at 50%.

On 52 weeks a single miss moves coverage by 1.9 points, so 84.6% against 90% is about 3 weeks short. The calibration window (2023) never saw stocks below 209 million bbl, and the band can't anticipate a squeeze its residuals never contained. Chapter 30 (Quantile intervals vs conformal prediction) covers bands that widen with the inputs, which is what a squeeze calls for.

![Left, the held-out weeks with the in-sample and the calibrated 90% bands around the ensemble mean; the actual price falls outside the calibrated band in 8 weeks, including both squeeze spikes. Right, coverage on the held-out year against the target level for in-sample and calibrated residuals, with the calibrated line close to the diagonal and the in-sample line below it at every level.](../images/ch71_coverage_bands.png)

## Refitting before you forecast

The calibrated members were fitted on 156 weeks. Before forecasting you'd normally refit them on all 208, and `refit()` does that.

### Worked example 9: refit and forecast

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ens_full = ens_cal.refit(train)
print(textwrap.fill(str(caught[0].message), 90))
print(type(ens_full).__name__, ens_full is ens_cal,
      np.allclose(ens_full.get_calibration_residuals(), ens_cal.get_calibration_residuals()))
pi_full = ens_full.predict(test, type="pred_int", alpha=0.1)
print(interval_coverage(y_s, pi_full[".pred_lower"], pi_full[".pred_upper"])["value"].iloc[0].round(3),
      round(rmse(y_s, pi_full[".pred"])["value"].iloc[0], 3))
print(ens_full.forecast(h=3, new_data=test.head(3), alpha=0.1).round(2))
r_now = calib["retail"].to_numpy() - ens_full.predict(calib)[".pred"].to_numpy()
print("calibration-window rmse: stored", round(float(np.sqrt(np.mean(r ** 2))), 2),
      "| refitted members", round(float(np.sqrt(np.mean(r_now ** 2))), 2))
```

```text
refit() carries the calibration residuals of the old members over to the refit ensemble,
so prediction intervals still describe the old members. Pass recalibrate=<hold-out frame>
to calibrate the new members.
SimpleEnsemble False True
0.865 10.17
    .pred  .pred_lower  .pred_upper
0  286.82       275.88       297.76
1  305.66       294.72       316.60
2  303.81       292.87       314.75
calibration-window rmse: stored 5.6 | refitted members 3.43
```

`refit()` returns a new ensemble and leaves the calibrated one alone. Its point forecasts equal `SimpleEnsemble(models=fits)` (the same members fitted on `train`), with rmse 10.17, and the 52 stored residuals carry over, so coverage on the held-out year is 86.5%. The `UserWarning` says what that means: the band still describes the old members.

There's a catch in the last line. The stored residuals came from members that never saw weeks 157 to 208, and they ran 5.6 cents rms.

The refitted members have those weeks in training and miss them by only 3.43. The band keeps its out-of-sample width, which is conservative, but it now describes models that no longer exist. The docstring calls `refit()` the analogue of modeltime's `modeltime_refit()`, and the order is the same: calibrate first, then refit.

To calibrate the refit members themselves you have to hold a window back from them again. `refit(..., recalibrate=)` does that in one call: refit on weeks 1 to 182 and recalibrate on weeks 183 to 208, which the refit members haven't seen.

```python
ens_182 = ens_cal.refit(train.iloc[:182], recalibrate=train.iloc[182:])
pi_182 = ens_182.predict(test, type="pred_int", alpha=0.1)
print(len(ens_182.get_calibration_residuals()), "calibration residuals, half-width",
      round(float((pi_182[".pred_upper"] - pi_182[".pred"]).iloc[0]), 2))
print(interval_coverage(y_s, pi_182[".pred_lower"], pi_182[".pred_upper"])["value"].iloc[0].round(3),
      round(rmse(y_s, pi_182[".pred"])["value"].iloc[0], 3))
```

```text
26 calibration residuals, half-width 12.28
0.885 10.338
```

With only 26 residuals the half-width is 12.28, wider than the 10.94 from 52, and coverage on the held-out year is 88.5% with rmse 10.34 (members fitted on 182 weeks).

`forecast(h=3, new_data=...)` on these formula members returns `.pred` plus the band, with the same 3 values as `predict()` and no `date` column. `SimpleEnsemble.forecast()` inserts a `date` column only when the members' own forecasts return one (stacks.py).

## Intervals on a BlendedStack

`BlendedStack.predict(new_data, type="pred_int", alpha=)` returns `.pred_lower` and `.pred_upper` around the stack's prediction. The half-width is the conformal quantile of cross-fitted meta-learner residuals: the out-of-fold candidate rows are cut into 5 contiguous blocks, and a copy of the meta-learner fitted on the other 4 predicts each block. `forecast(alpha=)` uses the same band, and `calibrate()` residuals take precedence when set. The half-width is constant across rows and horizons.

### Worked example 10: the library's band and one built by hand

```python
sb = blended.predict(test, type="pred_int", alpha=0.1)
print(sb.head(3).round(2))
q_lib = float((sb[".pred_upper"] - sb[".pred"]).iloc[0])
print("library half-width", round(q_lib, 2), "coverage",
      interval_coverage(y_s, sb[".pred_lower"], sb[".pred_upper"])["value"].iloc[0].round(3))
q_stack = _conformal_abs_quantile(y_oof - stack_oof, 0.1)
sp = blended.predict(test)[".pred"]
print("by hand    ", round(q_stack, 2), "coverage",
      interval_coverage(y_s, sp - q_stack, sp + q_stack)["value"].iloc[0].round(3))
```

```text
    .pred  .pred_lower  .pred_upper
0  284.26       273.22       295.31
1  305.13       294.08       316.17
2  303.58       292.53       314.62
library half-width 11.05 coverage 0.904
by hand     11.05 coverage 0.904
```

The hand-built band uses the residuals from worked example 2, which are out of fold for both layers: the members never saw those rows, and neither did the meta-learner that predicted them. The library's residuals are also out of fold for the meta-learner (cross-fitted on 5 contiguous blocks), so on this data the two half-widths agree at 11.05 and both bands cover 90.4% of this year. Before the cross-fit, the library scored one meta-learner on the 208 rows it was fitted to, and its band was narrower (10.18). That gap grows with a flexible meta-learner such as a random forest, which can memorise its training rows.

Treat both with care. The 208 residuals come from 5 different meta-learners and from member fits on 4/5 of the data, while `blended` uses one meta-learner on members fitted to all of it, so they describe a slightly weaker model than the one you deploy. And on 52 weeks one week more or less moves coverage by 1.9 points.

## Choosing between a stack, an average and one model

For the person signing off: on this year, ship the boosted model with a calibrated band, or ship the stack if your desk scores mae. Here's the evidence each way.

| Question | Evidence in this chapter | Points to |
|---|---|---|
| Which wins on training-era cross-validation? | stack 7.123, boost 7.387 out of fold | stack |
| Which wins on the held-out year, rmse? | boost 8.214, stack 9.081, mean 10.170 | boost |
| Which wins on the held-out year, mae? | stack 5.373, mean 5.413, boost 5.441 | stack, barely |
| Does the ranking survive dropping the worst week? | boost 5.939, stack 6.475 | boost |
| Which comes with a band from the library? | both: `SimpleEnsemble` (calibrated) and `BlendedStack` (cross-fitted meta residuals) | either |
| Which needs least maintenance? | 1 model against 3 plus a meta-learner | boost |

A stack earns its place when members make different mistakes and the future looks like the folds. Here all 3 members undershoot the one week below 209 million bbl, and the 2 that miss it worst (linear and forest) carry almost half the stack's weight, so blending averages in a worse answer on exactly the week that matters. Chapter 34 (Evaluating a forecast by the decision it drives) makes the cost of those weeks explicit, and Chapter 29 (When should you trust predictions) covers spotting inputs outside the training range before you forecast.

## Summary

- `compare_to_candidates()` and `get_metrics()` score the meta-learner on its own fitting rows (Ensemble rmse 6.754) and warn twice. The member rows are fair out-of-fold numbers.
- Refitting the meta-learner fold by fold gives a fair stack estimate, 7.123, still ahead of boost's 7.387 out of fold.
- On the 52 held-out weeks boost wins on rmse (8.214 against 9.081) and the stack on mae (5.373 against 5.441). One squeeze week at 206.9 million bbl, outside the training range, sets most of the gap.
- Penalties up to 1 change nothing; 10 drops most of forest (9.040); 100 removes it and the intercept takes 41.9 cents (10.302); 1000 predicts the training mean.
- `SimpleEnsemble.calibrate()` returns a new ensemble with the held-out residuals stored; the original is unchanged. At \(\alpha = 0.1\) it widened the band from 5.92 (in-sample) to 10.94 and coverage from 78.8% to 84.6%.
- `_conformal_abs_quantile` returns the \(k\)-th smallest \(|r|\) with \(k = \lceil (n+1)(1-\alpha)\rceil\), the textbook split-conformal value (10.94 at \(\alpha = 0.1\)). When \(k > n\) it returns the largest residual and warns that the coverage guarantee does not hold.
- `refit()` keeps the stored residuals and warns that the band describes the old members (coverage 86.5%); `refit(..., recalibrate=)` calibrates the refit members instead. `forecast()` on formula members returns no dates. `BlendedStack.predict(type="pred_int")` draws a band from cross-fitted meta-learner residuals; its half-width is 11.05 (coverage 90.4%), the same as a band built by hand from out-of-fold stack residuals.

## Exercises

1. Rerun worked example 2 with `penalty=10.0` for the meta-learner. Does the out-of-fold stack rmse beat 7.123, and would you have picked 10 without looking at `test`?
2. Change the calibration window to the last 26 weeks of `train` (fit members on weeks 1 to 182). What happens to the half-width at \(\alpha = 0.1\) and to coverage? Count how many residuals `_conformal_abs_quantile` has to choose from.
3. Write a function `textbook_q(r, alpha)` that returns the \(k\)-th smallest \(|r|\) and `np.inf` when \(k > n\). Compare it with `_conformal_abs_quantile` for \(\alpha\) in 0.01, 0.05, 0.1 and 0.2 on the 52 residuals. Where do they differ, and what does the library do there instead of returning infinity?
4. Build a weighted `SimpleEnsemble` with `weights={"linear": 0.319, "forest": 0.166, "boost": 0.579}` and `scale_loadings=False`. How far are its predictions from `blended.predict(test)`, and why? (Look at the intercept.)
5. Split the 52 held-out weeks into the 9 with stocks below 222 million bbl and the rest. Compute coverage of the calibrated band on each group. Which group breaks the exchangeability assumption?
6. Replace the `vfold_cv` folds with `time_series_cv(train, date_column="week", initial=104, assess=26)` as in Chapter 150 and repeat worked examples 2 and 3. Do time-ordered folds predict the held-out ranking better than random folds did?
