# Chapter 16: WAPE, Gini, calibration and shared residuals

Chapter 13 scores a model with RMSE, MAE and MAPE. Chapter 14 draws curves, and Chapter 15 tests residuals one model at a time. A handful of `py_yardstick` functions sit between those chapters and haven't been used yet: `wape`, `gini`, `runs_test`, `residual_trend_score`, `cross_model_residual_correlation`, `cross_model_residual_pca`, `pr_auc` and `expected_calibration_error`. This chapter runs each one on real data from the repository and shows where it gives a different answer from the scores you already know.

If you use the model's output, here's the short version. When the actuals contain zeros, MAPE drops those rows and WAPE keeps them, so trust WAPE. Gini only asks whether the model ranks rows in the right order, so a forecast that is 20% too high everywhere keeps its Gini. When three different models leave residuals that correlate above 0.89, swapping one model for another won't fix the error. For a rare event, a trapezoidal PR AUC can rank a forecaster that knows nothing above the real models, so use `auprc` instead.

If you build the model, each section reads the function's source contract, checks it against a hand calculation, and shows the errors and warnings it raises.

## Learning Objectives

- Explain why `mape` and `wape` disagree when the actuals contain zeros, and check the identity WAPE = MAE / mean(|truth|)
- Score a ranking with `gini` and show that it ignores a monotone rescaling that `r_squared` punishes
- Run `runs_test` and `residual_trend_score` on held-out residuals, and explain why `resolve_metric_direction` refuses to rank by a diagnostic
- Find shared errors across models with `cross_model_residual_correlation` and `cross_model_residual_pca`
- Score probability forecasts with `roc_auc`, `pr_auc`, `auprc`, `brier_score` and `expected_calibration_error`, and recognise when each one flatters a model

## The data

The chapter uses two files from the repository's `_md/__data/` folder, the same folder Chapter 13 reads from.

`jodi_crude_production_data.csv` is monthly crude oil production in thousand barrels a day (kb/d) for 49 countries from January 2002 to June 2024, in long format. Many months are recorded as 0. Some of those zeros are real outages: Libya's output collapsed during the 2011 civil war. Others are isolated zeros between normal months, like Iran's August and December 2011 below, which look like months that weren't reported.

`refinery_margins.csv` holds monthly refining margins in $/bbl from 2006 to 2021. Chapter 13 uses its `brent_cracking_nw_europe` margin with Brent, Dubai and WTI prices as predictors, and so does this chapter.

```python
import warnings
import numpy as np, pandas as pd

jodi = pd.read_csv("_md/__data/jodi_crude_production_data.csv", parse_dates=["date"])
wide = jodi.pivot(index="date", columns="country", values="value").sort_index()   # kb/d
print(wide.shape, wide.index.min().date(), wide.index.max().date())
print("months recorded as 0:", int((wide == 0).sum().sum()), "of", int(wide.notna().sum().sum()))
print(wide.loc["2011-01":"2011-12", "Libya"].astype(int).tolist())
print(wide.loc["2011-05":"2011-12", "Iran (Islamic Rep.)"].astype(int).tolist())
```

```text
(270, 49) 2002-01-01 2024-06-01
months recorded as 0: 1944 of 13121
[1487, 1272, 290, 0, 80, 40, 22, 45, 160, 0, 0, 0]
[3575, 3573, 3570, 0, 3581, 3585, 3590, 0]
```

The panel has 270 months and 49 countries, and 1,944 of its 13,121 observed values are zero. Libya went from 1,487 kb/d in January 2011 to zero in April. Iran shows a single zero in August and another in December, with about 3,580 kb/d on either side. A metric that treats a zero as "skip this row" will treat these two cases the same way.

## MAPE drops the zeros, WAPE keeps them

`mape` divides each error by its actual value, so a zero actual can't be scored. The source settles this by excluding rows with `truth == 0` from the mean, with a `UserWarning` that says how many it dropped. `wape` divides the total absolute error by the total absolute actual, `sum(|y - yhat|) / sum(|y|)`, so a zero actual still counts in the numerator. It returns NaN only when every actual is zero.

Take Libya from 2008 to 2015 and two simple forecasts. `naive` is last month's value. `skip_zero` is the last month that wasn't zero, so it always forecasts normal production and never forecasts an outage.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-02"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-02

from py_yardstick import mape, smape, wape, mae

libya = wide["Libya"]
f = pd.DataFrame({
    "truth": libya,
    "naive": libya.shift(1),                                         # last month's value
    "skip_zero": libya.replace(0, np.nan).ffill().shift(1),          # last non-zero month
}).loc["2008":"2015"]
print(len(f), "months,", int((f["truth"] == 0).sum()), "recorded as 0")
for name in ["naive", "skip_zero"]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = mape(f["truth"], f[name])["value"].iloc[0]
    print(f"{name:9s} MAPE {m:5.1f}  sMAPE {smape(f['truth'], f[name])['value'].iloc[0]:5.1f}"
          f"  WAPE {wape(f['truth'], f[name])['value'].iloc[0]:.3f}"
          f"  MAE {mae(f['truth'], f[name])['value'].iloc[0]:6.1f}")
print(caught[0].message)
```

```text
96 months, 25 recorded as 0
naive     MAPE  20.9  sMAPE  20.5  WAPE 0.082  MAE   77.1
skip_zero MAPE  22.9  sMAPE  64.9  WAPE 0.139  MAE  130.3
mape: dropped 25 of 96 rows with zero actual values; the metric was computed on the remaining rows.
```

![Grouped bars for Libya, 2008 to 2015. Left: MAPE, 20.9 for the naive forecast and 22.9 for the forecast that skips zeros. Right: WAPE, 0.082 and 0.139.](../images/ch95_mape_vs_wape.png)

Figure: MAPE, which drops the 25 zero months, puts the two forecasts 2 points apart. WAPE, which keeps those months, puts `skip_zero` about 70% higher.

25 of the 96 months are zero, and MAPE drops all of them. On the 71 months it keeps, the two forecasts look close: 20.9% against 22.9%. Those 71 months are exactly where the two forecasts agree most, because both just repeat a recent non-zero value.

WAPE scores all 96 months, and it shows the gap: 0.082 against 0.139, so `skip_zero` is about 70% worse. sMAPE also separates the forecasts (20.5 against 64.9), because a zero actual against a non-zero forecast scores the maximum of 200 there. MAE agrees with WAPE, and that's no accident.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-03"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-03

err = (f["truth"] - f["skip_zero"]).abs()
print(round(err.sum() / f["truth"].abs().sum(), 3),
      round(mae(f["truth"], f["skip_zero"])["value"].iloc[0] / f["truth"].abs().mean(), 3))
zero = f["truth"] == 0
print("share of skip_zero's absolute error in the zero months:", round(err[zero].sum() / err.sum(), 3))
```

```text
0.139 0.139
share of skip_zero's absolute error in the zero months: 0.466
```

WAPE is MAE divided by the mean absolute actual, so for one series it ranks forecasts exactly as MAE does. Its value is that it has no units, so you can compare it across series of very different size. The last line shows where the gap comes from: 46.6% of `skip_zero`'s total absolute error falls in the 25 zero months that MAPE never sees.

> **Warning:** `mape` warns when it drops zero actuals, and `metric_set` passes the warning through. If you silence warnings in a loop over many series, you also lose the only sign that MAPE was computed on a subset. Use `wape` or `smape` for series that can be zero.

## Gini scores the ranking and ignores the scale

Sometimes you only need the order. A buyer who calls the five largest producers first cares about the ranking, and a bias that scales every forecast by the same factor doesn't change it.

`gini` sorts the rows by `estimate` in decreasing order, with ties kept in input order. It then measures how fast the cumulative share of `truth` rises above the straight line `i/n`, and divides by the same quantity for `truth` sorted by itself. A perfect ranking scores 1, a random one about 0 and a reversed one -1. The docstring says `truth` should be non-negative with a positive total, as production is, for the cumulative-share reading to hold.

Score every country in the last 12 months of the panel with two persistence forecasts: last month (`lag1`) and the same month a year earlier (`lag12`). Then multiply each forecast by 1.2, as if it were 20% too high everywhere.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-04"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-04

from py_yardstick import gini, r_squared

hold = wide.loc["2023-07":"2024-06"].stack().rename("truth").to_frame()
hold["lag1"] = wide.shift(1).loc["2023-07":"2024-06"].stack()     # last month
hold["lag12"] = wide.shift(12).loc["2023-07":"2024-06"].stack()   # same month last year
hold = hold.dropna()
print(hold.shape, hold.index.get_level_values("country").nunique(), "countries")
for name in ["lag1", "lag12"]:
    for label, est in [("as is", hold[name]), ("x 1.2", 1.2 * hold[name])]:
        print(f"{name:5s} {label}  gini {gini(hold['truth'], est)['value'].iloc[0]:.4f}"
              f"  r_squared {r_squared(hold['truth'], est)['value'].iloc[0]:.4f}")
```

```text
(515, 3) 43 countries
lag1  as is  gini 0.9880  r_squared 0.9849
lag1  x 1.2  gini 0.9880  r_squared 0.9296
lag12 as is  gini 0.9515  r_squared 0.6710
lag12 x 1.2  gini 0.9515  r_squared 0.4651
```

The 515 held-out rows cover 43 countries. A row is kept when the country has a value for the month and for both lags. Last month's value ranks them almost perfectly: Gini 0.988 and R-squared 0.985. Last year's value is a weaker ranker, with Gini 0.952, and a much weaker fit, with R-squared 0.671, because a year is long enough for production to move.

The 20% bias leaves both Gini values unchanged to four decimals, since multiplying by 1.2 keeps the order. R-squared falls from 0.985 to 0.930 for `lag1` and from 0.671 to 0.465 for `lag12`. If your decision only uses the order, Gini is the score that matches it, and R-squared punishes an error that doesn't matter to you. If your decision uses the level, it's the other way round.

The docstring's own example, a reversed ranking, and a truth with no spread:

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-05"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-05

print(gini(pd.Series([1, 2, 3, 4]), pd.Series([0.1, 0.4, 0.3, 0.9])))
print(gini(pd.Series([1, 2, 3, 4]), pd.Series([4, 3, 2, 1]))["value"].iloc[0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print(gini(pd.Series([2.0, 2.0, 2.0]), pd.Series([1.0, 2.0, 3.0]))["value"].iloc[0])
print(caught[0].message)
```

```text
  metric  value
0   gini    0.8
-1.0
nan
gini: truth has no spread (perfect-ranking Gini is zero), so the normalized Gini is undefined; returning NaN.
```

With no spread in `truth`, every ordering is as good as any other, so the normalising Gini is zero and the function returns NaN with a `RuntimeWarning`. It does the same with fewer than 2 rows or a zero truth total.

> **Note:** `gini` here is the regression Gini used by model auditors, normalised by the perfect ranking. It isn't the `2 * AUC - 1` Gini used for a binary classifier, although the two agree when `truth` is 0/1.

## Runs and trend in the residuals

Now the refinery margins. Train three models on the first 140 months (2006 to August 2017) and score the last 52 months (September 2017 to December 2021).

`runs_test(truth, estimate)` takes the residuals `truth - estimate`, keeps only their signs, and counts the runs, the stretches of the same sign. Under independent signs the count has a known mean and variance, and the function returns two rows: `runs_test_stat`, the normal-approximation z, and `runs_test_p`, its two-sided p-value. A negative z means too few runs, so the signs cluster. `residual_trend_score` fits a LOWESS curve (two thirds of the data per local fit by default) to the residuals against row position. It returns the root mean square of that curve divided by the root mean square of the residuals, so pure noise scores near 0 and a smooth drift scores near 1.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-06"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-06

from py_parsnip import linear_reg, decision_tree, rand_forest
from py_workflows import workflow
from py_yardstick import rmse, runs_test, residual_trend_score

margins = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
de = (margins[margins["country"] == "Germany"]
      .rename(columns={"brent_cracking_nw_europe": "y"})[["date", "y", "brent", "dubai", "wti"]]
      .dropna().reset_index(drop=True))
train, test = de.iloc[:140], de.iloc[140:]
print(len(train), len(test), test["date"].min().date(), test["date"].max().date())

specs = {"linear": linear_reg(),
         "tree": decision_tree(tree_depth=4).set_mode("regression"),
         "forest": rand_forest(trees=300, min_n=5).set_mode("regression")}
resid = {}
for name, spec in specs.items():
    fit = workflow().add_formula("y ~ brent + dubai + wti").add_model(spec).fit(train)
    p = fit.predict(test)[".pred"].to_numpy()
    resid[name] = test["y"].to_numpy() - p
    rt = runs_test(test["y"], p)["value"].to_numpy()
    print(f"{name:6s} rmse {rmse(test['y'], p)['value'].iloc[0]:.3f}"
          f"  runs z {rt[0]:6.2f}  p {rt[1]:.4f}"
          f"  trend {residual_trend_score(test['y'], p)['value'].iloc[0]:.3f}")
```

```text
140 52 2017-09-01 2021-12-01
linear rmse 2.849  runs z  -3.20  p 0.0014  trend 0.668
tree   rmse 3.090  runs z  -4.11  p 0.0000  trend 0.688
forest rmse 3.306  runs z  -4.96  p 0.0000  trend 0.684
```

The linear model has the lowest RMSE at 2.849 $/bbl. All three models fail the runs test, with z from -3.20 to -4.96, and LOWESS trend explains about two thirds of the residual size for each. The errors are not noise around a good fit. They come in long stretches that a smooth curve over time can describe.

Count the runs by hand for the forest to see what the z means:

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-07"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-07

r = resid["forest"]
signs = np.sign(r[r != 0])
runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
n1, n2 = int((signs > 0).sum()), int((signs < 0).sum())
print("positive", n1, "negative", n2, "runs", runs, "expected", round(2 * n1 * n2 / (n1 + n2) + 1, 1))
print(runs_test(pd.Series(r)).round(4))
```

```text
positive 12 negative 40 runs 7 expected 19.5
           metric   value
0  runs_test_stat -4.9566
1     runs_test_p  0.0000
```

40 of the 52 residuals are negative, so the forest forecasts margins that are too high most of the time. The training months average 5.03 $/bbl and the test months 3.61, and none of the three predictors explains the drop. The 52 signs fall into 7 runs where about 19.5 would be expected. Passing the residuals alone gives the same z as passing truth and estimate.

A runs test answers "are these errors independent?" A smaller z isn't better and a larger one isn't either: a strongly positive z means the signs alternate too often, which is also a pattern. So `py_yardstick` refuses to rank by it:

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-08"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-08

from py_yardstick import resolve_metric_direction

print(runs_test.rankable, runs_test.output_metrics)
for name in ["wape", "gini", "residual_trend_score", "runs_test_stat"]:
    try:
        print(name, resolve_metric_direction(name))
    except ValueError as exc:
        print(name, "ValueError:", exc)
```

```text
False ('runs_test_stat', 'runs_test_p')
wape minimize
gini maximize
residual_trend_score minimize
runs_test_stat ValueError: 'runs_test_stat' is a diagnostic test (a test statistic and a p-value), not a score, so it cannot rank candidates. Report it alongside a loss such as rmse, or call register_metric_direction() to opt in.
```

`runs_test` carries `rankable = False` and names its two output rows. `resolve_metric_direction` raises `ValueError` for it and for the other diagnostic tests (`ljung_box`, `shapiro_wilk`, `adf_test` and their `_stat` and `_p` rows), and the tuning and workflow-set code that ranks candidates calls it. `wape` and `residual_trend_score` are minimised and `gini` is maximised. Report the runs test next to a loss, and rank by the loss.

## Do the models make the same mistakes?

Three models with three different shapes, a straight line, a depth-4 tree and a forest, all lean high in the same months. `cross_model_residual_correlation` takes `{model_name: residuals}` or a wide frame with one column per model, drops any row where a model has no residual (with a `RuntimeWarning` naming how many), and returns the full correlation matrix in long form. `cross_model_residual_pca` runs a principal component analysis on the same matrix.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-09"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-09

from py_yardstick import cross_model_residual_correlation, cross_model_residual_pca

corr = cross_model_residual_correlation(resid)
print(corr[corr["model_a"] < corr["model_b"]].round(3).to_string(index=False))
print(cross_model_residual_pca(resid).round(3).to_string(index=False))
```

```text
model_a model_b  correlation
 linear    tree        0.982
 forest  linear        0.895
 forest    tree        0.947
component  eigenvalue  explained_variance_ratio  linear   tree  forest
      PC1       2.883                     0.961   0.576  0.587   0.569
      PC2       0.109                     0.036  -0.605 -0.162   0.780
      PC3       0.008                     0.003  -0.549  0.794  -0.262
```

The lowest pairwise correlation is 0.895, between the forest and the linear model. The first principal component carries 96.1% of the variance, and its loadings are close to equal across the three models: 0.576, 0.587 and 0.569. That's one shared error, the same for every model. The second component, 3.6%, is mostly the forest against the linear model, which is where they differ.

When PC1 dominates like this, stacking or averaging these models won't help much, because there's little independent error to cancel. The fix is a new predictor, or a recent level the models can see. Another learner would share the same error. Chapter 150 makes the same point with out-of-fold residuals for a stack.

![Left: line chart of the test residuals of the linear, tree and forest models over 52 months from September 2017 to December 2021. The three lines rise and fall together and all sit near -5 through 2020. Right: heatmap of the pairwise residual correlations, 0.982 for linear and tree, 0.947 for tree and forest, 0.895 for linear and forest.](../images/ch95_shared_residuals.png)

Figure: the three residual series from the fits above and the matrix from `cross_model_residual_correlation`. The lines move as one, which is the shared error that PC1 measures.

The source says `standardize=True` (the default) decomposes the correlation matrix and `standardize=False` the covariance matrix. Loading signs are fixed so each component's largest loading is positive, so reruns print the same signs. Spearman correlation ranks the residuals first, which makes it less sensitive to a few large months:

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-10"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-10

print(cross_model_residual_correlation(resid, method="spearman")
      .query("model_a < model_b").round(3).to_string(index=False))
print(cross_model_residual_pca(resid, standardize=False).round(3)
      [["component", "eigenvalue", "explained_variance_ratio"]].to_string(index=False))
```

```text
model_a model_b  correlation
 linear    tree        0.984
 forest  linear        0.908
 forest    tree        0.950
component  eigenvalue  explained_variance_ratio
      PC1      17.980                     0.961
      PC2       0.683                     0.036
      PC3       0.052                     0.003
```

Spearman gives the same picture (0.908 to 0.984). With the covariance matrix the eigenvalues are in squared $/bbl, so they change, but the shares of variance are again 96.1%, 3.6% and 0.3%. That's because the three residual series have similar spread. If one model's residuals were far larger, the unstandardised PCA would mostly describe that model.

> **Tip:** Both functions need at least 2 models and at least 3 complete rows, and they raise `ValueError` otherwise. `cross_model_residual_pca(standardize=True)` also raises when a model's residuals are constant, because it can't divide by a zero standard deviation.

## Probability scores for a rare event

The last section turns the production panel into a classification problem: will a country record a zero next month? The predictors are whether last month was zero, the number of zero months in the past year and in the past five years, last month's log production and its last monthly change. All are built with `shift` so each row only uses earlier months. Train on months before 2018 and test on 2018 to mid-2024.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-11"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-11

from py_parsnip import logistic_reg

z = (wide == 0).astype(float).where(wide.notna())         # 1 when the month is recorded as 0
panel = pd.DataFrame({
    "zero": z.stack(),
    "zero_lag1": z.shift(1).stack(),
    "zeros_12": z.shift(1).rolling(12).sum().stack(),            # zeros in the past year
    "zeros_60": z.shift(1).rolling(60, min_periods=12).sum().stack(),
    "log_lag1": np.log1p(wide.shift(1)).stack(),
    "chg": (np.log1p(wide.shift(1)) - np.log1p(wide.shift(2))).stack(),
}).dropna().reset_index()
panel["zero"] = np.where(panel["zero"] == 1, "yes", "no")
ctrain, ctest = panel[panel["date"] < "2018-01-01"], panel[panel["date"] >= "2018-01-01"]
print(len(ctrain), len(ctest), "test share of zero months:", round((ctest["zero"] == "yes").mean(), 3))

cspecs = {"logistic": logistic_reg(),
          "forest": rand_forest(trees=300, min_n=20).set_mode("classification")}
def zero_probs(formula, tr, te):
    out = {}
    for name, spec in cspecs.items():
        fit = workflow().add_formula(formula).add_model(spec).fit(tr)
        out[name] = fit.predict(te, type="prob")[".pred_yes"].to_numpy()
    return out
probs = zero_probs("zero ~ zero_lag1 + zeros_12 + log_lag1", ctrain, ctest)
truth = (ctest["zero"] == "yes").astype(int).to_numpy()
print(pd.crosstab(ctest["zero_lag1"], ctest["zero"]))
```

```text
8820 3713 test share of zero months: 0.25
zero         no  yes
zero_lag1           
0.0        2773   33
1.0          13  894
```

A quarter of the test months are zero, and the cross-tab shows why this version is easy. A zero follows a zero 894 times out of 907, while a zero follows a non-zero month only 33 times out of 2,806. Last month's state nearly decides the answer.

`logistic_reg()` is always in classification mode. `rand_forest()` gets `set_mode("classification")`. Both return `.pred_no` and `.pred_yes` from `type="prob"`, and every score below takes the 0/1 truth and the `.pred_yes` probability.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-12"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-12

from py_yardstick import roc_auc, pr_auc, auprc, brier_score, expected_calibration_error

def score(truth, probs):
    rows = []
    for name, p in probs.items():
        rows.append({"model": name, "mean_p": p.mean(),
                     **{fn.__name__: fn(truth, p)["value"].iloc[0]
                        for fn in (roc_auc, pr_auc, auprc, brier_score, expected_calibration_error)}})
    return pd.DataFrame(rows).round(4)
print("base rate", round(truth.mean(), 4))
print(score(truth, probs).to_string(index=False))
```

```text
base rate 0.2497
   model  mean_p  roc_auc  pr_auc  auprc  brier_score  expected_calibration_error
logistic  0.2393   0.9852  0.9816 0.9804       0.0127                      0.0112
  forest  0.2407   0.9851  0.9599 0.9716       0.0140                      0.0140
```

Each score answers a different question.

- `roc_auc` is the chance that a random zero month gets a higher probability than a random non-zero month. Both models score 0.985.
- `auprc` is the step-wise average precision: precision at each recall step, weighted by the recall gained. Chapter 14 draws the curve behind it. The logistic model is ahead, 0.980 against 0.972.
- `pr_auc` integrates the same curve with the trapezoidal rule, matching `sklearn.metrics.auc(recall, precision)`. It ranks the models the same way here, and it gives them a slightly wider gap.
- `brier_score` is the mean squared gap between the probability and the 0/1 outcome, so it scores ranking and calibration together.
- `expected_calibration_error` splits the probabilities into `n_bins` equal-width bins on [0, 1] (10 by default). For each bin it takes the gap between the average probability and the share of zero months, and it weights the gaps by bin size.

Both models are well calibrated here: the average probability is 0.24 against a base rate of 0.25, and the ECE is 0.011 to 0.014. ECE depends on the bins, so report `n_bins` with it:

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-13"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-13

for bins in (5, 10, 20):
    print(bins, [round(float(expected_calibration_error(truth, p, n_bins=bins)["value"].iloc[0]), 4)
                 for p in probs.values()])
try:
    expected_calibration_error(truth, probs["logistic"], n_bins=0)
except ValueError as exc:
    print("ValueError:", exc)
```

```text
5 [0.0106, 0.011]
10 [0.0112, 0.014]
20 [0.0112, 0.0151]
ValueError: n_bins must be a positive integer
```

The logistic model's ECE barely moves between 5, 10 and 20 bins. The forest's rises from 0.011 to 0.015 as the bins get narrower, because with 20 bins there are fewer rows behind each bin average. `n_bins` must be a positive integer, and `True` is refused even though Python treats it as 1.

![Left: gain curves for the lag-1 and lag-12 persistence forecasts rising far above the random-order diagonal, with Gini 0.988 and 0.951. Right: reliability curves for the logistic and forest zero-month probabilities against the perfect-calibration diagonal](../images/ch95_gini_gain_and_reliability.png)

*Left: the two persistence forecasts from the Gini section, drawn with `gain_curve()`; the Gini in each label is the area above the diagonal, so the steeper curve scores higher. Right: reliability of the zero-month probabilities fitted next (logistic and forest on the pre-2018 months, scored on the 3,713 test months), binned into deciles of predicted probability; a bin needs five rows to be drawn and the marker area shows how many it holds. The sparse middle bins are why the ECE stays small even though the curve wanders there.*

### When the event is rare

The useful question is the hard one: will a country that produced last month record a zero this month? Keep only rows where last month wasn't zero, drop `zero_lag1` from the formula because it is always 0 on these rows, and add a third forecaster that is a constant at the training base rate.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "95-wape-gini-calibration-and-shared-residuals.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch95-14"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch95-14

onset_train = ctrain[ctrain["zero_lag1"] == 0]
onset_test = ctest[ctest["zero_lag1"] == 0]
onset_probs = zero_probs("zero ~ zeros_12 + zeros_60 + log_lag1 + chg", onset_train, onset_test)
onset_truth = (onset_test["zero"] == "yes").astype(int).to_numpy()
print(len(onset_train), int((onset_train["zero"] == "yes").sum()), "train onsets;",
      len(onset_test), int(onset_truth.sum()), "test onsets")
print("train base rate", round((onset_train["zero"] == "yes").mean(), 4),
      " test base rate", round(onset_truth.mean(), 4))
train_rate = (onset_train["zero"] == "yes").mean()
onset_probs["constant"] = np.full(len(onset_test), train_rate)    # no model at all
print(score(onset_truth, onset_probs).to_string(index=False))
```

```text
7897 37 train onsets; 2806 33 test onsets
train base rate 0.0047  test base rate 0.0118
   model  mean_p  roc_auc  pr_auc  auprc  brier_score  expected_calibration_error
logistic  0.0046   0.5755  0.0261 0.0293       0.0117                      0.0071
  forest  0.0051   0.6708  0.0319 0.0333       0.0118                      0.0092
constant  0.0047   0.5000  0.5059 0.0118       0.0117                      0.0071
```

There are only 37 onsets in 7,897 training rows and 33 in 2,806 test rows, and the test rate (1.18%) is about 2.5 times the training rate (0.47%). Read the table from the bottom up.

The constant forecaster knows nothing. Its ROC AUC is 0.5 and its `auprc` equals the test base rate, 0.0118, as it should. Its trapezoidal `pr_auc` is 0.506, higher than either real model. With every probability tied, the precision-recall curve has a single step from (recall 0, precision 1) to (recall 1, precision 0.0118), and the trapezoid between those two points covers about half the square. The source points this out: `pr_auc` matches the trapezoidal rule, and `auprc` is the step-wise average precision. For a rare event or a forecaster with many tied probabilities, use `auprc`.

Brier and ECE flatter every forecaster here. The logistic model's Brier score, 0.0117, is the same as the constant's. Its ECE, 0.0071, is the same as the constant's too, and that's simply the gap between the training and test rates (0.0118 - 0.0047). A low Brier score on a rare event mostly reflects how rare it is, and a low ECE says the probabilities are about the right size. It says nothing about whether they pick out the right rows.

The scores that separate the models from the constant are `roc_auc` (0.58 and 0.67 against 0.5) and `auprc` (0.029 and 0.033 against 0.012). The forest finds onsets about 2.8 times as well as chance by average precision. That's real but weak, and these outages largely can't be forecast from production history alone.

## Limits and what to do next

- The JODI zeros mix outages and unreported months, and this chapter doesn't separate them. A reporting gap would usually be treated as missing, not zero, before you score a forecast against it.
- WAPE weights each series by its size when you pool several, so large producers dominate a pooled WAPE. Compute it per series and average if every series should count equally.
- The refinery models have 3 price predictors and 52 test months. The runs test and the PCA show the errors are shared and persistent. They don't show which missing variable would fix them.
- The rare-event test set has 33 positives, so `auprc` and `roc_auc` differences of a few hundredths are within sampling noise. Chapter 19 shows how to put a resampling interval on a comparison like this.

> **Note:** Chapter 17 continues from here: `Calibrator` and `cal_apply`, `BacktestResults.diebold_mariano_test()`, `roc_curve`, and the constants behind the ranking refusals.

## What to carry away

- `mape` drops zero actuals with a warning, while `wape` keeps them. WAPE is MAE divided by mean |truth|, so it ranks forecasts for one series exactly as MAE does.
- `gini` scores only the order of the predictions, so a constant scaling leaves it unchanged while `r_squared` falls.
- `runs_test` and the other diagnostic tests carry `rankable = False`, and `resolve_metric_direction` raises `ValueError` for them. Report them next to a loss.
- A dominant first component in `cross_model_residual_pca`, with near-equal loadings, means the models share one error. Fix it with a new predictor; another learner shares the error.
- For a rare event, a constant forecaster can match the real models on Brier and ECE and beat them on trapezoidal `pr_auc`. `auprc` and `roc_auc` don't fall for it.

## Exercises

1. Repeat the MAPE and WAPE comparison for Iran from 2008 to 2015. How many months does `mape` drop, and does it rank `naive` and `skip_zero` the same way as `wape`?
2. Replace the 1.2 scaling in the Gini section with `np.log1p`. Does Gini change? Explain the R-squared you get.
3. Add `refinery_kbd` or the Urals margin as a predictor to the three refinery models. Does PC1's share of variance fall below 0.9?
4. Use `register_metric_direction("runs_test_stat", "maximize")` in a fresh session and call `resolve_metric_direction("runs_test_stat")`. Explain why ranking by it would still be a mistake.
5. In the onset problem, compute `expected_calibration_error` with `n_bins=50`. Then refit the logistic model on 2014-2017 only and see whether its ECE moves closer to 0.
