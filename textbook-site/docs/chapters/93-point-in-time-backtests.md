# Chapter 56: Point-in-time backtests: unpublished predictors, fills and panel guards

You forecast next quarter's outcome from a driver that is published with a lag. On the forecast date the driver for next quarter does not exist yet. A backtest that hands your model the later value is grading you on information you will not have in production.

`VintageCV.testing()` is where an unpublished predictor becomes a NaN, a carried-forward value, a later release, or whatever your fill function returns. The error you report moves with that choice. A panel without `group_col` collapses, and strict mode plus a model that cannot take a missing value fails every fit.

## Learning Objectives

- Build vintage data from a final series with `create_vintage_data`, and read the `as_of_date` column
- Say what `testing()` returns for a predictor under `future_predictors="unavailable"`, `"persistence"`, `"first_release"` and a callable
- Write a callable `fill(train_frame, test_keys)` and know which outputs the library rejects
- Explain why `persistence` and callable fills need `outcome_col`
- Hit the panel-collapse `ValueError` on purpose, and fix it with `group_col`
- Run `WorkflowSet.fit_backtests` and `fit_backtests_grouped`, and choose `on_all_failed` when every fit fails
- Read the `FoldContext` a vintage fit stores, including its `VintageContext`
- Compare RMSE across policies and say which number is flattering

## The scenario

Everything here is **synthetic**. A seeded generator makes 48 months of a persistent driver `x` and an outcome `y` that follows it, with noise of 2. None of it describes a real market.

The driver is an AR(1) series with coefficient 0.7, so last month's value says something about this month's, and not everything. That matters later, because two of the policies bet on it.

`create_vintage_data` turns the final series into three revisions per month. It adds proportional noise to every numeric column except the date, and the noise shrinks with each revision. The last revision is clean, so it equals the final value.

```python
import warnings
import numpy as np
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

rng = np.random.default_rng(93)
n = 48                                               # four years of monthly data
dates = pd.date_range("2020-01-01", periods=n, freq="MS")
driver = np.zeros(n)
for t in range(1, n):
    driver[t] = 0.7 * driver[t - 1] + rng.normal(0, 1)    # a persistent driver, AR(1)
x = 50 + 5 * driver
y = 10 + 0.8 * x + rng.normal(0, 2, n)                    # outcome follows the driver
final = pd.DataFrame({"date": dates, "y": y, "x": x})

vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03,
                           revision_lag="1 month", seed=93)
show = vint.assign(as_of_date=vint["as_of_date"].dt.strftime("%Y-%m-%d"),
                   date=vint["date"].dt.strftime("%Y-%m-%d"))
print("vintage rows:", vint.shape[0], "= 48 months x 3 revisions")
print(show.head(6).round(2).to_string(index=False))
```

```text
vintage rows: 144 = 48 months x 3 revisions
as_of_date       date     y     x
2020-01-01 2020-01-01 51.98 48.78
2020-01-31 2020-01-01 51.50 50.63
2020-03-01 2020-01-01 50.31 50.00
2020-02-01 2020-02-01 55.94 54.32
2020-03-02 2020-02-01 53.70 56.47
2020-04-01 2020-02-01 54.98 55.54
```


Each month appears three times, once per revision. Revision `k` has `as_of_date = date + k * revision_lag`, and the lag is a 30-day timedelta, which is why January's second release lands on 2020-01-31. The first release carries `as_of_date` equal to the observation date, so the January 2020 number was first published on 2020-01-01.

I used `seed=93` so the noise reruns. Without a seed the function draws from the global NumPy generator.

## What testing() does with an unpublished predictor

`VintageCV` makes chronological folds. For each fold the forecast date is the last training date, and `training()` returns the latest revision of each month published by that date.

`testing()` is the part that decides leakage. The test months are all after the forecast date, so no revision of their `x` has been published. What the library does with those keys is set by `future_predictors`, and `outcome_col` says which column is the truth.

With `outcome_col="y"`, `y` always comes from the final revision, so scoring compares against realised values. Every other column follows the policy. The block below builds one `VintageCV` per policy, with an expanding window, 36 months to start and 3 months per assessment, and prints the first fold's test window.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-02"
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
# replay-id: ch93-02

def make_cv(policy, data=vint, initial=36, **kw):
    return VintageCV(data, as_of_col="as_of_date", date_column="date", initial=initial, assess=3,
                     expanding=True, outcome_col="y", future_predictors=policy, **kw)


tests, notes = {}, {}
for policy in ["unavailable", "persistence", "first_release"]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cv = make_cv(policy)
        tests[policy] = cv[0].testing()
    notes[policy] = [w.category.__name__ for w in caught]

print(cv)
info = cv[0].get_vintage_info()
print("forecast date:", info["vintage_date"].date(), "| test window:", info["test_start"].date(),
      "to", info["test_end"].date())
side = pd.DataFrame({"date": tests["unavailable"]["date"].dt.strftime("%Y-%m"),
                     "y": tests["unavailable"]["y"].round(2),
                     "x_unavailable": tests["unavailable"]["x"],
                     "x_persistence": tests["persistence"]["x"].round(2),
                     "x_first_release": tests["first_release"]["x"].round(2),
                     "x_final": final.set_index("date").loc[tests["unavailable"]["date"], "x"].round(2).to_numpy()})
print(side.to_string(index=False))
print("last training x:", round(cv[0].training()["x"].iloc[-1], 2))
print("warnings by policy:", notes)
```

```text
VintageCV(4 splits, initial=36 dates, assess=3 dates, lag=0 dates, step=3 dates, window=expanding, vintage_selection='latest')
forecast date: 2022-12-01 | test window: 2023-01-01 to 2023-03-01
   date     y  x_unavailable  x_persistence  x_first_release  x_final
2023-01 54.71            NaN           57.4            56.08    55.17
2023-02 54.86            NaN           57.4            52.94    53.23
2023-03 47.36            NaN           57.4            49.25    47.97
last training x: 57.4
warnings by policy: {'unavailable': [], 'persistence': [], 'first_release': ['FutureWarning']}
```


The `y` column is the same under all three policies. The `x` column is not. Under `unavailable` it is NaN, under `persistence` it is 57.4 for all three months, which is the last published value, and under `first_release` it is the first release of each test month, 56.08, 52.94 and 49.25.

Those first releases are published after 2022-12-01. Using them assumes you knew the driver in advance, and the library says so with a `FutureWarning`. It fires once per `VintageCV`: I counted one warning across all 8 folds of a `VintageCV` built with `initial=24`.

![Fold 1 test window for the driver x: unavailable is NaN, persistence is a flat line at the last published value, first_release tracks the final values closely](../images/ch93_testing_predictor_policies.png)

The figure shows why `first_release` is flattering. Its line follows the final values because it is a noisy copy of them. The persistence line is a flat guess that misses the drop.

`unavailable` is the default. Its rule is strict: every column outside the key columns, the as-of column and the outcome is blanked for an unpublished key. That includes a calendar column such as `month` and, when `group_col` is unset, a group label. The docstring says so; I did not add either column here, so the demo does not exercise it.

## A callable fill, and what the library refuses

Persistence is one bet. You may have a better one, like a trailing mean or a seasonal profile. A callable receives `train_frame`, which is what `training()` returns for the fold, and `test_keys`, a frame of only the key columns of the blanked rows. It returns those keys with any subset of the blanked columns.

The callable never sees the test outcome, the as-of column or a post-forecast revision. Keys that already have a published revision keep their published values.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-03"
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
# replay-id: ch93-03

def trailing_mean(train_frame, test_keys):
    """Fill the unpublished driver with the mean of the last 6 published months."""
    out = test_keys.copy()
    out["x"] = train_frame.sort_values("date")["x"].tail(6).mean()
    return out


cv_fn = make_cv(trailing_mean)
fn_test = cv_fn[0].testing()
print(fn_test.assign(date=fn_test["date"].dt.strftime("%Y-%m")).round(2).to_string(index=False))
print("matches the 6-month mean:", bool(np.isclose(fn_test["x"].iloc[0], cv_fn[0].training()["x"].tail(6).mean())))


def bad_fill(train_frame, test_keys):
    out = test_keys.copy()
    out["x"] = 50.0
    out["y"] = 0.0                                   # tries to overwrite the target
    return out


try:
    make_cv(bad_fill)[0].testing()
except ValueError as err:
    print("ValueError:", err)
try:
    VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
              future_predictors="persistence")
except ValueError as err:
    print("ValueError:", err)
```

```text
   date     y     x
2023-01 54.71 55.76
2023-02 54.86 55.76
2023-03 47.36 55.76
matches the 6-month mean: True
ValueError: future_predictors callable output must not contain ['y'] (the outcome and as-of columns are never filled)
ValueError: future_predictors="persistence" or a callable requires outcome_col, so the test target is never overwritten by the fill
```


The fill gave 55.76 for every test month, which matches the mean of the last six published months. A callable that returns the outcome column is rejected, and so is any output with extra, missing or duplicated keys, or a column that is not in the data (I ran the outcome case; the others are in `_validate_fill_output`).

Building `persistence` or a callable without `outcome_col` also raises. Without it the library cannot tell the target from a predictor, and a fill would overwrite the thing you score against.

## The panel guard

Vintage data for several series shares observation dates and as-of dates. Vintage selection groups by date and picks the latest revision with `idxmax`. On a panel that pick keeps one row per date, so two of three regions vanish and nothing complains.

`VintageCV` refuses this case. If more than one row shares the same date and as-of value and `group_col` is unset, it raises. A single series with several revisions of the same month is not a panel, which is why the first block worked.

The block builds three regions with different driver levels, triggers the error, and then passes `group_col="region"`. With `group_col`, the selection keys are (region, date), and persistence fills each region with its own last value.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-04"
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
# replay-id: ch93-04

regions = {"north": 0.0, "central": 12.0, "south": -9.0}
panel_parts = []
for k, (name, shift) in enumerate(regions.items()):
    r = np.random.default_rng(1000 + k)
    d = np.zeros(n)
    for t in range(1, n):
        d[t] = 0.7 * d[t - 1] + r.normal(0, 1)
    xr = 50 + shift + 5 * d
    yr = 10 + 0.8 * xr + r.normal(0, 2, n)
    panel_parts.append(pd.DataFrame({"region": name, "date": dates, "y": yr, "x": xr}))
panel_final = pd.concat(panel_parts, ignore_index=True)
panel = create_vintage_data(panel_final, date_column="date", n_revisions=3, revision_std=0.03,
                            revision_lag="1 month", seed=93)
print("panel rows:", panel.shape[0], "| regions:", sorted(panel["region"].unique()))

try:
    make_cv("persistence", data=panel)
except ValueError as err:
    print("ValueError:", err)

cv_panel = make_cv("persistence", data=panel, group_col="region")
t0 = cv_panel[0].testing()
print("rows in the first test window:", len(t0), "(3 regions x 3 months)")
last_by_region = cv_panel[0].training().sort_values("date").groupby("region")["x"].last().round(2)
filled = t0.groupby("region")["x"].agg(["min", "max"]).round(2)
print(pd.concat([last_by_region.rename("last_train_x"), filled], axis=1).to_string())

ws = WorkflowSet.from_cross(formulas=["y ~ x"], models=[linear_reg()])
try:
    ws.fit_backtests(cv_panel)
except NotImplementedError as err:
    print("NotImplementedError:", str(err)[:150], "...")
```

```text
panel rows: 432 | regions: ['central', 'north', 'south']
ValueError: VintageCV: data has multiple rows for the same observation date and as-of vintage, and group_col (formerly group_by) is missing. Vintage selection would collapse the panel to one row per date (whichever group wins idxmax/idxmin). Pass group_col= for panel / multi-series data.
rows in the first test window: 9 (3 regions x 3 months)
         last_train_x    min    max
region                             
central         56.03  56.03  56.03
north           62.75  62.75  62.75
south           35.42  35.42  35.42
NotImplementedError: Grouped backtesting via VintageCV(group_col='region') (formerly group_by) is not supported by fit_backtests(): predictions and metrics would be pooled across groups withou ...
```


The error names the fix. With `group_col="region"` the first test window has 9 rows, three regions times three months, and each region's `x` equals its own last training value: 56.03, 62.75 and 35.42. A pooled fill would have given every region one number.

A misspelled `group_col` fails early as well. I ran `group_col="regoin"` and got `group_col column(s) ['regoin'] not found in data`, followed by the list of columns. `audit_point_in_time(cv[0])` reports five checks (`check`, `ok`, `n`, `n_bad`, `detail`) before you read an RMSE. Leave `outcome_col` unset and `outcome_col_set` is False. `compute_horizon_metrics(by_vintage=True)` keeps a horizon that appears in only one vintage. The pooled call still skips a horizon with fewer than 2 predictions. Chapter 148 runs both.

Last, `fit_backtests` refuses a `VintageCV` built with `group_col`. It would pool predictions and metrics without the group column, so it raises `NotImplementedError` and points you at `fit_backtests_grouped`. Passing `group_col=` to `fit_backtests` itself no longer raises: it emits a `DeprecationWarning` and delegates to `fit_backtests_grouped`. I read that in the source and did not run it.

![Left: three regions with persistence fills, each carrying its own last value. Right: per-region RMSE under persistence and first_release](../images/ch93_panel_group_fills.png)

## Strict mode meets a model that cannot take a NaN

Now run a backtest. The workflow set holds one workflow, `y ~ x` with `linear_reg`. The loop runs `fit_backtests` under each policy, with 24 months to start so there are 8 folds, and records the warnings.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-05"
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
# replay-id: ch93-05

ms = metric_set(rmse, mae)
policies = {"unavailable": "unavailable", "persistence": "persistence",
            "trailing_mean": trailing_mean, "first_release": "first_release"}
bt = {}
for label, policy in policies.items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bt[label] = ws.fit_backtests(make_cv(policy, initial=24), metrics=ms)
    kinds = sorted({w.category.__name__ for w in caught})
    print(f"{label:14s} successful workflows: {len(bt[label].results)} | errors: {len(bt[label].errors)} | warnings: {kinds}")
    if label == "unavailable":
        agg = [str(w.message) for w in caught if str(w.message).startswith("All ")]
        print("aggregated warning:", agg[0])
```

```text
Warning: Workflow 'formula_1_linear_reg' failed: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by LinearRegression.
unavailable    successful workflows: 0 | errors: 1 | warnings: ['UserWarning']
aggregated warning: All 1 backtest fit(s) failed; no results were produced. First error: Workflow 'formula_1_linear_reg' failed: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by LinearRegression. With future_predictors='unavailable', test predictors may have been unpublished at the forecast date. Pass future_predictors='persistence' (carry the last published value forward) or a callable fill to VintageCV.
persistence    successful workflows: 1 | errors: 0 | warnings: []
trailing_mean  successful workflows: 1 | errors: 0 | warnings: []
first_release  successful workflows: 1 | errors: 0 | warnings: ['FutureWarning']
```


Under `unavailable` nothing succeeds. Every test row has `x` missing, the formula path drops those rows, and scikit-learn receives 0 samples. The library prints the per-workflow warning line, then raises one aggregated `UserWarning`: `All 1 backtest fit(s) failed; no results were produced`, followed by the first error and a hint to pass `persistence` or a callable.

That one warning appears even with `suppress_warnings=True`, according to the source, so a quiet run does not hide a total failure. I did not run the suppressed case.

The other three policies each returned a result. `first_release` also emitted its `FutureWarning`.

Strict mode works as designed here: with this model, on this forecast date, you have nothing to predict with. The next move is yours, and it is one of the other three.

## Comparing the policies

Per-fold RMSE for each policy that ran, and the pooled figure. Every fold has 3 test rows, so the pooled RMSE is the square root of the mean of the squared fold RMSEs.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-06"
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
# replay-id: ch93-06

rows = {}
for label in ["persistence", "trailing_mean", "first_release"]:
    m = bt[label].collect_metrics()
    r = m[m["metric"] == "rmse"].reset_index(drop=True)
    rows[label] = r["value"].to_numpy()
fold_rmse = pd.DataFrame(rows, index=[f"fold {i + 1}" for i in range(len(r))])
print(fold_rmse.round(2).to_string())
pooled = np.sqrt((fold_rmse ** 2).mean())
print("n_obs per fold:", sorted(set(r["n_obs"])), "| folds:", len(fold_rmse))
print("pooled RMSE:", pooled.round(3).to_dict())
print("first_release vs persistence:", round(1 - pooled["first_release"] / pooled["persistence"], 3), "lower")
```

```text
        persistence  trailing_mean  first_release
fold 1         5.63           3.60           2.88
fold 2         2.40           1.97           1.18
fold 3         2.24           5.53           2.92
fold 4         3.79           4.43           3.54
fold 5         4.95           4.13           1.88
fold 6         2.68           2.29           3.80
fold 7         1.91           1.59           2.07
fold 8         6.94           4.91           1.68
n_obs per fold: [3] | folds: 8
pooled RMSE: {'persistence': 4.188, 'trailing_mean': 3.809, 'first_release': 2.642}
first_release vs persistence: 0.369 lower
```


`first_release` posts the lowest pooled RMSE, 2.642, which is 36.9% below persistence at 4.188. That gap comes from the later revision of the driver sitting in the test window, and has nothing to do with skill.

The trailing mean, 3.809, beats persistence in 6 of the 8 folds and loses in folds 3 and 4. With only 3 test rows per fold I would not call that a ranking of the two fills; it is a hint that smoothing helps a noisy AR(1) driver.

![Per-fold RMSE for persistence, trailing_mean and first_release across 8 folds, with pooled values in the legend](../images/ch93_rmse_by_policy.png)

If you report the `first_release` number, you report a backtest of a forecast you cannot make. The fair comparison is between the policies that respect the forecast date. In this run that is persistence at 4.188 and the trailing mean at 3.809.

## Grouped backtests

`fit_backtests_grouped` takes the `VintageCV` and a `group_col`, and fits each workflow on each group separately. It returns a `BacktestResultsGrouped` with `groups`, `results`, `errors` and the group-level readers. Build the `VintageCV` with `group_col` set to the same column, or the folds collapse.

The block runs three policies on the panel. It prints the per-region RMSE for the two that succeed.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-07"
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
# replay-id: ch93-07

wsg = WorkflowSet.from_cross(formulas=["y ~ x"], models=[linear_reg()])
grouped = {}
for label, policy in [("persistence", "persistence"), ("first_release", "first_release"),
                      ("unavailable", "unavailable")]:
    cvg = make_cv(policy, data=panel, group_col="region", initial=24)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        grouped[label] = wsg.fit_backtests_grouped(cvg, group_col="region", metrics=ms)
    print(label, type(grouped[label]).__name__, "| groups:", grouped[label].groups,
          "| successful workflows:", len(grouped[label].results), "| errors:", len(grouped[label].errors),
          "| aggregated warning:", any(str(w.message).startswith("All ") for w in caught))
by_region = {}
for label in ["persistence", "first_release"]:
    g = grouped[label].collect_metrics(by_vintage=False, by_group=True)
    by_region[label] = g[g["metric"] == "rmse"].set_index("region")["value"]
print(pd.DataFrame(by_region).round(2).to_string())
```

```text
persistence BacktestResultsGrouped | groups: ['north', 'central', 'south'] | successful workflows: 1 | errors: 0 | aggregated warning: False
first_release BacktestResultsGrouped | groups: ['north', 'central', 'south'] | successful workflows: 1 | errors: 0 | aggregated warning: False
Warning: Workflow 'formula_1_linear_reg' on group 'north' failed: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by LinearRegression.
Warning: Workflow 'formula_1_linear_reg' on group 'central' failed: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by LinearRegression.
Warning: Workflow 'formula_1_linear_reg' on group 'south' failed: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by LinearRegression.
unavailable BacktestResultsGrouped | groups: ['north', 'central', 'south'] | successful workflows: 0 | errors: 3 | aggregated warning: True
         persistence  first_release
region                             
central         5.42           2.13
north           4.56           2.37
south           5.25           1.86
```


Persistence and `first_release` each fit all three regions, and the table gives RMSE by region. `first_release` is lower in every region again, 2.13, 2.37 and 1.86 against 5.42, 4.56 and 5.25, for the same reason as before.

Under `unavailable` all three region fits failed. `errors` holds three entries keyed by `(workflow id, group)`, and one aggregated warning fired for the whole call.

The `errors` dictionary is the place to look when a run returns less than you expected. A group that forms no fold at all is skipped with its own warning, and is not counted as a success.

## Inspecting a backtest with real data: grouped frames and importance

The sections above use a simulated driver. This section runs the same machinery on real series from `_md/__data/european_gas_demand_weather_data.csv`: monthly gas demand with temperature and wind speed for Austria, Belgium and Denmark. The revisions come from `create_vintage_data` and are simulated. The weather is treated as known at forecast time, as if it were a weather forecast, through `known_in_advance`; with `step=12` each country gets three folds. Passing `keep_fits=True` makes the backtest keep every fold's fitted workflow and test frame, which the importance methods below need.

The grouped result has `tidy()` and `glance()` readers whose leading column is named after `group_col`, here `country`.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-08"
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
# replay-id: ch93-08

import warnings
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

raw = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
countries = ["Austria", "Belgium", "Denmark"]
final = (raw[raw["country"].isin(countries)].set_index("date").groupby("country")
         .resample("MS")[["gas_demand", "temperature", "wind_speed"]].mean().reset_index())
panel = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.02,
                            revision_lag="1 month", seed=93)

def gas_cv(data, known=None, **kw):
    return VintageCV(data, as_of_col="as_of_date", date_column="date", initial=96, assess=6,
                     expanding=True, outcome_col="gas_demand", future_predictors="persistence",
                     known_in_advance=known, step=12, **kw)

wsg = WorkflowSet.from_cross(formulas=["gas_demand ~ temperature + wind_speed"], models=[linear_reg()])
cv_panel = gas_cv(panel, known=["temperature", "wind_speed"], group_col="country")
grouped = wsg.fit_backtests_grouped(cv_panel, group_col="country",
                                    metrics=metric_set(rmse, mae), keep_fits=True)
print(len(cv_panel), "folds per country")
print(grouped.tidy().head(4).round(0).to_string(index=False))
print(grouped.glance().to_string(index=False))
```

```text
3 folds per country
country             wflow_id vintage_date metric  value  n_obs
Austria formula_1_linear_reg   2020-12-01   rmse 5571.0      6
Austria formula_1_linear_reg   2020-12-01    mae 5097.0      6
Austria formula_1_linear_reg   2021-12-01   rmse 6321.0      6
Austria formula_1_linear_reg   2021-12-01    mae 5434.0      6
country             wflow_id  n_vintages  n_errors date_col
Austria formula_1_linear_reg           3         0     date
Belgium formula_1_linear_reg           3         0     date
Denmark formula_1_linear_reg           3         0     date
```

### Importance from the stored fits

`BacktestResultsGrouped.sensitivity()` runs `py_sensitivity.sensitivity` on each stored fit, scored on the test window that fit was evaluated on and never on its training rows. Nothing is refitted. The result is a long frame whose leading column is `group`. The country name sits in that column. `sensitivity()` has no group-filter argument, because a `group=` keyword would collide with PFI's own `groups` option, so filter the returned frame on `group`. Each fold adds an `importance` row and an `importance_std` row per feature, which is why the block keeps only `importance`.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-09"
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
# replay-id: ch93-09

sens = grouped.sensitivity(method="pfi", n_repeats=3, random_state=1)
print(list(sens.columns))
imp = sens[sens["metric"] == "importance"]
print(imp.pivot_table(index="group", columns="feature", values="value").round(2).to_string())
print(len(sens.attrs["caveats"]), "caveats; first:", sens.attrs["caveats"][0]["message"])
```

```text
['group', 'wflow_id', 'fold_idx', 'vintage_date', 'feature', 'metric', 'value']
feature  temperature  wind_speed
group                           
Austria         1.31        0.05
Belgium         1.77       -0.00
Denmark         1.88       -0.00
10 caveats; first: Only 6 rows; rankings and curves can change with a different sample.
```

Temperature carries the model in every country and wind speed adds almost nothing. The values above 1 are drops in R-squared on a six-row test window, so compare them across features and not as absolute numbers. The caveats are collected in `sens.attrs['caveats']` as dicts keyed by group, workflow and fold; the first one is the small-sample warning, which fits six test rows per fold.

### The point-in-time guard

Importance on a test window where every predictor is flat is undefined, and the library refuses to return zeros. Here the same folds are built without `known_in_advance`, so `persistence` holds both predictors at their last value.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-10"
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
# replay-id: ch93-10

cv_flat = gas_cv(panel, group_col="country")           # same folds, nothing known in advance
flat = wsg.fit_backtests_grouped(cv_flat, group_col="country", metrics=metric_set(rmse), keep_fits=True)
try:
    flat.sensitivity(method="pfi")
except Exception as err:
    print(type(err).__name__ + ":", str(err)[:210], "...")
```

```text
SensitivityError: wflow_id='formula_1_linear_reg' fold_idx=0: split fold 0: every analysed predictor (temperature, wind_speed) is constant or all-NaN in the assessment rows (future_predictors=persistence), so importance is undef ...
```

The message names the workflow and fold and lists the two ways out: `future_predictors="first_release"` or `known_in_advance`. If only some predictors are flat the guard stays quiet, and the flat ones simply score zero.

### One series: stored fits and a refit

`BacktestResults.sensitivity()` works the same way on a single-series backtest, with one row per fold and feature.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-11"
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
# replay-id: ch93-11

austria = panel[panel["country"] == "Austria"].drop(columns="country")
cv_one = gas_cv(austria, known=["temperature", "wind_speed"])
single = wsg.fit_backtests(cv_one, metrics=metric_set(rmse, mae), keep_fits=True)
stored = single.sensitivity(method="pfi", n_repeats=3, random_state=1)
print(stored[stored["metric"] == "importance"].round(2).to_string(index=False))
```

```text
            wflow_id  fold_idx vintage_date     feature     metric  value
formula_1_linear_reg         0   2020-12-01 temperature importance   1.25
formula_1_linear_reg         0   2020-12-01  wind_speed importance   0.04
formula_1_linear_reg         1   2021-12-01 temperature importance   1.42
formula_1_linear_reg         1   2021-12-01  wind_speed importance  -0.09
formula_1_linear_reg         2   2022-12-01 temperature importance   1.27
formula_1_linear_reg         2   2022-12-01  wind_speed importance   0.19
```

`importance_over_vintages()` answers the same question by a different route. It refits every selected workflow on every vintage's analysis set and then permutes, so it costs one extra backtest plus `n_repeats` permutations per vintage. It does not use the stored fits, and it works without `keep_fits=True`. On a linear model with three folds that is instant. With a boosted model or a long panel it is the expensive call, and `sensitivity()` on stored fits is the cheap one.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-12"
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
# replay-id: ch93-12

refit = single.importance_over_vintages(method="pfi", n_repeats=3, random_state=1)
print("vintages refit:", refit["split_id"].nunique(), "| rows:", len(refit))
print(refit.round(2).to_string(index=False))
```

```text
vintages refit: 3 | rows: 6
            wflow_id   split_id window_start window_end    variable  rank     metric  value
formula_1_linear_reg Vintage001   2021-01-01 2021-06-01 temperature     1 importance   1.25
formula_1_linear_reg Vintage001   2021-01-01 2021-06-01  wind_speed     2 importance   0.04
formula_1_linear_reg Vintage002   2022-01-01 2022-06-01 temperature     1 importance   1.42
formula_1_linear_reg Vintage002   2022-01-01 2022-06-01  wind_speed     2 importance  -0.09
formula_1_linear_reg Vintage003   2023-01-01 2023-06-01 temperature     1 importance   1.27
formula_1_linear_reg Vintage003   2023-01-01 2023-06-01  wind_speed     2 importance   0.19
```

The values match the stored-fit run to two decimals, as they should: the refit uses the same analysis rows, the same model and the same seed. Prefer the stored fits when you have them; use `importance_over_vintages()` when you did not keep them or want to change `method` or `groups` without rerunning the backtest.

Without `keep_fits=True` the stored-fit readers have nothing to score and say so.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "93-point-in-time-backtests.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch93-13"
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
# replay-id: ch93-13

plain = wsg.fit_backtests(cv_one, metrics=metric_set(rmse))      # keep_fits left at False
try:
    plain.sensitivity()
except ValueError as err:
    print("ValueError:", str(err)[:120], "...")
```

```text
ValueError: BacktestResults holds no fitted models, so sensitivity() has nothing to score. Refit with fit_backtests(..., keep_fits=T ...
```

## When every workflow fails

The driver below is first published 7 days after its observation date, and the test months are after the forecast date, so `future_predictors="unavailable"` blanks every test `x`. `linear_reg` then sees zero rows and every fit fails. `on_all_failed` decides what that total failure does. A partial failure, one workflow down and another up, never raises.

`"raise"` raises `ValueError` with the count, the first error, and the hint to use `persistence`, a callable fill, or `known_in_advance`. `"warn"` returns an empty `BacktestResults` whose `.errors` holds the failures, plus one `UserWarning`, and no `FutureWarning`. Leave the argument off and you get the `"warn"` behaviour plus one `FutureWarning`: the default is going to become `"raise"`.

```python
# standalone
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
from py_backtest import VintageCV
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

warnings.filterwarnings("ignore", category=DeprecationWarning)
rng = np.random.default_rng(1)
dates = pd.date_range("2023-01-01", periods=30, freq="D")
built = []
for day in dates:
    x = float(rng.normal())
    for lag in (7, 14):
        # Published a week and two weeks late, so the test window has no x yet.
        built.append({
            "date": day,
            "as_of_date": day + timedelta(days=lag),
            "x": x + 0.01 * lag,
            "y": 2.0 * x + float(rng.normal(0, 0.1)),
        })
late = pd.DataFrame(built)
cv = VintageCV(late, as_of_col="as_of_date", date_column="date", initial=15, assess=5, outcome_col="y")
ws = WorkflowSet.from_cross(formulas=["y ~ x"], models=[linear_reg()])

with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    try:
        ws.fit_backtests(cv, metrics=metric_set(rmse), on_all_failed="raise")
    except ValueError as err:
        print("raise:", type(err).__name__)
        print(err)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warned = ws.fit_backtests(cv, metrics=metric_set(rmse), on_all_failed="warn")
user = [w for w in caught if issubclass(w.category, UserWarning) and "backtest fit" in str(w.message)]
future = [w for w in caught if issubclass(w.category, FutureWarning)]
print("warn: errors", len(warned.errors), "user", len(user), "future", len(future))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ws.fit_backtests(cv, metrics=metric_set(rmse))
future = [w for w in caught if issubclass(w.category, FutureWarning) and "on_all_failed" in str(w.message)]
print("default future warnings:", len(future))
print(future[0].message)
```

```text
raise: ValueError
All 1 backtest fit(s) failed; no results were produced. First error: Workflow 'formula_1_linear_reg' failed: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by LinearRegression. With future_predictors='unavailable', test predictors may have been unpublished at the forecast date. Pass future_predictors='persistence' (carry the last published value forward) or a callable fill to VintageCV. For calendar or scheduled predictors whose future values are known at forecast time, pass known_in_advance=[...] to VintageCV instead.
warn: errors 1 user 1 future 0
default future warnings: 1
A backtest in which every fit fails currently returns an empty result with a warning. The default of on_all_failed will become 'raise' in a future release; pass on_all_failed='warn' to keep the current behaviour or on_all_failed='raise' to opt in now.
```

## The context a vintage fit stores

Each vintage fit receives a `FoldContext`. `as_of_date` is the fold's forecast date. `extra["vintage"]` is a `VintageContext` with the same date, the vintage's index and the vintage count. The backtest loop passes that object under the alias `_fold_context`. The public argument is `fold_context`. Pass only one of them.

The block fits the first fold of a 24-month monthly series. `step=6` with `initial=12` and `assess=2` yields 2 folds, and the first forecast date is December 2022. `step_normalize` is there so the prepared recipe has somewhere to keep the context.

```python
# standalone
import numpy as np
import pandas as pd
from py_backtest import VintageCV
from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.fold_context import FoldContext, VintageContext
from py_workflows import workflow

dates = pd.date_range("2022-01-01", periods=24, freq="MS")
monthly = pd.DataFrame({
    "date": dates,
    "as_of_date": dates,
    "x": np.arange(24, dtype=float),
    "y": 2 * np.arange(24, dtype=float) + 1,
})
folds = VintageCV(
    monthly, as_of_col="as_of_date", date_column="date", initial=12, assess=2,
    outcome_col="y", future_predictors="persistence", step=6,
)
split = folds[0]
as_of = split.get_vintage_info()["vintage_date"]
ctx = FoldContext(
    fold_index=0, n_folds=len(folds), as_of_date=as_of,
    extra={"vintage": VintageContext(as_of_date=as_of, vintage_index=0, n_vintages=len(folds))},
)
fit = (workflow().add_recipe(recipe("y ~ x").step_normalize(["x"])).add_model(linear_reg())
       .fit(split.training(), fold_context=ctx))
stored = fit.extract_preprocessor().fold_context
print(len(folds), "folds; as_of", pd.Timestamp(stored.as_of_date).date(),
      "vintage", stored.extra["vintage"].vintage_index, "of", stored.extra["vintage"].n_vintages)
try:
    workflow().add_formula("y ~ x").add_model(linear_reg()).fit(
        monthly, fold_context=ctx, _fold_context=ctx)
except TypeError as err:
    print(type(err).__name__ + ":", err)
```

```text
2 folds; as_of 2022-12-01 vintage 0 of 2
TypeError: Pass only one of fold_context= and _fold_context=: _fold_context is the legacy alias for fold_context.
```

## Where to go next

Chapters 53, 54, 55 and 57 take the pieces of this chapter one at a time: [Chapter 53](140-vintage-data-and-vintagecv-folds.md) for the fold arguments, [Chapter 54](141-running-backtests-and-reading-results.md) for reading results, [Chapter 55](142-judging-a-backtest.md) for significance, drift and importance, and [Chapter 57](143-point-in-time-policies-and-sensitivity.md) for a policy decision table and the dashboard's **Future predictors** select (`Last known value`, `First release (not point-in-time)`, `Leave blank (strict)`). The dashboard offers no callable fill and no `known_in_advance` control.

## What to carry away

Choose the policy before you look at the error. The default gives you a failure or a NaN; the others give you a number, and some numbers are not forecasts.

- Use `unavailable` when the model must handle missing inputs, or to find out whether it can.
- Use `persistence` or a callable when you can state what you would have used on the forecast date.
- Use `first_release` only when the predictor is known in advance, such as a planned or scenario input.

## Limits of this chapter

The demo has one model, one driver and 3 test rows per fold, so the policy comparison is a single draw. The RMSE gaps between persistence and the trailing mean are small next to that noise. The gap to `first_release` is large and has a known cause.

I did not run a model that handles NaN natively. A tree engine that takes missing values would not fail under `unavailable`, and its error would tell you something different. That is worth a separate test.

## Summary

- `create_vintage_data` makes `n_revisions` rows per month with `as_of_date = date + k * revision_lag`; the last revision is noise-free.
- `testing()` takes the outcome from the final revision when `outcome_col` is set, and the predictors as of the forecast date.
- For an unpublished test key, `unavailable` gives NaN, `persistence` the last training value (per `group_col` group when set), `first_release` a later value with a `FutureWarning`, and a callable whatever you return, within the checks.
- `persistence` and callables raise without `outcome_col`.
- A panel without `group_col` raises `ValueError`; with it, vintage selection and persistence run per group.
- `fit_backtests` refuses a `group_col` cv; `fit_backtests_grouped` is the per-group path.
- When every fit fails, `on_all_failed="raise"` raises `ValueError`, `"warn"` returns an empty result plus one `UserWarning`, and the default does that and adds a `FutureWarning` that the default will become `"raise"`.
- In this run `first_release` cut pooled RMSE by 36.9% against persistence. Treat that as leakage.
