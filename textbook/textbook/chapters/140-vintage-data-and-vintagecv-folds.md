# Chapter 53: Vintage data and VintageCV folds, one parameter at a time

Purpose: build a vintage table you can trust, then cut it into point-in-time folds with `VintageCV` and know what every fold argument does to the fold windows. Chapter 52 gives the tour; this chapter is the parameter-level reference, with every output below produced by the code beside it.

All data here is synthetic: a seeded generator makes a random-walk driver `x` and an outcome `y = 10 + 0.8 x + noise`, and `create_vintage_data` adds revision noise. None of it describes a real series.

## Learning Objectives

- Build a vintage table with `create_vintage_data` and read the `as_of_date` column
- Check a table with `validate_vintage_data` and say what it does and does not reject
- Pull a point-in-time snapshot with `select_vintage`, in `"latest"` and `"exact"` mode
- Predict the number of folds and their windows from `initial`, `assess`, `skip`, `lag`, `step`, `expanding` and `slice_limit`
- Read one fold with `training()`, `testing()`, `describe()`, `get_vintage_info()` and `audit_point_in_time()`
- Map the dashboard's Data-tab as-of card and Backtest-tab fields onto these arguments

```mermaid
flowchart LR
    A["vintage table: date + as_of_date"] --> B["validate_vintage_data"]
    B --> C["select_vintage / get_latest_vintage_data"]
    B --> D["VintageCV(...)"]
    D --> E["fold: training() + testing()"]
    E --> F["fit_backtests"]
```

## 140.1 The vintage table

A vintage table has one row per observation date and per release. Two columns carry the structure: the observation date (`date`) and the publication date (`as_of_date`). `create_vintage_data(final_data, date_column, n_revisions, revision_std, revision_lag, as_of_col, seed, noise_cols)` makes one from a final series. Revision `k` is published `k * revision_lag` after the observation date, and the last revision carries the final value.

```python
import numpy as np, pandas as pd
from py_backtest import create_vintage_data

rng = np.random.default_rng(140)
n = 48
dates = pd.date_range("2020-01-01", periods=n, freq="MS")
x = 50 + np.cumsum(rng.normal(0, 1, n))
y = 10 + 0.8 * x + rng.normal(0, 2, n)
final = pd.DataFrame({"date": dates, "y": y, "x": x})

vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03,
                           revision_lag="1 month", seed=140)
print("shape:", vint.shape, "columns:", vint.columns.tolist())
print("releases per observation date:", [int(v) for v in sorted(vint.groupby("date").size().unique())])
jan = vint[vint["date"] == "2020-01-01"].sort_values("as_of_date")
print(jan.round(2).to_string(index=False))
print("last release equals final x:", bool(np.isclose(
    vint.sort_values("as_of_date").groupby("date")["x"].last().to_numpy(), final["x"].to_numpy()).all()))
```

```text
shape: (144, 4) columns: ['as_of_date', 'date', 'y', 'x']
releases per observation date: [3]
as_of_date       date     y     x
2020-01-01 2020-01-01 48.83 51.46
2020-01-31 2020-01-01 49.42 51.24
2020-03-01 2020-01-01 50.61 48.82
last release equals final x: True
```

The first release is published on the observation date itself, so January's first number appears on 2020-01-01 and its two revisions follow about one and two months later.

![Line chart over 48 months of x as first published, as second published and as finally published, with the range between first and final shaded.](../images/ch140_revision_fan.png)

*Synthetic series, seed 140, three releases per month. Across the 48 dates the first release differs from the final value by 1.19 on average.*

## 140.2 validate_vintage_data

`validate_vintage_data(data, as_of_col, date_column)` returns `None` when the table is acceptable and raises `ValueError` otherwise. It checks structure, not economics. The block shows one table it rejects and two it accepts.

```python
import numpy as np, pandas as pd
from py_backtest import create_vintage_data, validate_vintage_data

rng = np.random.default_rng(140)
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
final = pd.DataFrame({"date": dates, "y": rng.normal(size=48), "x": rng.normal(size=48)})
vint = create_vintage_data(final, date_column="date", n_revisions=3, seed=140)

print("good table ->", validate_vintage_data(vint, as_of_col="as_of_date", date_column="date"))
try:
    validate_vintage_data(vint.drop(columns="as_of_date"), as_of_col="as_of_date", date_column="date")
except ValueError as err:
    print("missing as-of column ->", str(err)[:95])
single = final.assign(as_of_date=final["date"])
print("one release per date ->", validate_vintage_data(single, as_of_col="as_of_date", date_column="date"))
dup = pd.concat([vint, vint.iloc[:1]])
print("exact duplicate row ->", validate_vintage_data(dup, as_of_col="as_of_date", date_column="date"))
```

```text
good table -> None
missing as-of column -> Vintage date column 'as_of_date' not found in data. Available columns: ['date', 'y', 'x']
one release per date -> None
exact duplicate row -> None
```

An exact duplicate row passes, so deduplicate yourself. A table with a single release per date also passes; it simply has no revisions to replay.

## 140.3 select_vintage and get_latest_vintage_data

`select_vintage(data, as_of_col, date_column, vintage_date, vintage_selection, group_col)` is the single "what did we know on day D" function. With `"latest"` it keeps, for each observation date, the most recent release published on or before `vintage_date`. With `"exact"` it requires an as-of value equal to `vintage_date`. `get_latest_vintage_data` keeps the newest release per observation date regardless of date.

```python
import numpy as np, pandas as pd, warnings
from py_backtest import create_vintage_data, select_vintage, get_latest_vintage_data

rng = np.random.default_rng(140)
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
x = 50 + np.cumsum(rng.normal(0, 1, 48))
final = pd.DataFrame({"date": dates, "y": 10 + 0.8 * x + rng.normal(0, 2, 48), "x": x})
vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=140)

day = pd.Timestamp("2020-03-15")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    snap = select_vintage(vint, as_of_col="as_of_date", date_column="date", vintage_date=day)
print("snapshot as of", day.date(), "->", len(snap), "observation dates")
print(snap.round(2).to_string(index=False))
print("warning:", str(caught[0].message)[:110] if caught else None)
try:
    select_vintage(vint, as_of_col="as_of_date", date_column="date", vintage_date=day,
                   vintage_selection="exact")
except ValueError as err:
    print("exact ->", str(err)[:70])
latest = get_latest_vintage_data(vint, as_of_col="as_of_date", date_column="date")
print("latest per date:", latest.shape, "| equals final x:",
      bool(np.allclose(latest.sort_values("date")["x"], final["x"])))
```

```text
snapshot as of 2020-03-15 -> 3 observation dates
as_of_date       date     y     x
2020-03-01 2020-01-01 50.61 48.82
2020-03-02 2020-02-01 48.07 49.22
2020-03-01 2020-03-01 47.63 45.31
warning: Vintage selection returned 3 observations but 48 unique dates exist in the date range. 45 observation(s) have 
exact -> No vintage data with exact as_of_date=2020-03-15 00:00:00. Available v
latest per date: (48, 4) | equals final x: True
```

`"exact"` needs a `vintage_date` that is an actual as-of stamp in the table. 2020-03-15 is not one (the stamps above include 2020-03-01 and 2020-03-02), so the function raises and lists the available stamps. It suits tables where a whole snapshot shares one stamp.

## 140.4 VintageCV: folds from arguments

`VintageCV(data, as_of_col, date_column, initial, assess, skip, lag, vintage_selection, slice_limit, expanding, outcome_col, group_col, future_predictors, known_in_advance, step)` builds chronological folds. `initial`, `assess`, `skip`, `lag` and `step` take an int (a count of unique observation dates), a period string such as `"2 years"`, or a `pd.Timedelta`. The `vintage_cv(...)` function has the same arguments and returns a `VintageCV`.

The block prints the first three folds and the fold count for each variation of one base configuration (`initial=24`, `assess=3` on 48 monthly dates).

```python
import numpy as np, pandas as pd
from py_backtest import VintageCV, create_vintage_data, vintage_cv

rng = np.random.default_rng(140)
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
x = 50 + np.cumsum(rng.normal(0, 1, 48))
final = pd.DataFrame({"date": dates, "y": 10 + 0.8 * x + rng.normal(0, 2, 48), "x": x})
vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=140)

def folds(**kw):
    base = dict(initial=24, assess=3, outcome_col="y", future_predictors="persistence")
    base.update(kw)
    return VintageCV(vint, as_of_col="as_of_date", date_column="date", **base)

for label, kw in [("base (rolling)", {}), ("expanding=True", dict(expanding=True)),
                  ("lag=2", dict(lag=2)), ("skip=3", dict(skip=3)),
                  ("step=1", dict(step=1)), ("slice_limit=3", dict(slice_limit=3)),
                  ("initial='30 months'", dict(initial="30 months"))]:
    cv = folds(**kw)
    d = pd.concat([s.describe() for s in cv], ignore_index=True)
    print(f"--- {label}: {len(cv)} folds")
    print(d[["split_id", "n_train", "train_start", "train_end", "test_start", "test_end"]]
          .head(2).to_string(index=False))

print(repr(folds()))
same = vintage_cv(vint, "as_of_date", "date", initial=24, assess=3)
print("vintage_cv() returns", type(same).__name__, "with", len(same), "folds")
try:
    folds(skip=3, step=1)
except ValueError as err:
    print("skip with step ->", str(err)[:80])
```

```text
--- base (rolling): 8 folds
  split_id  n_train train_start  train_end test_start   test_end
Vintage001       24  2020-01-01 2021-12-01 2022-01-01 2022-03-01
Vintage002       24  2020-04-01 2022-03-01 2022-04-01 2022-06-01
--- expanding=True: 8 folds
  split_id  n_train train_start  train_end test_start   test_end
Vintage001       24  2020-01-01 2021-12-01 2022-01-01 2022-03-01
Vintage002       27  2020-01-01 2022-03-01 2022-04-01 2022-06-01
--- lag=2: 7 folds
  split_id  n_train train_start  train_end test_start   test_end
Vintage001       24  2020-01-01 2021-12-01 2022-03-01 2022-05-01
Vintage002       24  2020-04-01 2022-03-01 2022-06-01 2022-08-01
--- skip=3: 4 folds
  split_id  n_train train_start  train_end test_start   test_end
Vintage001       24  2020-01-01 2021-12-01 2022-01-01 2022-03-01
Vintage002       24  2020-07-01 2022-06-01 2022-07-01 2022-09-01
--- step=1: 22 folds
  split_id  n_train train_start  train_end test_start   test_end
Vintage001       24  2020-01-01 2021-12-01 2022-01-01 2022-03-01
Vintage002       24  2020-02-01 2022-01-01 2022-02-01 2022-04-01
--- slice_limit=3: 3 folds
  split_id  n_train train_start  train_end test_start   test_end
Vintage001       24  2020-01-01 2021-12-01 2022-01-01 2022-03-01
Vintage002       24  2020-04-01 2022-03-01 2022-04-01 2022-06-01
--- initial='30 months': 6 folds
  split_id  n_train train_start  train_end test_start   test_end
Vintage001       30  2020-01-01 2022-06-01 2022-07-01 2022-09-01
Vintage002       30  2020-04-01 2022-09-01 2022-10-01 2022-12-01
VintageCV(8 splits, initial=24 dates, assess=3 dates, lag=0 dates, step=3 dates, window=rolling, vintage_selection='latest')
vintage_cv() returns VintageCV with 8 folds
skip with step -> step=1 and skip=3 cannot both be set: step is the fold stride and replaces skip.
```

![Four panels of horizontal bars, one bar pair per fold: rolling windows slide right; expanding windows keep a fixed start; lag=2 leaves a gap before each test window; skip=3 spaces the folds further apart.](../images/ch140_vintagecv_fold_layouts.png)

*Folds from the same 48-month synthetic vintage table (seed 140), `initial=24`, `assess=3`; teal is training, amber is testing.*

Reading the output: the default window is rolling, so the training start moves with the end. `expanding=True` fixes the start and the training set grows (24, 27, 30 dates). `lag=2` leaves a two-date gap between training end and test start, a forecast horizon of three steps for the first test date; it costs one fold. `skip=3` makes the stride `skip + assess` = 6 dates and halves the fold count. `step=1` is the explicit stride and gives 22 overlapping folds; because neighbouring test windows overlap, fold-level paired tests are anti-conservative and the per-prediction Diebold-Mariano test in Chapter 55 is the better choice. `slice_limit` truncates after the folds are built. A nonzero `skip` together with `step` raises.

## 140.5 One fold: training, testing and the vintage date

A fold's forecast date is its last training observation date. `training()` returns the latest release of each training month published by that date, so the most recent months are still unrevised. `testing()` returns the test months with the outcome from the final release (when `outcome_col` is set) and predictors handled by `future_predictors`.

```python
import numpy as np, pandas as pd
from py_backtest import VintageCV, create_vintage_data, audit_point_in_time

rng = np.random.default_rng(140)
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
x = 50 + np.cumsum(rng.normal(0, 1, 48))
final = pd.DataFrame({"date": dates, "y": 10 + 0.8 * x + rng.normal(0, 2, 48), "x": x})
vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=140)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=24, assess=3,
               outcome_col="y", future_predictors="persistence")
fold = cv[0]
info = fold.get_vintage_info()
print("forecast date:", info["vintage_date"].date(), "| horizon of first test month:", info["forecast_horizon"])
tr = fold.training().set_index("date")
gap = (tr["x"] - final.set_index("date").loc[tr.index, "x"]).abs().round(3)
print("training x minus final x, last 4 months:\n", gap.tail(4).to_string())
print(fold.testing().round(2).to_string(index=False))
print(audit_point_in_time(fold)[["check", "ok", "n", "n_bad"]].to_string(index=False))
```

```text
forecast date: 2021-12-01 | horizon of first test month: 31 days 00:00:00
training x minus final x, last 4 months:
 date
2021-09-01    0.000
2021-10-01    0.000
2021-11-01    0.506
2021-12-01    1.043
      date     y     x
2022-01-01 41.87 44.53
2022-02-01 48.14 44.53
2022-03-01 50.02 44.53
                           check    ok  n  n_bad
train_as_of_on_or_before_vintage  True 24      0
           train_dates_in_window  True 24      0
            test_dates_in_window  True  3      0
                 outcome_col_set  True  3      0
    unpublished_predictors_blank False  3      3
```

The training months older than about two revision lags equal the final value (difference 0); the last two months still carry revision noise. That is the point of a vintage backtest: the model is trained on what was visible, not on the cleaned history.

The audit frame has one row per check. Under `future_predictors="persistence"` the check `unpublished_predictors_blank` reports `ok=False` by design: the test predictor is filled, not blank. Only `"unavailable"` leaves that row `True`.

## 140.6 When to use, pros and cons

| | |
|---|---|
| Use it when | your inputs are revised after first publication, or when a predictor for the forecast period is not yet published on the forecast date |
| Pros | each fold trains on what was visible; the outcome is scored against the realised value; `audit_point_in_time` makes the guarantee checkable |
| Cons | needs a vintage table, which many datasets lack; a strict policy leaves NaN that many models cannot take (Chapter 57); few folds on a short history give wide fold-to-fold spread |

## 140.7 Dashboard

The dashboard turns the vintage column into an as-of snapshot on the **Data** tab and runs the folds from the **Backtest** tab.

**Data tab, As-of card** (`features/workflow/AsOfCard.tsx`). When the file has a column named like `as_of_date`, `realtime_start` or `vintage`, the card suggests it and gives it the `vintage` role (if the upload had made it the date column, the date role moves to the observation-date column). Fields: *Vintage column*, *As of* (a date input bounded by the vintages in the file) and *Selection* (`Latest known` or `Exact vintage`, the same two modes as `vintage_selection`). Once a date is set the card shows `Rows before → after`. Backend: `services/as_of.py` `apply_as_of` calls `select_vintage`; with `Latest known` and no group column it raises when several rows share an observation date and a vintage (it would keep one series and drop the rest), so set the Grouping Column for a panel. The snapshot is stored on the data configuration and sent with every dataset call.

**Backtest tab** (`features/backtest/BacktestTab.tsx`). Its fields map onto this chapter's arguments as follows: *Vintage column (as-of)* is `as_of_col`; *Observation date column* is `date_column`; *Horizon (1-52)* is sent as both `initial` and `assess` in months; *Gap (0-12)* is `skip` in months; *N Vintages (1-20)* is `slice_limit`; *Future predictors* is `future_predictors` (Chapter 57). The page is held back with a sentence when the data has no as-of column of its own.

![The Data tab with refinery_margins.csv loaded: Column Role Assignment, and Backtest in the sidebar under 02 - Dashboard](../images/dash/dash_data_refinery_loaded.png)

The capture shows the Data page where the vintage role is set and where **Backtest** sits in the sidebar. `refinery_margins.csv` has no as-of column, so the As-of card is not in this capture. No capture of the As-of card or of the Backtest tab with results is available: no bundled example dataset has a vintage column, and I did not draw one.

## Summary

- `create_vintage_data` makes revisions; `validate_vintage_data` checks structure only; `select_vintage` answers "what did we know on day D".
- Fold count and windows follow from `initial`, `assess`, `skip` or `step`, `lag`, `expanding` and `slice_limit`; read them with `describe()` before trusting a backtest.
- `training()` shows unrevised recent months, `testing()` scores against the final outcome, and `audit_point_in_time` checks the fold.

## Exercises

1. For `initial=18`, `assess=6`, `step=2` on the 48-month table, predict the fold count, then check it with `len(cv)`.
2. Build a table with `n_revisions=5` and `revision_lag="2 months"`. How many months at the end of `training()` still differ from the final series?
3. Set `future_predictors="unavailable"` and read the audit frame. Which row changes, and why?
