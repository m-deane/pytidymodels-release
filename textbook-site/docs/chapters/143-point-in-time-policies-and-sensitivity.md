# Chapter 57: Point-in-time policies, known-in-advance inputs and sensitivity on kept fits

Purpose: a reference for the four `future_predictors` policies, the `known_in_advance` exemption, the audit that checks a fold, and the sensitivity readers that work on the fits a backtest kept. Chapter 56 walks one scenario end to end; this chapter is the decision guide with each behaviour shown on one small synthetic table. All data is synthetic and every output comes from the code beside it.

## Learning Objectives

- Say what `testing()` returns for an unpublished predictor under `"unavailable"`, `"persistence"`, `"first_release"` and a callable
- Use `known_in_advance` for calendar and scheduled inputs, and know why `persistence` is wrong for a calendar column
- Read `audit_point_in_time` for each policy
- Name the errors the library raises for a bad policy, a missing `outcome_col`, a bad exempt column and a bad callable
- Run `BacktestResults.sensitivity()` on kept fits and read the point-in-time guard
- Map the policies to the dashboard's Future predictors select

## 143.1 The same fold under five settings

The table has a persistent driver `x` and a calendar column `month`. `create_vintage_data(..., noise_cols=["y", "x"])` revises only `y` and `x`, so `month` is exact in every release. For fold 0 the block prints the test-window values of `x` and `month`, and the audit flag `unpublished_predictors_blank`.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data, audit_point_in_time

rng = np.random.default_rng(143)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x = 50 + np.cumsum(rng.normal(0, 1, n)); y = 10 + 0.8 * x + rng.normal(0, 2, n)
final = pd.DataFrame({"date": dates, "y": y, "x": x, "month": dates.month.astype(float)})
vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=143,
                           noise_cols=["y", "x"])

def trailing_mean(train_frame, test_keys):
    """Fill x with the mean of its last 6 published months; leave month alone."""
    return test_keys.assign(x=train_frame.sort_values("date")["x"].tail(6).mean())

def make(policy, **kw):
    return VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
                     outcome_col="y", future_predictors=policy, expanding=True, **kw)

settings = {"unavailable": make("unavailable"),
            "persistence": make("persistence"),
            "first_release": make("first_release"),
            "callable (trailing mean of x)": make(trailing_mean),
            "unavailable + known_in_advance=['month']": make("unavailable", known_in_advance=["month"])}
print("final x in the test window:", final["x"].iloc[36:39].round(2).tolist(),
      "| final month:", final["month"].iloc[36:39].tolist())
for name, cv in settings.items():
    t = cv[0].testing()
    ok = audit_point_in_time(cv[0]).set_index("check")["ok"]
    print(f"{name:42s} x={t['x'].round(2).tolist()} month={t['month'].tolist()} "
          f"blank_check_ok={bool(ok['unpublished_predictors_blank'])}")
```

```text
final x in the test window: [51.59, 51.54, 51.0] | final month: [1.0, 2.0, 3.0]
unavailable                                x=[nan, nan, nan] month=[nan, nan, nan] blank_check_ok=True
persistence                                x=[53.6, 53.6, 53.6] month=[12.0, 12.0, 12.0] blank_check_ok=False
first_release                              x=[52.47, 50.66, 54.47] month=[1.0, 2.0, 3.0] blank_check_ok=False
callable (trailing mean of x)              x=[52.19, 52.19, 52.19] month=[nan, nan, nan] blank_check_ok=False
unavailable + known_in_advance=['month']   x=[nan, nan, nan] month=[1.0, 2.0, 3.0] blank_check_ok=True
```

Read the rows. `unavailable` blanks both columns, and its audit row is `True`. `persistence` copies the last training value into every test month: `x` is constant at its last published value, but `month` is 12 for all three months, which is wrong for a calendar column. That is the case for `known_in_advance`: the last row keeps the true months 1, 2, 3 while `x` stays blank. `first_release` returns the first release of each test month, published after the forecast date, so it is not point-in-time (it emits a `FutureWarning` once per `VintageCV`, which I suppressed above). The callable fills what it returns and leaves other columns blank, so `month` is NaN in its row. For the three fill settings the audit row `unpublished_predictors_blank` is `False` by design: it reports that unpublished keys carry values, which is the setting, not a bug.

## 143.2 What the library refuses

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data

rng = np.random.default_rng(143)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x = 50 + np.cumsum(rng.normal(0, 1, n)); y = 10 + 0.8 * x + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x": x}), date_column="date",
                           n_revisions=3, revision_std=0.03, seed=143)
base = dict(as_of_col="as_of_date", date_column="date", initial=36, assess=3)

def show(label, fn):
    try:
        fn()
        print(label, "-> accepted")
    except ValueError as err:
        print(label, "->", str(err)[:120])

show("persistence without outcome_col", lambda: VintageCV(vint, future_predictors="persistence", **base)[0].testing())
show("known_in_advance=['y']", lambda: VintageCV(vint, outcome_col="y", known_in_advance=["y"], **base))
show("unknown policy 'nope'", lambda: VintageCV(vint, outcome_col="y", future_predictors="nope", **base))
show("callable that fills the outcome", lambda: VintageCV(
    vint, outcome_col="y", future_predictors=lambda tr, keys: keys.assign(y=0.0), **base)[0].testing())
```

```text
persistence without outcome_col -> future_predictors="persistence" or a callable requires outcome_col, so the test target is never overwritten by the fill
known_in_advance=['y'] -> known_in_advance must list predictor columns only; got 'y' (outcome column)
unknown policy 'nope' -> future_predictors must be one of "unavailable", "first_release", "persistence", or a callable fill(train_frame, test_key
callable that fills the outcome -> future_predictors callable output must not contain ['y'] (the outcome and as-of columns are never filled)
```

The default is `"unavailable"`. `"persistence"` and a callable need `outcome_col` so the fill can never overwrite the test target. A callable may return the blanked keys with any subset of the blanked columns; extra, missing or duplicated keys, the outcome or as-of column, or an unknown column raise. Keys that already have a published revision keep their published values.

## 143.3 Per-group persistence on a panel

With `group_col`, `persistence` takes the last value inside each group. The block builds two series with different levels and prints the filled test value per group.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data

rng = np.random.default_rng(143)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
parts = []
for i, (g, level) in enumerate({"north": 50, "south": 120}.items()):
    x = level + np.cumsum(rng.normal(0, 1, n))
    f = pd.DataFrame({"date": dates, "y": 5 + 0.5 * x + rng.normal(0, 2, n), "x": x})
    v = create_vintage_data(f, date_column="date", n_revisions=3, revision_std=0.03, seed=30 + i)
    v["region"] = g
    parts.append(v)
panel = pd.concat(parts, ignore_index=True)

cv = VintageCV(panel, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True, group_col="region")
t = cv[0].testing()
print(t.groupby("region")["x"].agg(["count", "nunique", "first"]).round(2).to_string())
last = cv[0].training().groupby("region").tail(1)[["region", "date", "x"]]
print(last.round(2).to_string(index=False))
```

```text
        count  nunique   first
region                        
north       3        1   54.83
south       3        1  131.69
region       date      x
 north 2021-12-01  54.83
 south 2021-12-01 131.69
```

Each group's test months carry that group's own last published value; without `group_col` the call raises (Chapter 54) because vintage selection would collapse the groups.

## 143.4 Sensitivity on kept fits

`fit_backtests(..., keep_fits=True)` keeps each fold's fitted workflow and its point-in-time test frame. `BacktestResults.sensitivity(method="pfi", wflow_id=None, variables=None, caveats=True, **kwargs)` scores those fits on those test frames and refits nothing; `BacktestResultsGrouped.sensitivity` does the same per group. It returns a long frame `[wflow_id, fold_idx, vintage_date, feature, metric, value]`, with per-fold caveats in `attrs['caveats']`. A result made without `keep_fits` raises `ValueError`. The guard of Chapter 55 applies: when every analysed predictor is constant or blank in a test window, it raises `SensitivityError`.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_sensitivity.exceptions import SensitivityError
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(143)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x = 50 + np.cumsum(rng.normal(0, 1, n)); z = rng.normal(0, 1, n)
y = 10 + 0.8 * x + 2 * z + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x": x, "z": z}), date_column="date",
                           n_revisions=3, revision_std=0.03, seed=143)
ws = WorkflowSet.from_cross(preproc=["y ~ x + z"], models=[linear_reg()])

def run(policy, keep=True, **kw):
    cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
                   outcome_col="y", future_predictors=policy, expanding=True, **kw)
    return ws.fit_backtests(cv, metrics=metric_set(rmse), keep_fits=keep)

try:
    run("persistence").sensitivity(method="pfi", n_repeats=3)
except SensitivityError as err:
    print("persistence ->", str(err)[:140])
try:
    run("persistence", keep=False).sensitivity(method="pfi")
except ValueError as err:
    print("no keep_fits ->", str(err)[:110])

res = run("persistence", known_in_advance=["z"])          # z is declared a scheduled input
s = res.sensitivity(method="pfi", n_repeats=3)
imp = s[s["metric"] == "importance"]
print(s.columns.tolist())
print(imp.groupby("feature")["value"].agg(["count", "mean", "min", "max"]).round(3).to_string())
print("caveat codes:", sorted({c["code"] for c in s.attrs["caveats"]}))
```

```text
persistence -> wflow_id='prep_1_linear_reg' fold_idx=0: split fold 0: every analysed predictor (x, z) is constant or all-NaN in the assessment rows (future
no keep_fits -> BacktestResults holds no fitted models, so sensitivity() has nothing to score. Refit with fit_backtests(..., k
['wflow_id', 'fold_idx', 'vintage_date', 'feature', 'metric', 'value']
         count  mean    min    max
feature                           
x            8  0.00  0.000  0.000
z            8 -0.31 -3.377  2.718
caveat codes: ['small_sample']
```

The numbers deserve one warning. With `known_in_advance=["z"]` only `z` varies in each three-row test window, so `x` has importance exactly 0 by construction and the per-fold importance of `z` rests on three rows (the `small_sample` caveat says so). The method is useful for finding which declared-known driver the fits lean on and for checking that a model is not using a leaked column; it is not a measure of how much `x` matters.

## 143.5 Choosing a policy

```mermaid
flowchart TD
    A["Is the predictor known at the forecast date?"] -->|"yes: calendar, scheduled"| B["known_in_advance"]
    A -->|"no"| C["Can the model take NaN?"]
    C -->|"yes"| D["unavailable (strict)"]
    C -->|"no"| E["Slow-moving driver?"]
    E -->|"yes"| F["persistence"]
    E -->|"no"| G["callable fill"]
    A -.->|"upper bound only"| H["first_release (not point-in-time)"]
```

| Policy | Point-in-time | Needs | Use when | Danger |
|---|---|---|---|---|
| `unavailable` (default) | yes | a model that takes NaN, or no unpublished predictors | strict backtest, or lag-only features | most sklearn models fail every fit (Chapter 54, `on_all_failed`) |
| `persistence` | yes | `outcome_col` | slow-moving drivers | flat forecasts; wrong for calendar columns (use `known_in_advance`) |
| `first_release` | no | nothing | an upper bound on what perfect foresight of the first release would give | flatters the score; emits `FutureWarning` |
| callable | yes if it uses only `train_frame` | `outcome_col` | your own bet (trailing mean, seasonal profile) | must return only blanked keys and columns |
| `known_in_advance` | yes if the input really is known | the column list | calendar, holidays, scheduled inputs | declaring an unpublished driver known is leakage |

## 143.6 Dashboard

The **Backtest** tab's **Future predictors** select (`FUTURE_PREDICTOR_OPTIONS` in `features/backtest/BacktestTab.tsx`) offers three of the four policies, with these labels and help texts:

- **Last known value** (`persistence`): the test predictor takes its last value in the fold's training rows. Point-in-time. This is the tab's starting value, and the route's default when the outcome column is known (`unavailable` otherwise).
- **First release (not point-in-time)** (`first_release`): scores can look better than a live forecast would.
- **Leave blank (strict)** (`unavailable`): strictly point-in-time, but most models cannot predict from blank inputs.

The request model `VintageCVConfig` in `api/routes/backtest.py` types `future_predictors` as `Literal["unavailable", "first_release", "persistence"]`, so the dashboard has no callable and no `known_in_advance` control; use the library for those. The route builds `VintageCV` for one series, and a table with several rows for the same observation date and vintage is refused with a 422. On the **Data** tab, the **As-of date** card (Chapter 53) produces the snapshot the model is fitted on; the backtest uses every vintage published by that as-of date, so each fold trains on the latest release published by its own forecast date and nothing later.

![The Backtest tab after a run on the synthetic GDIST vintage table: Drift Summary, fold RMSE by vintage, accuracy over time and the Summary Metrics table](../images/dash/dash_backtest_results.png)

The Drift Summary flags the last three vintages as 47.1% worse in RMSE than the earlier ones (recent 15.039, earlier 10.225), while the trend across all vintages reads stable. The Summary Metrics table gives RMSE 12.6321, MAE 11.2918 and R² -4.8413 averaged over folds, with a standard deviation across folds and the CV column. A negative R² means the refit linear model did worse than predicting the mean on those folds; that is what this synthetic panel produced, and I report it as is.

![Horizon Comparison: RMSE rises from about 7.5 at 1M ahead to about 14.7 at 6M ahead](../images/dash/dash_backtest_horizon.png)

![Vintage Drift: fold RMSE with the percentage change from the first vintage as bars](../images/dash/dash_backtest_vintage_drift.png)

![Revision Impact: mean and largest absolute revision per input, final minus first release](../images/dash/dash_backtest_revision_impact.png)

The captures use the synthetic GDIST gasoil-spread generator (`_md/__data/generate_gdist_fvm_synthetic.py`, plant GOE_NW) turned into a vintage table, with a `linear_reg` and a `rand_forest` fitted on it; the backtest refits the linear model on 8 vintages with a 6-month horizon and the default 'Last known value' future-predictor policy, as of 2023-12-31. The numbers are synthetic and show how the page reads, not how any real series behaves.

## Summary

- `unavailable` is strict, `persistence` and a callable are point-in-time fills, `first_release` is not.
- `known_in_advance` is for inputs really known at forecast time; `persistence` on a calendar column copies the last month into every test month.
- Read the audit's `unpublished_predictors_blank` row as a statement of the setting.
- Sensitivity on kept fits scores what was backtested; the guard refuses windows where nothing varies.

## Exercises

1. Add a `quarter` column and exempt it with `known_in_advance`. What does a `persistence` fold show for it without the exemption?
2. Write a callable that fills `x` with the value from 12 months before each test month, using only `train_frame`. Run the audit.
3. Run `sensitivity(method="oat")` on the kept fits and compare its caveats with `pfi`.
