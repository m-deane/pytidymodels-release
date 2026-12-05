# Vintage data backtesting

Point-in-time backtesting scores a workflow on the revisions that had been published by each forecast date. [Chapter 52](../../chapters/28-vintage-backtesting.md) teaches `VintageCV`, `BacktestResults` and the plot functions. [Chapter 56](../../chapters/93-point-in-time-backtests.md) covers `future_predictors`, fills, panel guards and `step=`. This page is the short form of that API.

`VintageCV` is constructed from a frame that already carries an as-of column. It is not fitted itself, and it is not given a list of vintage labels. You iterate it. `WorkflowSet.fit_backtests` is what fits the workflows.

## Build a VintageCV

`step` is keyword-only. It is the origin stride, counted in unique observation dates (an int, a period string such as `"1 month"`, or a `pd.Timedelta`). The default `step=None` keeps the legacy stride `skip + assess`. A nonzero `skip` together with `step` raises `ValueError`. With `expanding=True` only the training end advances; with `expanding=False` the window start and end both advance by `step`.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, create_vintage_data

rng = np.random.default_rng(7)
dates = pd.date_range("2020-01-01", periods=36, freq="MS")
final = pd.DataFrame({"date": dates, "x": rng.normal(0, 1, len(dates))})
final["y"] = 10 + 2.0 * final["x"] + rng.normal(0, 0.4, len(dates))
vintage = create_vintage_data(
    final,
    date_column="date",
    n_revisions=3,
    revision_std=0.05,
    revision_lag="1 month",
    seed=7,
)

vcv = VintageCV(
    data=vintage,
    as_of_col="as_of_date",
    date_column="date",
    initial=18,
    assess=3,
    step=3,
    expanding=True,
    outcome_col="y",
    future_predictors="persistence",
)
print(type(vcv).__name__, len(list(vcv)), vcv.step)
train, test = vcv[0].training(), vcv[0].testing()
print(len(train), len(test), int(test["x"].isna().sum()))
```

`outcome_col="y"` keeps the realised target on the test fold. `future_predictors="persistence"` fills an unpublished `x` with the last published training value. The default `future_predictors="unavailable"` leaves that `x` as `NaN`. Chapter 56 shows the three policies side by side.

## Fit a workflow set

`fit_backtests` takes the `VintageCV` as `resamples`. `on_all_failed` controls a backtest in which every workflow fails:

- `None` (the default) warns and also emits one `FutureWarning` that the default will become `"raise"`.
- `"warn"` emits one `UserWarning` and returns an empty `BacktestResults` with the failures in `.errors`.
- `"raise"` raises `ValueError`.

Partial failure never raises. Pass `on_all_failed="raise"` in a script that should stop on an empty backtest.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(7)
dates = pd.date_range("2020-01-01", periods=36, freq="MS")
final = pd.DataFrame({"date": dates, "x": rng.normal(0, 1, len(dates))})
final["y"] = 10 + 2.0 * final["x"] + rng.normal(0, 0.4, len(dates))
vintage = create_vintage_data(
    final, date_column="date", n_revisions=3, revision_std=0.05, revision_lag="1 month", seed=7,
)
vcv = VintageCV(
    data=vintage,
    as_of_col="as_of_date",
    date_column="date",
    initial=18,
    assess=3,
    step=3,
    expanding=True,
    outcome_col="y",
    future_predictors="persistence",
)
wf_set = WorkflowSet.from_cross(preproc={"base": "y ~ x"}, models={"linear": linear_reg()})
results = wf_set.fit_backtests(vcv, metrics=metric_set(rmse), on_all_failed="warn")
print(results.rank_results("rmse").head())
print(results.analyze_vintage_drift("rmse").head())
```

## Plots

The plot helpers take a `BacktestResults` and return a Plotly figure. `show` defaults to `False`.

```python
import numpy as np
import pandas as pd
from py_backtest import (
    VintageCV,
    create_vintage_data,
    plot_accuracy_over_time,
    plot_horizon_comparison,
    plot_revision_impact,
    plot_vintage_drift,
)
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(7)
dates = pd.date_range("2020-01-01", periods=36, freq="MS")
final = pd.DataFrame({"date": dates, "x": rng.normal(0, 1, len(dates))})
final["y"] = 10 + 2.0 * final["x"] + rng.normal(0, 0.4, len(dates))
vintage = create_vintage_data(
    final, date_column="date", n_revisions=3, revision_std=0.05, revision_lag="1 month", seed=7,
)
vcv = VintageCV(
    data=vintage,
    as_of_col="as_of_date",
    date_column="date",
    initial=18,
    assess=3,
    step=3,
    expanding=True,
    outcome_col="y",
    future_predictors="persistence",
)
results = WorkflowSet.from_cross(
    preproc={"base": "y ~ x"}, models={"linear": linear_reg()}
).fit_backtests(vcv, metrics=metric_set(rmse), on_all_failed="warn")
for plot in (
    plot_accuracy_over_time,
    plot_horizon_comparison,
    plot_vintage_drift,
    plot_revision_impact,
):
    fig = plot(results)
    print(plot.__name__, type(fig).__name__)
```

## Dashboard

The React dashboard's **Backtest** tab (`/dashboard/backtest`) runs `VintageCV` and `fit_backtests` on one model of a run, with a **Future predictors** select (`persistence`, `first_release`, `unavailable`); the Data tab's **As-of date** card sets the snapshot. Chapters 53, 54, 55 and 57 map each field.

## See also

* [Chapter 52](../../chapters/28-vintage-backtesting.md) — the backtest chapter
* [Chapter 56](../../chapters/93-point-in-time-backtests.md) — unpublished predictors, `step=`, and panel guards
* [Chapter 53](../../chapters/140-vintage-data-and-vintagecv-folds.md) — fold arguments one at a time
* [Chapter 54](../../chapters/141-running-backtests-and-reading-results.md) — running backtests and reading results
* [Chapter 55](../../chapters/142-judging-a-backtest.md) — significance, drift, revisions, importance
* [Chapter 57](../../chapters/143-point-in-time-policies-and-sensitivity.md) — policies and sensitivity on kept fits
* [py-backtest API](../api/backtest.md)
