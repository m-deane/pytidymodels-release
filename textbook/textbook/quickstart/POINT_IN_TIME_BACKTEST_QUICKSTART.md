# Point-in-time backtests

`py_backtest` scores a model on what had been published by a vintage date. Chapter 52 builds the split. Chapter 56 is the fill policy. Chapter 148 runs the audit next to a signal and a decision. This page is the two checks that are easy to skip: the fold audit, and a horizon that appears only once.

## Audit one fold

`audit_point_in_time` is exported from `py_backtest`. Pass a `VintageRSplit` (`cv[0]`). Read `ok`. Set `outcome_col` or the realized outcome stays off the test frame.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, audit_point_in_time, create_vintage_data

rng = np.random.default_rng(0)
base = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=12, freq="MS"),
    "x": rng.normal(size=12),
    "y": rng.normal(size=12),
    "g": ["a", "b"] * 6,
})
vintage = create_vintage_data(base, "date", n_revisions=1, seed=0)
cv = VintageCV(
    vintage, "as_of_date", "date", initial=3, assess=1, outcome_col="y", group_col="g"
)
frame = audit_point_in_time(cv[0])
print(frame[["check", "ok"]].to_string(index=False))
```

```text
                           check   ok
train_as_of_on_or_before_vintage True
           train_dates_in_window True
            test_dates_in_window True
                 outcome_col_set True
    unpublished_predictors_blank True
```

A missing group column on a panel raises `ValueError` and names `group_col`. The spelling `group_col="regoin"` raises `group_col column(s) ['regoin'] not found in data`.

`validate_vintage_data` raises when an as-of timestamp is missing or earlier than the observation. Signals use a different rule: a vintage on a later calendar day raises `VintageIntegrityError`. The skills hook `pit_leak` refuses a predictor whose `revision_date` is after `as_of`. Those three checks stay separate. Chapter 148 prints the audit. It does not collapse the three rules into one.

## One prediction, one vintage

`compute_horizon_metrics()` pools vintages and skips a horizon with fewer than 2 predictions. If that happens to every horizon you get a `UserWarning` that says `fewer than 2`. `by_vintage=True` adds `vintage_date` and keeps the row.

```python
import warnings
import pandas as pd
from py_backtest import BacktestResults
from py_yardstick import rmse

results = BacktestResults({"wf": {"folds": [{
    "metrics": pd.DataFrame({"metric": ["rmse"], "value": [0.5]}),
    "predictions": pd.DataFrame({
        "date": [pd.Timestamp("2020-03-01")],
        "actual": [1.0],
        ".pred": [1.5],
    }),
    "vintage_info": {
        "vintage_date": pd.Timestamp("2020-02-01"),
        "n_test_obs": 1,
        "forecast_horizon": pd.Timedelta(days=28),
    },
}]}})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pooled = results.compute_horizon_metrics(metrics_list=[rmse])
print("empty", pooled.empty)
by_vintage = results.compute_horizon_metrics(metrics_list=[rmse], by_vintage=True)
print(by_vintage[["wflow_id", "relative_horizon", "metric", "value"]].to_string(index=False))
print("fewer than 2" in str(caught[0].message))
```

```text
empty True
wflow_id relative_horizon metric  value
      wf         1M ahead   rmse    0.5
True
```

## More depth

- [Chapter 53](../chapters/140-vintage-data-and-vintagecv-folds.md): every `VintageCV` argument and the fold windows it produces
- [Chapter 54](../chapters/141-running-backtests-and-reading-results.md): `fit_backtests`, `fit_backtests_grouped` and the result frames
- [Chapter 55](../chapters/142-judging-a-backtest.md): Diebold-Mariano, drift, revisions, `importance_over_vintages`
- [Chapter 57](../chapters/143-point-in-time-policies-and-sensitivity.md): the four `future_predictors` policies, `known_in_advance`, sensitivity on kept fits

In the React dashboard the Data tab's As-of date card and the Backtest tab run this workflow; the Backtest tab's Future predictors select offers `persistence`, `first_release` and `unavailable`.
