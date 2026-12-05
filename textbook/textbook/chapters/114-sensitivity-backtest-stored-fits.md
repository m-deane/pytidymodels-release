# Chapter 144: Sensitivity on the fits a backtest kept

`importance_over_vintages` refits the workflow on every vintage. `BacktestResults.sensitivity` does not. It scores the `WorkflowFit` that `fit_backtests(..., keep_fits=True)` already stored, on the point-in-time test frame that vintage was evaluated on.

Without `keep_fits=True` the fold dicts hold predictions and metrics only. `sensitivity()` then raises `ValueError` and names the argument you left out. An old pickle, saved before the fits were stored, raises the same way.

## Learning Objectives

- Tell `fit_backtests(..., keep_fits=True)` from the default, and read the refusal
- Read the long frame (`wflow_id`, `fold_idx`, `vintage_date`, `feature`, `metric`, `value`) and `attrs['caveats']`
- See the point-in-time guard refuse a `persistence` backtest, where every test predictor is constant

## Nothing stored, nothing to score

Sixty months, two predictors, `x1` with a slope of 2 and `x2` with a slope of 0.1. Three revisions per month. The vintage design trains on 24 months and scores the next 3, stepping forward.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(1)
n = 60
x1 = rng.normal(size=n) * 5 + 50
x2 = rng.normal(size=n) * 5 + 50
base = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "x1": x1,
    "x2": x2,
    "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
})
vd = create_vintage_data(base, "date", n_revisions=3, seed=0)
cv = VintageCV(
    vd, "as_of_date", "date", initial="24 months", assess="3 months",
    skip="6 months", future_predictors="first_release", outcome_col="y",
)
wfs = WorkflowSet.from_workflows(
    [workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))],
    ids=["lm"],
)
plain = wfs.fit_backtests(cv)
try:
    plain.sensitivity(method="pfi")
except ValueError as exc:
    print(exc)
```

```text
BacktestResults holds no fitted models, so sensitivity() has nothing to score. Refit with fit_backtests(..., keep_fits=True) (or fit_backtests_grouped(..., keep_fits=True)). Results saved before keep_fits existed cannot be read this way.
```

The metrics from that backtest are still there. The fits are not.

```mermaid
flowchart LR
    A["fit_backtests(cv)"] --> B["fold: predictions and metrics"]
    A2["fit_backtests(cv, keep_fits=True)"] --> C["fold: predictions, metrics, fit, test frame"]
    B --> D["sensitivity() raises ValueError"]
    C --> E["sensitivity(method='pfi')"]
    E --> F["long frame: one row per fold, feature, metric"]
```

With `keep_fits=True` each of the 4 vintages below keeps its fit and the 3-month test frame it was scored on. The windows roll forward 9 months at a time, and the white tick marks each fold's vintage date:

![Four horizontal bars, one per fold, each with a blue training window of 24 months and an orange 3-month test window to its right; the bars step to the right from fold 0 to fold 3, with a white tick at the end of each training window.](../images/ch114_vintage_fold_layout.png)

*Synthetic monthly series, 60 months from January 2020 (seed 1), three revisions per month; windows read from `VintageCV(...).splits[i].get_vintage_info()`.*

## The long frame

`keep_fits=True` keeps each vintage's fit and its test frame. `sensitivity(method="pfi")` loops over those pairs. The result is a long data frame, one row per fold, feature and numeric score column. `importance` and `importance_std` both appear, under `metric`. `rank` is left out. Caveats from each fold land on `attrs['caveats']`, with `wflow_id` and `fold_idx` added.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(1)
n = 60
x1 = rng.normal(size=n) * 5 + 50
x2 = rng.normal(size=n) * 5 + 50
base = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "x1": x1,
    "x2": x2,
    "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
})
vd = create_vintage_data(base, "date", n_revisions=3, seed=0)
cv = VintageCV(
    vd, "as_of_date", "date", initial="24 months", assess="3 months",
    skip="6 months", future_predictors="first_release", outcome_col="y",
)
wfs = WorkflowSet.from_workflows(
    [workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))],
    ids=["lm"],
)
kept = wfs.fit_backtests(cv, keep_fits=True)
out = kept.sensitivity(method="pfi", wflow_id="lm", n_repeats=5)
print(list(out.columns))
imp = out[out["metric"] == "importance"]
print("folds", imp["fold_idx"].nunique())
print(imp.groupby("feature")["value"].mean().round(4).to_string())
print(imp.pivot(index="fold_idx", columns="feature", values="value").round(3).to_string())
print(sorted({item["code"] for item in out.attrs["caveats"]}), len(out.attrs["caveats"]))
print(out.attrs["caveats"][0]["fold_idx"], out.attrs["caveats"][0]["message"])
```

```text
['wflow_id', 'fold_idx', 'vintage_date', 'feature', 'metric', 'value']
folds 4
feature
x1    2.6694
x2    0.0726
feature      x1     x2
fold_idx              
0         2.140  0.000
1         0.708 -0.041
2         3.990  0.296
3         3.839  0.035
['correlated_features', 'small_sample'] 6
0 Only 3 rows; rankings and curves can change with a different sample.
```

Four vintages, each scored on 3 months. Mean importance is 2.67 for `x1` and 0.07 for `x2`, which follows the slopes of 2 and 0.1. Fold 1 is the weak one: `x1` falls to 0.708 and `x2` goes slightly negative. With 3 rows and 5 shuffles, a negative drop is a shuffle that happened to land closer to the truth.

![PFI importance of x1 and x2 on the four stored vintages. x1 stays positive and jumps at the last two vintages; x2 stays near zero.](../images/ch114_vintage_importance.png)

The dates on that chart are December 2021, September 2022, June 2023 and March 2024. Every fold carries `small_sample` ("Only 3 rows"). Two of the six caveat rows are `correlated_features`. The single-fit metadata in Chapter 143 has no `fold_idx`. Here each caveat names the fold it came from.

`importance_over_vintages` answers a different question: it refits on each analysis window and scores the next window, and it does that whether or not you kept the fits. Use it when you want the importance of a refit. Use `sensitivity()` when you want the importance of the model you already backtested.

## When the test block cannot be permuted

`future_predictors="persistence"` fills unpublished predictors with the last training value. On a short test block those columns are then constant, and shuffling them changes nothing. The guard raises `SensitivityError` before a zero importance can be written down. The message names the workflow, the fold, and the policy.

```python
import numpy as np
import pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_sensitivity import SensitivityError
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(1)
n = 60
x1 = rng.normal(size=n) * 5 + 50
x2 = rng.normal(size=n) * 5 + 50
base = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "x1": x1,
    "x2": x2,
    "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
})
vd = create_vintage_data(base, "date", n_revisions=3, seed=0)
cv = VintageCV(
    vd, "as_of_date", "date", initial="24 months", assess="3 months",
    skip="6 months", future_predictors="persistence", outcome_col="y",
)
wfs = WorkflowSet.from_workflows(
    [workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))],
    ids=["lm"],
)
kept = wfs.fit_backtests(cv, keep_fits=True)
try:
    kept.sensitivity(method="pfi")
except SensitivityError as exc:
    print(exc)
```

```text
wflow_id='lm' fold_idx=0: split fold 0: every analysed predictor (x1, x2) is constant or all-NaN in the assessment rows (future_predictors=persistence), so importance is undefined. future_predictors='unavailable' blanks and 'persistence' flattens the test predictors. Use future_predictors='first_release' or list the predictors known ahead of time in known_in_advance=[...].
```

`first_release`, used in the figure above, keeps the first published value of a predictor that was already out by the vintage date. That column still varies across the 3 test months, so the permutation has something to destroy. A column you truly know ahead of the vintage (a calendar, a scheduled outage) belongs in `known_in_advance`, and the guard leaves it alone.

## Summary

- A backtest without `keep_fits=True` raises `ValueError` from `sensitivity()` and tells you to refit.
- With the fits kept, mean PFI on `x1` is 2.669 and on `x2` is 0.073, over 4 vintages of 3 rows. Six caveat rows record `small_sample` and `correlated_features`.
- `future_predictors="persistence"` raises `SensitivityError` on fold 0, because both predictors are constant in the test block.

## Exercises

1. Call `kept.sensitivity(method="pfi", variables=["x1"], caveats=False)` on the `first_release` result. What is `set(out["feature"])`, and what is `out.attrs["caveats"]`?
2. Pass `wflow_id="nope"`. Which exception do you get, and does it name the known id `lm`?
3. Run `importance_over_vintages(method="pfi")` on the same `first_release` backtest. The column set changes. Which columns appear there that `sensitivity()` does not have?
