# Chapter 54: Running backtests and reading the results

Purpose: run a `WorkflowSet` over `VintageCV` folds with `fit_backtests` and `fit_backtests_grouped`, and read every result frame: metrics by vintage, rankings, tidy and glance views, errors, horizon metrics, directional accuracy and per-group comparisons. Every output is produced by the code beside it; the data is synthetic (seeded generators, no real series).

## Learning Objectives

- Run `WorkflowSet.fit_backtests` and read `collect_metrics`, `rank_results`, `tidy`, `glance`, `best_value` and `extract_best_workflow`
- Use `keep_fits`, `on_all_failed` and `.errors` correctly
- Read the horizon frames: `collect_predictions_by_horizon`, `compute_horizon_metrics`, `analyze_forecast_horizon`
- Score direction with `compute_directional_accuracy`
- Run a panel with `fit_backtests_grouped` and read `compare_groups`, `analyze_group_stability`, `identify_problem_groups`, `test_group_differences`
- Say where the dashboard's Backtest tab shows the same numbers

```mermaid
flowchart LR
    A["WorkflowSet"] --> C["fit_backtests(cv)"]
    B["VintageCV folds"] --> C
    C --> D["BacktestResults"]
    D --> E["collect_metrics, rank_results"]
    D --> F["collect_predictions_by_horizon"]
    D --> G[".errors for failed fits"]
```

## 141.1 fit_backtests

`WorkflowSet.fit_backtests(resamples, metrics=None, group_col=None, n_jobs=None, verbose=False, suppress_warnings=False, on_all_failed=None, keep_fits=False)` fits every workflow on every vintage fold. `resamples` is the `VintageCV`. Passing `group_col` here is deprecated: call `fit_backtests_grouped` instead.

The set below crosses two formulas with two models: four workflows, eight expanding folds. The outcome is scored against the final release; predictors for the test months are filled by `future_predictors="persistence"` (Chapter 57 covers the policies).

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg, rand_forest
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae, r_squared

rng = np.random.default_rng(141)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
final = pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})
vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=141)

cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)
ws = WorkflowSet.from_cross(preproc=["y ~ x1 + x2", "y ~ x1"],
                            models=[linear_reg(), rand_forest(trees=50).set_mode("regression")])
res = ws.fit_backtests(cv, metrics=metric_set(rmse, mae, r_squared), keep_fits=True)

print(type(res).__name__, "| folds:", len(cv), "| workflows:", len(ws.workflows))
print("errors:", res.errors)
m = res.collect_metrics()                       # one row per workflow x vintage x metric
print(m.head(6).round(3).to_string(index=False))
print(res.collect_metrics(by_vintage=False).round(3).to_string(index=False))
```

```text
BacktestResults | folds: 8 | workflows: 4
errors: {}
   metric  value          wflow_id vintage_date  n_obs forecast_horizon
     rmse  3.602 prep_1_linear_reg   2021-12-01      3          31 days
      mae  3.156 prep_1_linear_reg   2021-12-01      3          31 days
r_squared -3.303 prep_1_linear_reg   2021-12-01      3          31 days
     rmse  2.273 prep_1_linear_reg   2022-03-01      3          31 days
      mae  1.946 prep_1_linear_reg   2022-03-01      3          31 days
r_squared -0.036 prep_1_linear_reg   2022-03-01      3          31 days
          wflow_id    metric  value
 prep_1_linear_reg       mae  2.821
 prep_1_linear_reg r_squared -1.319
 prep_1_linear_reg      rmse  3.274
prep_1_rand_forest       mae  3.070
prep_1_rand_forest r_squared -1.837
prep_1_rand_forest      rmse  3.444
 prep_2_linear_reg       mae  2.625
 prep_2_linear_reg r_squared -1.331
 prep_2_linear_reg      rmse  3.147
prep_2_rand_forest       mae  2.913
prep_2_rand_forest r_squared -1.501
prep_2_rand_forest      rmse  3.265
```

`collect_metrics(by_vintage=True)` is long: one row per workflow, vintage and metric, with `n_obs` and `forecast_horizon`. `by_vintage=False` averages over vintages. `summarize=True` adds `mean`, `std` and `count` per vintage group.

Note the negative `r_squared` on some folds. A fold scores three test months, so one bad month moves R-squared a long way; read RMSE and the spread across folds before R-squared on a short test window.

![Left, RMSE per vintage for four workflows, moving between about 1.5 and 5.5. Right, RMSE at 1, 2 and 3 months ahead for the same four workflows.](../images/ch141_fold_and_horizon_rmse.png)

*Synthetic series, seed 141, 60 months, eight expanding folds of three test months. Left: `collect_metrics()` RMSE rows by vintage date; right: `compute_horizon_metrics()` RMSE.*

The standard deviation of fold RMSE is 0.97 for `prep_1_linear_reg` against a mean of 3.27, and 0.72 against 3.15 for `prep_2_linear_reg`: the gap between workflows is smaller than the spread across folds. The horizon bars for the linear model on `x1 + x2` are 3.10, 3.14 and 3.89 for 1, 2 and 3 months ahead, which is not a clean rise either.

## 141.2 Ranking and the tidy views

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg, rand_forest
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae, r_squared

rng = np.random.default_rng(141)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=141)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)
ws = WorkflowSet.from_cross(preproc=["y ~ x1 + x2", "y ~ x1"],
                            models=[linear_reg(), rand_forest(trees=50).set_mode("regression")])
res = ws.fit_backtests(cv, metrics=metric_set(rmse, mae, r_squared))

print(res.rank_results("rmse").round(3).to_string(index=False))
print(res.rank_results("rmse", type="long").round(3).to_string(index=False))
wid, row = res.extract_best_workflow("rmse")
print("best:", wid, "| best_value('rmse') =", round(res.best_value("rmse"), 4))
print(res.rank_results("r_squared", n=2).round(3).to_string(index=False))
print(res.glance().to_string(index=False))
print(res.tidy().head(3).round(3).to_string(index=False))
```

```text
 rank           wflow_id  mean_rmse  std_rmse  n_vintages
    1  prep_2_linear_reg      3.147     0.721           8
    2 prep_2_rand_forest      3.265     0.863           8
    3  prep_1_linear_reg      3.274     0.966           8
    4 prep_1_rand_forest      3.444     1.117           8
 rank           wflow_id metric  mean  std_err  n
    1  prep_2_linear_reg   rmse 3.147    0.255  8
    2 prep_2_rand_forest   rmse 3.265    0.305  8
    3  prep_1_linear_reg   rmse 3.274    0.342  8
    4 prep_1_rand_forest   rmse 3.444    0.395  8
best: prep_2_linear_reg | best_value('rmse') = 3.1469
 rank          wflow_id  mean_r_squared  std_r_squared  n_vintages
    1 prep_1_linear_reg          -1.319          1.222           8
    2 prep_2_linear_reg          -1.331          1.611           8
          wflow_id  n_vintages  n_errors date_col
 prep_1_linear_reg           8         0     date
prep_1_rand_forest           8         0     date
 prep_2_linear_reg           8         0     date
prep_2_rand_forest           8         0     date
         wflow_id vintage_date    metric  value  n_obs forecast_horizon
prep_1_linear_reg   2021-12-01      rmse  3.602      3          31 days
prep_1_linear_reg   2021-12-01       mae  3.156      3          31 days
prep_1_linear_reg   2021-12-01 r_squared -3.303      3          31 days
```

`rank_results(metric, by_vintage=False, n=5, maximize=None, type="wide")` averages the metric over vintages and orders the workflows. The direction comes from the metric name (`rmse` lowest first, `r_squared` highest first); pass `maximize=` to override. The long form carries a standard error over folds, `std_err`, which is the number to compare against the gap between ranks: here the gap between first and second is smaller than one standard error, so the ranking is not decisive. `best_value` returns the rank-1 mean as a float. `glance()` is one row per workflow with fold and error counts; `tidy()` is the per-vintage metric frame.

## 141.3 Raw predictions, horizons and directional accuracy

`collect_predictions()` returns `.pred`, `actual`, `residual`, `date`, `wflow_id` and `vintage_date`. `collect_predictions_by_horizon(horizon_freq=None, zero_based=None)` adds a `relative_horizon` label such as `1M ahead`, counting the position of each test date inside its fold. `compute_horizon_metrics(metrics_list=None, zero_based=None, by_vintage=False)` scores each workflow by horizon (default metrics RMSE, MAE and MAPE).

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(141)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n))
y = 10 + 0.8 * x1 + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=141)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)
res = WorkflowSet.from_cross(preproc=["y ~ x1"], models=[linear_reg()]).fit_backtests(
    cv, metrics=metric_set(rmse))

ph = res.collect_predictions_by_horizon()
print(ph[["date", "vintage_date", "relative_horizon", ".pred", "actual"]].head(6).round(2).to_string(index=False))
print(res.compute_horizon_metrics().round(3).to_string(index=False))
print(res.compute_horizon_metrics(by_vintage=True).head(3).round(3).to_string(index=False))

# direction vs a reference known at the as-of date: here, the last training outcome of each fold
ref_rows = []
for fold in cv:
    last_y = fold.training().sort_values("date")["y"].iloc[-1]
    v = fold.get_vintage_info()["vintage_date"]
    for d in fold.testing()["date"]:
        ref_rows.append({"vintage_date": v, "date": d, "forward_price": last_y})
ref = pd.DataFrame(ref_rows)
hit = res.compute_directional_accuracy(ref, reference_col="forward_price", by="horizon")
print(hit.round(3).to_string(index=False))
```

```text
      date vintage_date relative_horizon  .pred  actual
2022-01-01   2021-12-01         1M ahead  49.30   49.12
2022-02-01   2021-12-01         2M ahead  49.30   46.87
2022-03-01   2021-12-01         3M ahead  49.30   46.07
2022-04-01   2022-03-01         1M ahead  47.33   46.55
2022-05-01   2022-03-01         2M ahead  47.33   46.69
2022-06-01   2022-03-01         3M ahead  47.33   47.35
         wflow_id relative_horizon metric  value
prep_1_linear_reg         1M ahead   rmse  2.088
prep_1_linear_reg         1M ahead    mae  1.198
prep_1_linear_reg         1M ahead   mape  2.425
prep_1_linear_reg         2M ahead   rmse  3.936
prep_1_linear_reg         2M ahead    mae  3.373
prep_1_linear_reg         2M ahead   mape  7.581
prep_1_linear_reg         3M ahead   rmse  2.462
prep_1_linear_reg         3M ahead    mae  2.032
prep_1_linear_reg         3M ahead   mape  4.269
         wflow_id vintage_date relative_horizon metric  value
prep_1_linear_reg   2021-12-01         1M ahead   rmse  0.179
prep_1_linear_reg   2021-12-01         1M ahead    mae  0.179
prep_1_linear_reg   2021-12-01         1M ahead   mape  0.364
         wflow_id relative_horizon  n  n_hits  hit_rate  ci_lower  ci_upper  n_asof
prep_1_linear_reg         1M ahead  8       7     0.875     0.529     0.978       8
prep_1_linear_reg         2M ahead  8       4     0.500     0.215     0.785       8
prep_1_linear_reg         3M ahead  8       6     0.750     0.409     0.929       8
```

The predictions are the same value for all three test months of a fold, because persistence fills `x1` with its last published value. That is the honest point-in-time forecast for a model with no forward information. With 8 folds the horizon RMSEs are not monotone (1M, 2M and 3M ahead above), so treat the horizon profile as noisy rather than as a finding. `compute_directional_accuracy` scores `sign(.pred - ref) == sign(actual - ref)` with a Wilson interval; `n_asof` counts distinct as-of dates, and because overlapping targets are serially dependent, `n` overstates the effective sample size. The reference here is a stand-in I built from the fold's own training data (the last known outcome); in practice it is a forward price known at the vintage date.

## 141.4 Keeping the fits and handling total failure

`keep_fits=True` stores each fold's fitted workflow and test frame, which `BacktestResults.sensitivity()` uses (Chapter 57). The default `False` keeps memory low. `on_all_failed` decides what happens when every workflow fails on every fold: `None` warns and also emits one `FutureWarning` saying the default will become `"raise"`; `"warn"` returns an empty result with `.errors`; `"raise"` raises `ValueError` naming the failure count, the first error and the `persistence` / `known_in_advance` hint. Partial failures never raise.

```python
import warnings
import numpy as np, pandas as pd
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(141)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n))
y = 10 + 0.8 * x1 + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=141)
# strict mode blanks x1 in every test window; the formula drops those rows, leaving nothing to predict
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="unavailable", expanding=True)
ws = WorkflowSet.from_cross(preproc=["y ~ x1"], models=[linear_reg()])

try:
    ws.fit_backtests(cv, metrics=metric_set(rmse), on_all_failed="raise")
except ValueError as err:
    print("raise ->", str(err)[:230])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = ws.fit_backtests(cv, metrics=metric_set(rmse), on_all_failed="warn")
print("warn ->", sorted({w.category.__name__ for w in caught}), "| metrics rows:", len(out.collect_metrics()),
      "| errors keys:", list(out.errors))
```

```text
raise -> All 1 backtest fit(s) failed; no results were produced. First error: Workflow 'prep_1_linear_reg' failed: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by LinearRegression. With future_predictors='un
warn -> ['DeprecationWarning', 'UserWarning'] | metrics rows: 0 | errors keys: ['prep_1_linear_reg']
```

## 141.5 Panels: fit_backtests_grouped

`fit_backtests_grouped(resamples, group_col, metrics=None, n_jobs=None, verbose=False, suppress_warnings=False, on_all_failed=None, keep_fits=False)` returns a `BacktestResultsGrouped`. Build the `VintageCV` with `group_col` so vintage selection runs per (group, date). A panel passed to `VintageCV` without `group_col` raises, because vintage selection would collapse the groups that share an as-of date.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

rng = np.random.default_rng(141)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
frames = []
for i, (g, (slope, noise)) in enumerate({"A": (0.8, 2), "B": (0.5, 3), "C": (1.1, 1)}.items()):
    x1 = 50 + np.cumsum(rng.normal(0, 1, n))
    f = pd.DataFrame({"date": dates, "y": 10 + slope * x1 + rng.normal(0, noise, n), "x1": x1})
    v = create_vintage_data(f, date_column="date", n_revisions=3, revision_std=0.03, seed=10 + i)
    v["store"] = g
    frames.append(v)
panel = pd.concat(frames, ignore_index=True)

kw = dict(as_of_col="as_of_date", date_column="date", initial=36, assess=3, outcome_col="y",
          future_predictors="persistence", expanding=True)
try:
    VintageCV(panel, **kw)[0].training()
except ValueError as err:
    print("no group_col ->", str(err)[:120])

cv = VintageCV(panel, group_col="store", **kw)
ws = WorkflowSet.from_cross(preproc=["y ~ x1"], models=[linear_reg()])
res = ws.fit_backtests_grouped(cv, group_col="store", metrics=metric_set(rmse, mae))
print(type(res).__name__)
print(res.collect_metrics(by_vintage=False).round(3).to_string(index=False))
print(res.compare_groups("rmse").round(3).to_string(index=False))
print(res.identify_problem_groups("rmse", threshold_percentile=60)[["store", "mean_rmse", "is_problem", "gap_from_best_pct"]].round(3).to_string(index=False))
print(res.analyze_group_stability("rmse").round(3).to_string(index=False))
t = res.test_group_differences("prep_1_linear_reg")
print({k: (round(float(v), 4) if k != "interpretation" and not isinstance(v, dict) else v) for k, v in t.items() if k in ("h_statistic", "p_value", "interpretation")})
one = res.get_group_results("A")
print("group A alone:", type(one).__name__, one.collect_metrics(by_vintage=False).round(3).to_dict("records"))
```

```text
no group_col -> VintageCV: data has multiple rows for the same observation date and as-of vintage, and group_col (formerly group_by) is 
BacktestResultsGrouped
         wflow_id metric store  value
prep_1_linear_reg    mae     A  2.506
prep_1_linear_reg    mae     B  2.854
prep_1_linear_reg    mae     C  2.600
prep_1_linear_reg   rmse     A  3.081
prep_1_linear_reg   rmse     B  3.240
prep_1_linear_reg   rmse     C  2.852
store  mean_rmse  std_rmse     best_workflow  best_rmse    worst_workflow  worst_rmse  n_workflows  rank
    C      2.852       NaN prep_1_linear_reg      2.852 prep_1_linear_reg       2.852            1     1
    A      3.081       NaN prep_1_linear_reg      3.081 prep_1_linear_reg       3.081            1     2
    B      3.240       NaN prep_1_linear_reg      3.240 prep_1_linear_reg       3.240            1     3
store  mean_rmse  is_problem  gap_from_best_pct
    C      2.852       False               0.00
    A      3.081        True               8.01
    B      3.240        True              13.58
         wflow_id  mean_rank  std_rank  min_rank  max_rank  rank_range  rank_consistency  n_groups
prep_1_linear_reg        1.0       0.0         1         1           0               1.0         3
{'h_statistic': 0.38, 'p_value': 0.827, 'interpretation': 'No significant differences across groups (p=0.8270)'}
group A alone: BacktestResults [{'wflow_id': 'prep_1_linear_reg', 'metric': 'mae', 'value': 2.506}, {'wflow_id': 'prep_1_linear_reg', 'metric': 'rmse', 'value': 3.081}]
```

With only three folds of three test months per group, the `test_group_differences` p-value is far from significant here: do not read the group ranking as a finding. `compare_groups` ranks groups by mean metric, `identify_problem_groups` flags groups above a percentile with their gap to the best, and `analyze_group_stability` reports whether a workflow ranks consistently across groups.

## 141.6 When to use, pros and cons

| | |
|---|---|
| Use `fit_backtests` | to compare several workflows on the same vintage folds, one series |
| Use `fit_backtests_grouped` | for a stacked panel; one `VintageCV` with `group_col`, one result per group |
| Pros | same folds for every workflow; per-fold metrics keep the spread visible; `keep_fits` enables sensitivity on the backtested fits |
| Cons | three-month test windows give noisy per-fold metrics; refits cost folds x workflows x groups; fit failures are recorded in `.errors`, not raised |

## 141.7 Dashboard

The **Backtest** tab (`/dashboard/backtest`) refits one model of the run on each vintage and shows the same numbers.

- **Run set-up.** *Model* picks one workflow of the run (the route takes `wflow_id`, an exact key of the run's fitted models; unknown is a 404). The note on the page says a backtest refits one model on each vintage.
- **Summary Metrics.** A table with the per-fold mean, a "Std across folds" column and a CV column: `metric_cv` is the standard deviation across folds divided by the absolute mean, null for R-squared or a near-zero mean. It is the dashboard's version of the spread in `rank_results(type="long")`.
- **Plots.** Accuracy Over Time, Horizon Comparison, Vintage Drift and Revision Impact; they correspond to `plot_accuracy_over_time`, `plot_horizon_comparison`, `plot_vintage_drift` and `plot_revision_impact` in `py_backtest` (Chapter 52).
- **Pooled path.** The route calls the pooled `fit_backtests` path. A table with more than one row for the same observation date and vintage (several series) is refused with a 422 whether or not an as-of date is set; for a panel, use `fit_backtests_grouped` in the library.
- **Reload.** `GET /api/backtest/list?workflow_id=&limit=` lists stored backtests newest first; the tab reloads the last finished one. A request that outlasts the request timeout gets a 504 carrying `backtest_id` and `status_url`, and `GET /api/backtest/status/{id}` reports `running`, `completed` or `failed`; the frontend polls it.

The captures below come from a real run of the Backtest tab; see [Chapter 143](143-point-in-time-policies-and-sensitivity.md) for the full set. The captures use the synthetic GDIST gasoil-spread generator (`_md/__data/generate_gdist_fvm_synthetic.py`, plant GOE_NW) turned into a vintage table, with a `linear_reg` and a `rand_forest` fitted on it; the backtest refits the linear model on 8 vintages with a 6-month horizon and the default 'Last known value' future-predictor policy, as of 2023-12-31. The numbers are synthetic and show how the page reads, not how any real series behaves.

![Model Comparison leaderboard from a GLOBAL run, ranked on Test RMSE](../images/dash/dash_comparison_model_leaderboard.png)

## Summary

- `fit_backtests` returns per-vintage metrics; read the spread (`std_err`) before the ranking.
- `on_all_failed="raise"` is the safe setting in a script; `.errors` holds partial failures.
- Persistence makes a fold's forecast flat across its test months, so horizon metrics worsen with distance.
- A panel needs `group_col` on the `VintageCV` and `fit_backtests_grouped`.

## Exercises

1. Add `boost_tree` to the model list and report whether it beats the best linear workflow by more than one `std_err`.
2. Change `assess` to 6 and compare `compute_horizon_metrics` for horizons 4M to 6M ahead.
3. Make group B's slope 0.1 and see whether `identify_problem_groups` flags it.
