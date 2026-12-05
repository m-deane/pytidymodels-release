# Chapter 171: py_backtest

## Learning Objectives

- Place `py_backtest` in the stack and say what a vintage table is and why it needs point-in-time folds
- Enumerate the public surface of `py_backtest` with `inspect`, grouped by role
- Build a vintage table, validate it, select a vintage and cut `VintageCV` folds
- Audit a fold for point-in-time leaks with `audit_point_in_time`
- Run a `WorkflowSet` through the folds and read ranks, horizon metrics, a Diebold-Mariano test and degradation checks
- See what the `future_predictors` policy does to a backtest, including when every workflow fails

`py_backtest` runs backtests on data that gets revised: each observation can be published several times, and a fold must train and score on only what was known on its vintage date. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md). All data below are **synthetic**: a seeded generator makes the series and `create_vintage_data` adds revision noise.

## Purpose and layer

`py_backtest` is an advanced package above the workflow layers. Its cross-validator, `VintageCV`, is a resample set that `py_workflowsets.WorkflowSet.fit_backtests` consumes the way `fit_resamples` consumes `vfold_cv`; the results come back as `BacktestResults` (or `BacktestResultsGrouped` for panels). The package also holds the vintage-table utilities and a set of Plotly plots.

A vintage table has one row per observation per publication: an `as_of_date` column says when that value was published, and the same `date` can appear several times with different values. A fold at vintage date `v` may use only rows with `as_of_date <= v`.

## Public API tour

```python
import inspect, py_backtest as b

names = b.__all__
classes = [n for n in names if inspect.isclass(getattr(b, n))]
plots = [n for n in names if n.startswith("plot_")]
funcs = [n for n in names if n not in classes and n not in plots]
print("names in __all__:", len(names))
print("classes:", classes)
print("vintage utilities and constructors:", funcs)
print("plots:", plots)
for cls in (b.BacktestResults, b.BacktestResultsGrouped):
    print(f"\n{cls.__name__} public methods:")
    print("  ", [m for m in dir(cls) if not m.startswith("_")])
print("\nvintage_cv signature:", inspect.signature(b.vintage_cv))
```

```text
names in __all__: 23
classes: ['VintageSplit', 'VintageRSplit', 'VintageCV', 'BacktestResults', 'BacktestResultsGrouped']
vintage utilities and constructors: ['select_vintage', 'create_vintage_data', 'validate_vintage_data', 'get_latest_vintage_data', 'final_revision_metrics', 'audit_point_in_time', 'vintage_cv']
plots: ['plot_accuracy_over_time', 'plot_horizon_comparison', 'plot_horizon_error_timeline', 'plot_horizon_model_comparison', 'plot_vintage_drift', 'plot_revision_impact', 'plot_residual_diagnostics', 'plot_forecast_vs_actual', 'plot_model_comparison_matrix', 'plot_confidence_intervals', 'plot_vintage_cv_folds']

BacktestResults public methods:
   ['analyze_coverage', 'analyze_forecast_horizon', 'analyze_revision_magnitude', 'analyze_vintage_drift', 'best_value', 'collect_metrics', 'collect_predictions', 'collect_predictions_by_horizon', 'compare_vintage_vs_final', 'compute_confidence_intervals', 'compute_directional_accuracy', 'compute_horizon_metrics', 'detect_performance_degradation', 'detect_revision_outliers', 'diebold_mariano_test', 'extract_best_workflow', 'glance', 'importance_over_vintages', 'plot_accuracy_over_time', 'plot_horizon_comparison', 'plot_horizon_error_timeline', 'plot_horizon_model_comparison', 'plot_revision_impact', 'plot_vintage_drift', 'rank_results', 'sensitivity', 'test_model_significance', 'tidy']

BacktestResultsGrouped public methods:
   ['analyze_group_stability', 'collect_metrics', 'compare_groups', 'get_group_results', 'glance', 'identify_problem_groups', 'rank_results', 'sensitivity', 'test_group_differences', 'tidy']

vintage_cv signature: (data: pandas.core.frame.DataFrame, as_of_col: str, date_column: Optional[str] = None, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = None, assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = None, skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, vintage_selection: str = 'latest', slice_limit: int = None, expanding: bool = False, outcome_col: Optional[str] = None, group_col: Union[str, List[str], NoneType] = None, future_predictors: Union[str, Callable] = 'unavailable', known_in_advance: Union[str, List[str], NoneType] = None, *, date_col: Optional[str] = None, group_by: Union[str, List[str], NoneType] = None, step: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta, NoneType] = None) -> py_backtest.vintage_cv.VintageCV
```

| Role | Names |
|---|---|
| Vintage tables | `create_vintage_data`, `validate_vintage_data`, `select_vintage`, `get_latest_vintage_data`, `final_revision_metrics` |
| Folds | `VintageCV`, `vintage_cv`, `VintageSplit`, `VintageRSplit`, `audit_point_in_time` |
| Results | `BacktestResults`, `BacktestResultsGrouped` (tidy, glance, rank, horizon metrics, DM test, degradation, sensitivity) |
| Plots | `plot_accuracy_over_time`, `plot_horizon_*`, `plot_vintage_drift`, `plot_revision_impact`, `plot_forecast_vs_actual`, `plot_residual_diagnostics`, `plot_model_comparison_matrix`, `plot_confidence_intervals`, `plot_vintage_cv_folds` |

## Example 1: a vintage table and its folds

`create_vintage_data` turns a final series into a vintage table with 3 revisions per date. `validate_vintage_data` raises if the structure is wrong. `get_latest_vintage_data` keeps the newest publication per date; `select_vintage` keeps the newest publication known on a given date. `VintageCV` then cuts expanding folds: 36 training months, 3 test months, stepping forward.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_backtest import (create_vintage_data, validate_vintage_data, get_latest_vintage_data,
                         select_vintage, VintageCV, audit_point_in_time)

rng = np.random.default_rng(183)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n))
x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
final = pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})
vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=183)

print("final rows:", len(final), "-> vintage rows:", len(vint), "| columns:", list(vint.columns))
print(vint.head(4).round(3).to_string(index=False))
validate_vintage_data(vint, "as_of_date", "date")
print("validate_vintage_data: passed (returns None)")
print("latest vintage per date:", get_latest_vintage_data(vint, "as_of_date", "date").shape)
print("as known on 2021-06-01 :", select_vintage(vint, "as_of_date", "date",
                                                 vintage_date=pd.Timestamp("2021-06-01")).shape)

cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)
print("folds:", len(cv), "| split type:", type(cv.splits[0]).__name__)
print(audit_point_in_time(cv.splits[0])[["check", "ok", "n", "n_bad"]].to_string(index=False))
```

```text
final rows: 60 -> vintage rows: 180 | columns: ['as_of_date', 'date', 'y', 'x1', 'x2']
as_of_date       date      y     x1    x2
2019-01-01 2019-01-01 59.053 51.661 1.803
2019-01-31 2019-01-01 58.450 50.865 1.681
2019-03-02 2019-01-01 56.964 51.222 1.749
2019-02-01 2019-02-01 53.168 54.085 0.641
validate_vintage_data: passed (returns None)
latest vintage per date: (60, 5)
as known on 2021-06-01 : (30, 5)
folds: 8 | split type: VintageRSplit
                           check    ok  n  n_bad
train_as_of_on_or_before_vintage  True 36      0
           train_dates_in_window  True 36      0
            test_dates_in_window  True  3      0
                 outcome_col_set  True  3      0
    unpublished_predictors_blank False  3      3
```

The audit reports one row per rule. All pass on this first fold except `unpublished_predictors_blank`, which is `False` on purpose: with `future_predictors="persistence"` the test rows' unpublished predictors are filled with the last known value, so a test key may carry a predictor value. Example 3 shows the strict policy.

## Example 2: run the backtest and read it

A `WorkflowSet` of two formulas on one linear model goes through the 8 folds with `fit_backtests`. The vintage table is revised data, so each fold scores against the final release of the outcome (`outcome_col="y"`).

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_backtest import create_vintage_data, VintageCV, plot_accuracy_over_time, plot_vintage_cv_folds
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

rng = np.random.default_rng(183)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=183)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)

ws = WorkflowSet.from_cross(["y ~ x1 + x2", "y ~ x1"], [linear_reg().set_engine("sklearn")])
res = ws.fit_backtests(cv, metrics=metric_set(rmse, mae), keep_fits=True)

print(type(res).__name__, "| errors:", res.errors)
print(res.rank_results("rmse").round(3).to_string(index=False))
print(res.glance().to_string(index=False))
print("best mean rmse:", round(res.best_value("rmse"), 3))
print(res.compute_horizon_metrics().query("metric == 'rmse'").round(3).to_string(index=False))

a, b = list(res.results)
dm = res.diebold_mariano_test(a, b, h=1)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in dm.items()
       if k in ("dm_statistic", "p_value", "winner", "n_obs", "h", "loss", "hln")})
deg = res.detect_performance_degradation("rmse")
print("degradation:", {k: deg[k] for k in ("has_degradation", "trend", "n_affected", "n_total")})
print(type(res.plot_accuracy_over_time()).__name__, type(plot_vintage_cv_folds(cv, target_col="y")).__name__)
```

```text
BacktestResults | errors: {}
 rank          wflow_id  mean_rmse  std_rmse  n_vintages
    1 prep_2_linear_reg      3.523     1.762           8
    2 prep_1_linear_reg      4.745     1.488           8
         wflow_id  n_vintages  n_errors date_col
prep_1_linear_reg           8         0     date
prep_2_linear_reg           8         0     date
best mean rmse: 3.523
         wflow_id relative_horizon metric  value
prep_1_linear_reg         1M ahead   rmse  4.856
prep_1_linear_reg         2M ahead   rmse  5.151
prep_1_linear_reg         3M ahead   rmse  4.822
prep_2_linear_reg         1M ahead   rmse  3.861
prep_2_linear_reg         2M ahead   rmse  4.273
prep_2_linear_reg         3M ahead   rmse  3.495
{'dm_statistic': 4.4001, 'p_value': 0.0003, 'winner': 'prep_2_linear_reg', 'n_obs': 24, 'h': 1, 'loss': 'squared', 'hln': True}
degradation: {'has_degradation': False, 'trend': 'stable', 'n_affected': 0, 'n_total': 2}
Figure Figure
```

`rank_results("rmse")` averages each workflow's RMSE over the 8 vintages; the formula with both predictors is clearly better because `x2` carries signal. `compute_horizon_metrics` splits the same errors by how far ahead the target was (1M, 2M, 3M ahead). The Diebold-Mariano test pairs the two workflows' per-prediction losses (24 observations: 8 folds times 3 months) and applies the Harvey-Leybourne-Newbold correction; `h=1` means one-step-ahead errors. A fold-level paired t-test (`test_model_significance`) also exists but is weaker evidence than the per-prediction test.

`detect_performance_degradation` compares the recent RMSE with the earlier average and reports `stable` when the error is not rising. `keep_fits=True` kept each fold's fit so `res.sensitivity(...)` can score predictor importance on the backtested fits without refitting.

## Example 3: what `future_predictors` does

The default `future_predictors="unavailable"` is the strict point-in-time setting: a test predictor with no release by the vintage date is blank. This is the honest answer to "what did I know then", and it is hard on models that need next month's predictor.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_backtest import create_vintage_data, VintageCV, audit_point_in_time
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(183)
n = 60
dates = pd.date_range("2019-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=183)
ws = WorkflowSet.from_cross(["y ~ x1 + x2", "y ~ x1"], [linear_reg().set_engine("sklearn")])

for policy in ("unavailable", "persistence"):
    cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
                   outcome_col="y", future_predictors=policy, expanding=True)
    blank = audit_point_in_time(cv.splits[0]).set_index("check").loc["unpublished_predictors_blank", "ok"]
    res = ws.fit_backtests(cv, metrics=metric_set(rmse))
    print(f"{policy:12} audit unpublished_predictors_blank={blank} | failed workflows: {len(res.errors)} of {len(ws.workflows)}")
    for wid, msg in res.errors.items():
        print("   ", wid, "->", msg.split(": ", 1)[1][:70])
```

```text
unavailable  audit unpublished_predictors_blank=True | failed workflows: 2 of 2
    prep_1_linear_reg -> Found array with 0 sample(s) (shape=(0, 2)) while a minimum of 1 is re
    prep_2_linear_reg -> Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is re
persistence  audit unpublished_predictors_blank=False | failed workflows: 0 of 2
```

Under `"unavailable"` both workflows fail, because every test row has a blank predictor and no rows survive to score. Under `"persistence"` they run. Neither is wrong: `"unavailable"` tells you the model cannot be run on information available at the time, and `"persistence"` assumes next month's predictor equals the last release. For calendar or scheduled predictors, `known_in_advance=[...]` exempts them from blanking.

```mermaid
flowchart TD
    Q["Test predictor not yet released at the vintage date"] --> K{"Known in advance, such as a calendar flag?"}
    K -- yes --> KA["known_in_advance=[...]: keep its first release"]
    K -- no --> P{"Which policy?"}
    P --> U["unavailable (default): blank it, strict point in time"]
    P --> F["first_release: fill it, FutureWarning"]
    P --> S["persistence: last non-null training value"]
    P --> C["callable fill(train_frame, test_keys)"]
```

*How `future_predictors` treats a test-row predictor that had no release by the vintage date.*

## Gotchas (verified here)

- **The default policy can fail every workflow.** `future_predictors="unavailable"` with predictors in the formula produced a "0 sample(s)" error for both workflows (Example 3). Choose a policy on purpose.
- **An intercept-only formula fails.** `y ~ 1` leaves no predictor columns and the workflow failed with a message naming the formula (seen while building this page).
- **`fit_backtests` records failures in `.errors` instead of raising.** In Example 3 both workflows failed and the call still returned a `BacktestResults`. It also has an `on_all_failed` argument that I did not exercise. Always print `res.errors`.
- **`outcome_col` decides where the outcome comes from.** The audit's own wording for the check is "outcome_col is set, so only the outcome comes from the final revision". I did not run a fold without it, so I do not describe that case here.
- **Horizon labels depend on `zero_based`.** `compute_horizon_metrics` takes `zero_based: Optional[bool] = None` (signature checked). The repository notes say the default warns about "M+0" relabelling and is planned to become `True`; I did not trigger that warning here, and the labels above (1M, 2M, 3M ahead) are the current output.
- **`importance_over_vintages` refits every workflow on every vintage**, a full extra backtest per call; `sensitivity()` on kept fits does not refit.

## Dashboard

The **Backtest** tab (`/dashboard/backtest`, files in `react-dashboard/frontend/src/features/backtest/`) runs `VintageCV` over a finished run's workflow. The backend routes in `api/routes/backtest.py` are `POST /api/backtest/run` (with `as_of` it builds `VintageCV` on every vintage published by that date), `POST /vintage-cv`, `GET /status/{id}`, `/results/{id}`, `/drift-analysis/{id}`, `/visualize/{id}/{plot_type}`, `/list`, `DELETE /delete/{id}` and `POST /diebold-mariano`. A backtest is recorded before its work starts; a request that outlasts the timeout gets a 504 with a `backtest_id` and `status_url`, and the frontend polls the status route. The tab needs an as-of (vintage) column in the dataset, shows the "Drift Summary" built on `detect_performance_degradation` above its plots, and refuses to run without one.

![The Backtest tab after a run on the synthetic GDIST vintage table: Drift Summary, fold RMSE by vintage, accuracy over time and the Summary Metrics table](../images/dash/dash_backtest_results.png)

The Drift Summary flags the last three vintages as 47.1% worse in RMSE than the earlier ones (recent 15.039, earlier 10.225), while the trend across all vintages reads stable. The Summary Metrics table gives RMSE 12.6321, MAE 11.2918 and R² -4.8413 averaged over folds, with a standard deviation across folds and the CV column. A negative R² means the refit linear model did worse than predicting the mean on those folds; that is what this synthetic panel produced, and I report it as is.

![Horizon Comparison: RMSE rises from about 7.5 at 1M ahead to about 14.7 at 6M ahead](../images/dash/dash_backtest_horizon.png)

![Vintage Drift: fold RMSE with the percentage change from the first vintage as bars](../images/dash/dash_backtest_vintage_drift.png)

![Revision Impact: mean and largest absolute revision per input, final minus first release](../images/dash/dash_backtest_revision_impact.png)

The captures use the synthetic GDIST gasoil-spread generator (`_md/__data/generate_gdist_fvm_synthetic.py`, plant GOE_NW) turned into a vintage table, with a `linear_reg` and a `rand_forest` fitted on it; the backtest refits the linear model on 8 vintages with a 6-month horizon and the default 'Last known value' future-predictor policy, as of 2023-12-31. The numbers are synthetic and show how the page reads, not how any real series behaves.

## When to use it, pros and cons

Use it whenever the data you forecast with is revised after first publication (macro releases, nowcasts, commodity statistics). If your series is never revised, `time_series_cv` is simpler.

| Pros | Cons |
|---|---|
| Folds respect what was published when, with a per-fold audit | Needs a vintage table; most datasets do not have one |
| Per-prediction Diebold-Mariano test, horizon metrics and degradation checks | The strict default policy can make every workflow fail |
| Works with any `WorkflowSet` through `fit_backtests` | Each backtest multiplies fits (workflows times folds) |
| Kept fits feed predictor sensitivity without refitting | Horizon labelling conventions need care |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 52: Vintage backtesting](28-vintage-backtesting.md)
- [Chapter 56: Point-in-time backtests](93-point-in-time-backtests.md)
- [Chapter 53: Vintage data and VintageCV folds](140-vintage-data-and-vintagecv-folds.md)
- [Chapter 54: Running backtests and reading the results](141-running-backtests-and-reading-results.md)
- [Chapter 55: Judging a backtest](142-judging-a-backtest.md)
- [Chapter 57: Point-in-time policies and sensitivity](143-point-in-time-policies-and-sensitivity.md)
- [Chapter 164: py_workflowsets](176-submodule-py_workflowsets.md), where `fit_backtests` lives
