# Chapter 55: Judging a backtest: significance, drift, revisions and importance over vintages

Purpose: once `fit_backtests` has produced fold-level scores (Chapter 54), decide whether one model really beats another, whether accuracy is drifting, how much the data revisions matter, and which predictors carry the forecast. Every output is produced by the code beside it. The data is synthetic: a driver `x1`, a noise predictor `x2`, an outcome with a level shift of +8 in the last 12 months, and revision noise from `create_vintage_data`. The shift is planted so that the drift tools have something to find.

## Learning Objectives

- Compare two workflows with `diebold_mariano_test` and with the fold-level `test_model_significance`, and say which one to trust
- Read `analyze_vintage_drift`, `detect_performance_degradation` and `compute_confidence_intervals`
- Measure data revisions with `analyze_revision_magnitude`, `detect_revision_outliers` and `compare_vintage_vs_final`
- Know when `analyze_coverage` returns nothing
- Score predictor importance on the backtested windows with `importance_over_vintages`, and know its cost
- Find the same panels in the dashboard's Backtest tab

## 142.1 The shared set-up

All blocks below rebuild the same objects: 72 monthly observations, three revisions, 12 expanding folds of 3 test months, two workflows (linear regression and a 50-tree forest on `y ~ x1 + x2`) and `future_predictors="persistence"`.

## 142.2 Is one model better? Diebold-Mariano versus a fold t-test

`diebold_mariano_test(model_a, model_b, h=None, loss="squared", alternative="two-sided", alpha=0.05, hln=True, by=None)` pairs the two models' predictions on `(vintage_date, date)` and tests the mean loss differential with a Newey-West variance and the Harvey-Leybourne-Newbold correction. `h=None` uses the largest number of predictions any vintage made (here 3), a conservative choice when each vintage forecasts several overlapping steps. `alternative="less"` means "A has lower loss". `test_model_significance(model_a, model_b, metric="rmse", ...)` is a paired t-test on one number per fold; it ignores serial correlation and overlapping horizons, so its p-values can be anti-conservative.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg, rand_forest
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse, mae

rng = np.random.default_rng(142)
n = 72
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
y[60:] += 8                                     # planted level shift in the last 12 months
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=142)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)
ws = WorkflowSet.from_cross(preproc=["y ~ x1 + x2"],
                            models=[linear_reg(), rand_forest(trees=50).set_mode("regression")])
res = ws.fit_backtests(cv, metrics=metric_set(rmse, mae), keep_fits=True)

a, b = "prep_1_linear_reg", "prep_1_rand_forest"
print(res.rank_results("rmse", type="long").round(3).to_string(index=False))
keys = ["statistic", "p_value", "winner", "n_obs", "h", "nw_lags", "loss", "model_a_mean_loss", "model_b_mean_loss"]
dm = res.diebold_mariano_test(a, b)
print("DM (h=None, squared):", {k: (round(float(dm[k]), 4) if isinstance(dm[k], (float, np.floating)) else dm[k]) for k in keys})
dm1 = res.diebold_mariano_test(a, b, h=1, loss="absolute", alternative="less")
print("DM (h=1, absolute, A lower):", {k: (round(float(dm1[k]), 4) if isinstance(dm1[k], (float, np.floating)) else dm1[k]) for k in ("statistic", "p_value", "winner", "n_obs", "h")})
t = res.test_model_significance(a, b, metric="rmse")
print("fold t-test:", {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in t.items() if k in ("dm_statistic", "p_value", "winner", "n_folds")})
```

```text
 rank           wflow_id metric  mean  std_err  n
    1 prep_1_rand_forest   rmse 3.810    0.427 12
    2  prep_1_linear_reg   rmse 4.403    0.576 12
DM (h=None, squared): {'statistic': 2.5747, 'p_value': 0.0144, 'winner': 'prep_1_rand_forest', 'n_obs': 36, 'h': 3, 'nw_lags': 2, 'loss': 'squared', 'model_a_mean_loss': 23.0372, 'model_b_mean_loss': 16.5192}
DM (h=1, absolute, A lower): {'statistic': 1.9568, 'p_value': 0.9708, 'winner': 'tie', 'n_obs': 36, 'h': 1}
fold t-test: {'dm_statistic': 2.4885, 'p_value': 0.0301, 'winner': 'prep_1_rand_forest', 'n_folds': 12}
```

Read the output as follows. The forest has the lower mean RMSE (3.81 against 4.40), and the DM/HLN test with `h=3` rejects equality at the 5% level (p = 0.0144, 36 paired predictions, Newey-West lags 2). The fold t-test agrees here (p = 0.0301). The second DM call tests a different question: `alternative="less"` asks whether A (the linear model) has *lower* loss, and with a positive statistic (A is worse) the one-sided p-value is near 1. Note also that the gap between the two mean RMSEs (0.59) is about one standard error of either, which is why a ranking alone would have been a weak basis. Report the DM test as the headline and the fold t-test only as an approximation; if you shrink the stride with `step < assess` (Chapter 53) the test windows overlap and the fold t-test becomes more anti-conservative still.

## 142.3 Drift, degradation and confidence intervals

`analyze_vintage_drift(metric)` lists each workflow's per-vintage metric with the change from the first vintage. `detect_performance_degradation(metric="rmse", threshold_pct=10.0, window=3, maximize=None)` compares the mean over the last `window` vintages with the earlier ones, per workflow, and flags a worsening beyond `threshold_pct`. It returns `degradation_pct=None` when no workflow has more than `window` vintages. `compute_confidence_intervals(metric, confidence=0.95, method="t")` gives a t (or `"normal"`) interval for the mean metric across folds.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(142)
n = 72
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
y[60:] += 8
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=142)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)
res = WorkflowSet.from_cross(preproc=["y ~ x1 + x2"], models=[linear_reg()]).fit_backtests(
    cv, metrics=metric_set(rmse))

drift = res.analyze_vintage_drift("rmse")
print(drift[["vintage_date", "metric_value", "drift_from_start"]].round(2).to_string(index=False))
d = res.detect_performance_degradation("rmse", threshold_pct=10, window=3)
print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
       for k, v in d.items() if k != "details"})
ci = res.compute_confidence_intervals("rmse", confidence=0.9)
print(ci.round(3).to_string(index=False))
```

```text
vintage_date  metric_value  drift_from_start
  2020-12-01          2.89              0.00
  2021-03-01          3.76              0.87
  2021-06-01          7.05              4.16
  2021-09-01          4.82              1.93
  2021-12-01          3.97              1.09
  2022-03-01          3.34              0.45
  2022-06-01          1.01             -1.88
  2022-09-01          2.51             -0.38
  2022-12-01          4.31              1.43
  2023-03-01          6.37              3.48
  2023-06-01          4.75              1.86
  2023-09-01          8.07              5.19
{'has_degradation': True, 'degradation_pct': 71.11, 'recent_avg': 6.397, 'historical_avg': 3.739, 'affected_workflows': ['prep_1_linear_reg'], 'n_affected': 1, 'n_total': 1, 'trend': 'stable', 'threshold_pct': 10, 'window': 3}
         wflow_id  mean   std  ci_lower  ci_upper  n_vintages  confidence
prep_1_linear_reg 4.403 1.995     3.369     5.438          12         0.9
```

The last three vintages (6.37, 4.75 and 8.07) average 6.40 against 3.74 for the earlier ones, and the degradation check flags it (`has_degradation=True`). The `trend` field still reads `stable`: it is a separate slope test over all vintages, and it did not call this series a steady slide. Two cautions. First, a drift flag from 12 folds is a prompt to look, not a proof: fold RMSEs are noisy, as the swings in the early vintages show. Second, the check compares recent folds with all earlier ones, so a model that is refit on an expanding window can mask a shift if the window absorbs it quickly.

## 142.4 Revisions: how much do the data move, and what does it cost?

These methods need the vintage table itself, because `BacktestResults` stores predictions, not the input revisions. `analyze_revision_magnitude(vintage_data, as_of_col, date_column, value_cols=None, group_col=None)` gives first value, final value, revision and revision percent per observation and column. `detect_revision_outliers(vintage_data, ..., threshold=3.0, method="zscore")` flags unusually large revisions (`method="iqr"` is the alternative). `compare_vintage_vs_final(metric, final_results=None)` compares the backtest with a fit on final data; without `final_results` the final columns are NaN.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(142)
n = 72
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
y[60:] += 8
final = pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})
vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=142)
cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
               outcome_col="y", future_predictors="persistence", expanding=True)
ws = WorkflowSet.from_cross(preproc=["y ~ x1 + x2"], models=[linear_reg()])
res = ws.fit_backtests(cv, metrics=metric_set(rmse))

rev = res.analyze_revision_magnitude(vintage_data=vint, as_of_col="as_of_date", date_column="date")
print(rev.groupby("column")["revision_pct"].agg(["count", "mean", "std", "min", "max"]).round(2).to_string())
out = res.detect_revision_outliers(vintage_data=vint, as_of_col="as_of_date", date_column="date", threshold=2.0)
print("outlier revisions flagged:", int(out["is_outlier"].sum()), "of", len(out))
print(out[out["is_outlier"]].head(3).round(2).to_string(index=False))

print("without final results:")
print(res.compare_vintage_vs_final("rmse").round(3).to_string(index=False))
fin_cv = time_series_cv(final, date_column="date", initial=36, assess=3, skip=0, cumulative=True)
fr = ws.fit_resamples(fin_cv, metrics=metric_set(rmse))
print("with a fit_resamples run on final data:")
print(res.compare_vintage_vs_final("rmse", final_results=fr).round(3).to_string(index=False))
print("coverage frame (no intervals stored):", res.analyze_coverage().shape)
```

```text
        count  mean   std   min   max
column                               
x1         72  0.30  2.75 -6.26  7.22
x2         72 -0.14  2.66 -5.61  5.45
y          72 -0.26  3.38 -7.78  7.38
outlier revisions flagged: 13 of 216
      date column  revision  revision_pct  zscore  is_outlier
2018-01-01     x1      3.35          7.22    2.35        True
2020-12-01     x1     -2.68         -4.86   -2.04        True
2022-11-01     x1      2.99          5.89    2.09        True
without final results:
         wflow_id  vintage_rmse  final_rmse  revision_impact  revision_impact_pct  is_improvement
prep_1_linear_reg         4.403         NaN              NaN                  NaN             NaN
with a fit_resamples run on final data:
         wflow_id  vintage_rmse  final_rmse  revision_impact  revision_impact_pct  is_improvement
prep_1_linear_reg         4.403       3.767           -0.636               -14.45            True
coverage frame (no intervals stored): (0, 5)
```

![Left, RMSE per vintage for the linear model and the forest across 12 folds, both rising after a marked level shift, the linear model more. Right, overlapping histograms of the percent revision for x1, x2 and y, spread between about -8 and +7 percent.](../images/ch142_fold_rmse_and_revisions.png)

*Synthetic series, seed 142, 72 months with a level shift of +8 planted in the last 12 months. Left: fold RMSE from the backtest above; right: `analyze_revision_magnitude()` revision percent per observation and column.*

Read the revision comparison with care. The fit on final data sees the true test-month predictors, while the backtest sees persistence-filled ones, so the gap mixes the effect of revisions with the effect of not knowing the future driver. To isolate revisions, compare two backtests that differ only in the vintage table (revised versus unrevised inputs) under the same `future_predictors` policy. `analyze_coverage` returns an empty frame here because no prediction intervals were stored with the backtest.

## 142.5 Importance over the backtested windows

`importance_over_vintages(wflow_id=None, method="pfi", groups=None, n_repeats=5, metric=None, random_state=42)` scores predictor importance on every vintage's point-in-time test window (`method` is `"pfi"`, `"lofo"` or `"shap"`). It refits every selected workflow on every vintage, so it costs one extra backtest per call. It never reuses the fold fits; `sensitivity()` on a `keep_fits=True` result does (Chapter 57). The point-in-time guard applies: when every analysed predictor is constant or blank in a test window (`persistence` or `unavailable`) it raises `SensitivityError` rather than return zeros.

```python
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_sensitivity.exceptions import SensitivityError
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(142)
n = 72
dates = pd.date_range("2018-01-01", periods=n, freq="MS")
x1 = 50 + np.cumsum(rng.normal(0, 1, n)); x2 = rng.normal(0, 1, n)
y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
vint = create_vintage_data(pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2}),
                           date_column="date", n_revisions=3, revision_std=0.03, seed=142)
ws = WorkflowSet.from_cross(preproc=["y ~ x1 + x2"], models=[linear_reg()])

def backtest(**extra):
    cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
                   outcome_col="y", future_predictors="persistence", expanding=True, **extra)
    return ws.fit_backtests(cv, metrics=metric_set(rmse))

try:
    backtest().importance_over_vintages(method="pfi", n_repeats=3)
except SensitivityError as err:
    print("persistence, no exempt column ->", str(err)[:150])

# x2 is declared a scheduled input, known at forecast time: it keeps its first release in test windows
imp = backtest(known_in_advance=["x2"]).importance_over_vintages(method="pfi", n_repeats=3)
print(imp.columns.tolist())
print(imp.groupby("variable")["value"].agg(["count", "mean", "min", "max"]).round(3).to_string())
```

```text
persistence, no exempt column -> split Vintage001: every analysed predictor (x1, x2) is constant or all-NaN in the assessment rows (future_predictors=persistence), so importance is un
['wflow_id', 'split_id', 'window_start', 'window_end', 'variable', 'rank', 'metric', 'value']
          count   mean    min    max
variable                            
x1           12  0.000  0.000  0.000
x2           12  0.303 -5.021  2.019
```

Declaring `x2` as `known_in_advance` is a statement about the world, not a library workaround: use it only for inputs that really are known at forecast time (calendar features, scheduled values). Here `x2` is random noise that I declared known for the demonstration, so its importance reflects the synthetic outcome, not a real scheduled driver. `x1` is still persistence-filled and constant in each window, so its importance is exactly 0.000 and says nothing about `x1`; the guard permits the call because at least one analysed predictor varies. The `x2` minimum of -5.0 shows how unstable a 3-row window is.

```mermaid
flowchart TD
    A["What do you want to know?"] --> B["Is model A better than B?"]
    A --> C["Is accuracy getting worse?"]
    A --> D["What do revisions cost?"]
    A --> E["Which drivers matter?"]
    B --> B1["diebold_mariano_test"]
    C --> C1["detect_performance_degradation"]
    D --> D1["compare_vintage_vs_final"]
    E --> E1["importance_over_vintages"]
```

## 142.6 When to use each, pros and cons

| Tool | Use when | Limit |
|---|---|---|
| `diebold_mariano_test` | comparing two workflows on the same predictions | needs enough paired predictions; `h` must match the real horizon |
| `test_model_significance` | a quick fold-level read | ignores overlap and autocorrelation |
| `detect_performance_degradation` | monitoring recent accuracy | few folds make it noisy; an expanding refit can mask a shift |
| `compare_vintage_vs_final` | sizing the cost of revisions | needs a matched final-data fit; mixes in policy effects |
| `importance_over_vintages` | stability of drivers across windows | refits every workflow per vintage; guard blocks constant windows |

## 142.7 Dashboard

On the **Backtest** tab, a **Drift Summary** card sits above the plots once a backtest finishes (`features/backtest/DriftPanel.tsx`, data from `GET /api/backtest/drift-analysis/{id}`):

- the verdict line comes from `detect_performance_degradation` with the library defaults (10% threshold, 3-vintage window); it is null when there are fewer than 4 vintages;
- the figure is each workflow's fold RMSE per vintage (`vintage_drift` rows now carry `wflow_id`; the old feature-drift field is gone);
- the revision line summarises `revision_impact`.

**Vintage Drift** and **Revision Impact** are also selectable plots (`GET /api/backtest/visualize/{id}/{plot_type}`). Pairwise significance on the dashboard is on the **Model Comparison** tab (`features/dashboard/model-comparison/SignificancePanel.tsx`), which uses `GET /api/results/{job}/diebold-mariano` and calls `py_yardstick.dm_test` on the run's test rows, not on backtest folds. The backend also has `POST /api/backtest/diebold-mariano` (`backtest_id`, `model_a`, `model_b`, `metric`, `alpha`), which calls `BacktestResults.diebold_mariano_test` with absolute loss for mae/mape/smape/mase and squared loss otherwise; I found no frontend caller for it in `src/api/backtest.ts`. `importance_over_vintages` is not exposed in the dashboard (I searched the backtest route and the Backtest tab for it and found no reference).

The first capture in [Chapter 143](143-point-in-time-policies-and-sensitivity.md) shows the Drift Summary on a real run: it names the model, says the recent window is 47.1% worse than the earlier vintages, and draws the fold RMSE with the two window averages as dashed lines. The Vintage Drift and Revision Impact plots are captured there too.

## Summary

- Use the DM/HLN test for model comparison; the fold t-test is an approximation.
- A degradation flag is a prompt to inspect the vintage plot, not a verdict.
- `compare_vintage_vs_final` mixes revisions with the cost of not knowing future predictors; match the policy before reading it as a revision effect.
- `importance_over_vintages` refits everything; the point-in-time guard refuses constant windows.

## Exercises

1. Move the level shift from `y[60:]` to `y[36:]` and rerun the degradation check. Does the expanding window hide it?
2. Run the DM test with `h=1` and `h=3`. How do the p-values move, and why?
3. Replace `known_in_advance=["x2"]` by `future_predictors="first_release"` and compare the importance of `x1`. Which number is the flattering one?
