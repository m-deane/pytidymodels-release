# Chapter 165: py_yardstick

## Learning Objectives

- Enumerate the `py_yardstick` metric families with `inspect`
- Call a metric, bundle several with `metric_set`, and evaluate them per group
- Use scale-free and interval metrics, and the Diebold-Mariano test to compare two forecasts
- Understand ranking direction: which metrics can rank candidates, which are target-valued, which are diagnostics
- Spot the two units of the directional-accuracy metric (`mda`)

`py_yardstick` is the metric layer: pure functions that take truth and estimate and return a small frame, plus helpers for direction, grouping and comparison. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_yardstick` is **Layer 6** in the repository's numbering and lives in a single file, `py_yardstick/metrics.py`. Every metric returns a DataFrame with columns `metric` and `value` (not `.metric` / `.estimate` as in R), and predictions come from a `.pred` column elsewhere in the stack. Ranking direction is not stored on the function but resolved by name through `resolve_metric_direction`.

## Public API tour

```python
import inspect, py_yardstick as y

names = y.__all__
funcs = [n for n in names if callable(getattr(y, n)) and not inspect.isclass(getattr(y, n))]
print("names in __all__:", len(names), "| functions:", len(funcs),
      "| classes:", [n for n in names if inspect.isclass(getattr(y, n))],
      "| data:", [n for n in names if not callable(getattr(y, n))])

families = {
    "point error":        ["rmse", "mse", "mae", "mape", "smape", "wape", "rse", "adjusted_r_squared", "r_squared", "rsq_trad"],
    "scale-free (TS)":    ["mase", "rmsse"],
    "direction / bias":   ["mda", "bias", "tracking_signal"],
    "classification":     ["accuracy", "precision", "recall", "f_meas", "roc_auc", "specificity", "bal_accuracy", "mcc",
                           "log_loss", "brier_score", "expected_calibration_error", "gini"],
    "intervals / quantiles": ["interval_coverage", "interval_width", "winkler_score", "weighted_interval_score", "crps",
                           "crps_from_quantiles", "pinball_loss", "quantile_score", "quantile_score_grid", "pit_values",
                           "pit_histogram", "reliability_data", "newsvendor_cost"],
    "information criteria": ["aic", "bic", "hqic"],
    "diagnostic tests":   ["durbin_watson", "ljung_box", "runs_test", "shapiro_wilk", "adf_test", "influence_diagnostics"],
    "forecast comparison": ["dm_test"],
    "finance / ranking":  ["rank_ic", "sharpe", "sortino", "calmar", "deflated_sharpe_ratio", "deflated_sharpe_from_returns", "compute_pbo"],
    "curves":             ["roc_curve", "pr_curve", "auprc", "pr_auc", "gain_curve", "lift_curve", "rec_curve", "rec_aoc",
                           "rroc_curve", "rroc_aoc", "halfnormal"],
    "residual structure": ["trend_score", "ecdf_residuals", "residual_trend_score", "residual_lag1",
                           "cross_model_residual_correlation", "cross_model_residual_pca"],
    "helpers":            ["metric_set", "group_evaluate", "slice_by_time", "slice_by_numeric",
                           "register_metric_direction", "get_metric_direction", "resolve_metric_direction"],
}
for label, members in families.items():
    missing = [m for m in members if m not in names]
    print(f"{label:22s}{len(members):3d}" + (f"  NOT FOUND: {missing}" if missing else ""))
print("\nnot placed in a family:", [n for n in funcs if n not in sum(families.values(), [])])

print("\nrmse           ", inspect.signature(y.rmse))
print("mase           ", inspect.signature(y.mase))
print("winkler_score  ", inspect.signature(y.winkler_score))
print("dm_test        ", inspect.signature(y.dm_test))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">names in __all__: 85 | functions: 81 | classes: ['AssertionSet'] | data: ['BUILTIN_METRIC_DIRECTIONS', 'TARGET_VALUED_METRICS', 'DIAGNOSTIC_METRICS']
point error            10
scale-free (TS)         2
direction / bias        3
classification         12
intervals / quantiles  13
information criteria    3
diagnostic tests        6
forecast comparison     1
finance / ranking       7
curves                 11
residual structure      6
helpers                 7

not placed in a family: []

rmse            (truth: pandas.core.series.Series, estimate: pandas.core.series.Series, **kwargs) -&gt; pandas.core.frame.DataFrame
mase            (truth: pandas.core.series.Series, estimate: pandas.core.series.Series, train: Optional[pandas.core.series.Series] = None, m: int = 1, **kwargs) -&gt; pandas.core.frame.DataFrame
winkler_score   (truth: pandas.core.series.Series, lower: pandas.core.series.Series, upper: pandas.core.series.Series, alpha: float = 0.05, **kwargs) -&gt; pandas.core.frame.DataFrame
dm_test         (e1, e2, h: int = 1, loss: Union[str, Callable] = 'squared', hln: bool = True, alternative: str = 'two-sided') -&gt; pandas.core.frame.DataFrame</div>

## Example 1: one metric, a metric set, and a per-group table

The data is the refinery margins file; a linear model on `refinery_kbd` is trained on 2006 to 2017 and scored on 2018 to 2021 for all ten countries.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg

df = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
train, test = df[df["date"] < "2018-01-01"], df[df["date"] >= "2018-01-01"].copy()
fit = linear_reg().set_engine("sklearn").fit(train, "refinery_kbd ~ brent + urals_cracking_nw_europe + C(country)")
test["pred"] = fit.predict(test)[".pred"].to_numpy()

print(y.rmse(test["refinery_kbd"], test["pred"]))
mset = y.metric_set(y.rmse, y.mae, y.r_squared)
print("\nmetric_set:\n", mset(test["refinery_kbd"], test["pred"]).round(3).to_string(index=False))

per_group = y.group_evaluate(test, "refinery_kbd", "pred", "country", [y.rmse, y.mae])
print("\ngroup_evaluate columns:", per_group.columns.tolist())
print(per_group[per_group["metric"] == "rmse"][["group", "value", "n_obs"]].round(1).head(4).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  metric       value
0   rmse  264.512583

metric_set:
    metric   value
     rmse 264.513
      mae 182.679
r_squared   0.972

group_evaluate columns: ['group', 'metric', 'value', 'n_obs']
  group  value  n_obs
Algeria  150.1     48
Denmark   15.1     48
Germany  279.5     48
  Italy  303.2     48</div>

A pooled RMSE over ten series of very different scale is dominated by the largest ones. Scale-free metrics need the training series: `mase(truth, estimate, train=, m=)` scales the error by the in-sample naive error. On stacked panel data, the naive error should be computed per series; the call below uses a single series.

```python
ger = df[df["country"] == "Germany"].reset_index(drop=True)
g_train, g_test = ger[ger["date"] < "2018-01-01"], ger[ger["date"] >= "2018-01-01"]
f1 = linear_reg().set_engine("sklearn").fit(g_train, "refinery_kbd ~ brent + urals_cracking_nw_europe")
f2 = linear_reg().set_engine("sklearn").fit(g_train, "refinery_kbd ~ brent")
truth = g_test["refinery_kbd"].reset_index(drop=True)
p1, p2 = pd.Series(f1.predict(g_test)[".pred"].to_numpy()), pd.Series(f2.predict(g_test)[".pred"].to_numpy())

print("Germany, model with two predictors:")
print(pd.concat([m(truth, p1) for m in (y.rmse, y.mae, y.wape)]).round(3).to_string(index=False))
print(y.mase(truth, p1, train=g_train["refinery_kbd"].reset_index(drop=True), m=1).round(3).to_string(index=False), "(m=1: scaled by the training naive forecast; above 1 here means worse than that naive benchmark)")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Germany, model with two predictors:
metric   value
  rmse 235.267
   mae 205.173
  wape   0.117
metric  value
  mase  2.675 (m=1: scaled by the training naive forecast; above 1 here means worse than that naive benchmark)</div>

### Per-group scale-free metrics need `train_col`

`group_evaluate(..., metrics=metric_set(rmse, mase))` called **without** `train_col` does not raise: `mase` is left out of the result and only a warning is emitted. Pass `train_col=` to keep it. An unknown `group_col` raises a clear `ValueError`.

```python
import warnings
te = test[test["country"] == "Germany"].copy()
te["half"] = np.where(np.arange(len(te)) % 2 == 0, "a", "b")
both = y.metric_set(y.rmse, y.mase)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    no_train = y.group_evaluate(te, "refinery_kbd", "pred", "half", metrics=both)
print("without train_col -> metrics returned:", sorted(no_train["metric"].unique()), "| warnings:", len(caught))
with_train = y.group_evaluate(te, "refinery_kbd", "pred", "half", metrics=both, train_col="refinery_kbd")
print("with train_col    -> metrics returned:", sorted(with_train["metric"].unique()))
try:
    y.group_evaluate(te, "refinery_kbd", "pred", "nope", metrics=[y.rmse])
except ValueError as e:
    print("unknown group_col:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">without train_col -&gt; metrics returned: ['rmse'] | warnings: 2
with train_col    -&gt; metrics returned: ['mase', 'rmse']
unknown group_col: group_col 'nope' not found in data</div>

## Example 2: comparing two forecasts, and interval metrics

`dm_test(e1, e2, h=1, loss="squared", hln=True, alternative="two-sided")` takes two error series and tests whether their expected losses differ (Diebold-Mariano, with the Harvey-Leybourne-Newbold small-sample correction by default). Errors are `actual - forecast`, and a negative statistic means forecast 1 is more accurate (the function's docstring). It must be given errors for the same rows, on a single series; stacking countries would make the test meaningless.

```python
e1, e2 = (truth - p1).to_numpy(), (truth - p2).to_numpy()
print("rmse  two predictors:", round(float(y.rmse(truth, p1)["value"].iloc[0]), 1),
      "| one predictor:", round(float(y.rmse(truth, p2)["value"].iloc[0]), 1))
print(y.dm_test(e1, e2, h=1).round(4).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">rmse  two predictors: 235.3 | one predictor: 297.7
        metric       value
  dm_statistic     -6.3220
       p_value      0.0000
             n     48.0000
             h      1.0000
mean_loss_diff -33282.3887</div>

Interval metrics take lower and upper bounds. A fixed band of plus or minus 400 around the point forecast stands in for an interval here; the point is the metric, not the band.

```python
lower, upper = p1 - 400, p1 + 400
print(y.interval_coverage(truth, lower, upper).round(3).to_string(index=False))
print(y.interval_width(lower, upper).round(1).to_string(index=False))
print(y.winkler_score(truth, lower, upper, alpha=0.1).round(1).to_string(index=False))
print(y.pinball_loss(truth, p1, quantile=0.5).round(2).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">           metric  value
interval_coverage  0.938
        metric  value
interval_width  800.0
       metric  value
winkler_score  876.1
      metric  value
pinball_loss 102.59</div>


```mermaid
flowchart TD
    M["metric name"] --> R["resolve_metric_direction(name)"]
    R --> D{"kind of metric"}
    D -- "error or score, e.g. rmse, r_squared" --> OK["minimise or maximise: usable to rank"]
    D -- "best at a target, e.g. me, durbin_watson" --> T["ValueError unless register_metric_direction()"]
    D -- "diagnostic test, e.g. ljung_box, adf_test" --> X["ValueError: not a score"]
```

## Example 3: ranking direction, and what must not be ranked

`resolve_metric_direction(name)` says whether a metric is minimised or maximised when comparing candidates. Some metrics are best at a target value (`me`, `bias`, `tracking_signal` at 0, `durbin_watson` at 2, `interval_coverage` at its nominal level), and diagnostic tests (`ljung_box`, `adf_test`, ...) are not scores at all. Using them to rank raises `ValueError`; `register_metric_direction(name, direction)` is the explicit opt-in.

```python
for name in ["rmse", "r_squared", "hqic", "interval_coverage", "me", "durbin_watson", "ljung_box"]:
    try:
        print(f"{name:18s}->", y.resolve_metric_direction(name))
    except ValueError as e:
        print(f"{name:18s}-> ValueError:", str(e)[:78], "...")
print("\ntarget-valued metrics:", y.TARGET_VALUED_METRICS)
print("a diagnostic metric is flagged:", "ljung_box" in y.DIAGNOSTIC_METRICS, "| n builtin directions:", len(y.BUILTIN_METRIC_DIRECTIONS))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">rmse              -&gt; minimize
r_squared         -&gt; maximize
hqic              -&gt; minimize
interval_coverage -&gt; ValueError: 'interval_coverage' is best when closest to the nominal coverage level, not wh ...
me                -&gt; ValueError: 'me' is best when closest to 0.0, not when largest or smallest, so it cannot r ...
durbin_watson     -&gt; ValueError: 'durbin_watson' is best when closest to 2.0, not when largest or smallest, so  ...
ljung_box         -&gt; ValueError: 'ljung_box' is a diagnostic test (a test statistic and a p-value), not a score ...

target-valued metrics: {'me': 0.0, 'bias': 0.0, 'tracking_signal': 0.0, 'durbin_watson': 2.0, 'interval_coverage': None}
a diagnostic metric is flagged: True | n builtin directions: 50</div>

The diagnostics themselves are useful as reports. Residual autocorrelation on one series:

```python
resid = truth - p1
print(y.durbin_watson(resid).round(3).to_string(index=False))
print(y.ljung_box(resid, lags=5).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">       metric  value
durbin_watson  0.231
        metric     value
ljung_box_stat 13.742830
   ljung_box_p  0.017328</div>

A Durbin-Watson far below 2 and a small Ljung-Box p-value both say the residuals are serially correlated, so the model has left structure in the errors.

## The `mda` unit trap

Directional accuracy exists in two units in this library. The yardstick function `mda` returns a **fraction**; the engine statistics written by `ModelFit.extract_outputs()` (from `py_parsnip/utils/metrics_utils.py`) are on a 0 to 100 scale. The numbers below are for the same fit on the same rows.

```python
direct = float(y.mda(truth, p1)["value"].iloc[0])
stats = f1.evaluate(g_test).extract_outputs()[2]
engine = float(stats[(stats["metric"] == "mda") & (stats["split"] == "test")]["value"].iloc[0])
print("py_yardstick.mda:        ", round(direct, 4))
print("engine stats 'mda' (test):", round(engine, 2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">py_yardstick.mda:         0.5745
engine stats 'mda' (test): 57.45</div>

## Gotchas (verified here)

| Wrong | Right |
|---|---|
| `r_squared` called `rsq` | `r_squared()` (and `rsq_trad()` for the traditional form) |
| Reading result columns as `.metric` / `.estimate` | Columns are `metric` and `value` |
| Ranking by `durbin_watson`, `me` or `interval_coverage` | `ValueError`: best at a target, not at an extreme; rank by a loss such as `winkler_score` |
| Ranking by `ljung_box` or `adf_test` | `ValueError`: diagnostic tests report alongside, they do not rank |
| `dm_test` on stacked panel errors | One series at a time, errors for identical rows |
| `group_evaluate` with `mase` and no `train_col` | `mase` is silently absent (warning only); pass `train_col=` |
| Comparing `mda` from `py_yardstick` with the engine stats `mda` | Fraction versus 0 to 100 |

## Dashboard

The dashboard keeps its own metric registry, `services/metric_registry.py`, which maps front-end metric names to `py_yardstick` functions and carries a `rankable` flag (the diagnostic tests are `rankable=False`: skipped as a fallback primary metric and refused as an explicit one). `GET /api/metrics/` lists metrics with metadata and takes a `category` filter (regression, classification, time_series, probabilistic, diagnostic); `GET /api/metrics/names` lists canonical names; `/api/metrics/validate` checks a list. The Model Comparison tab ranks on the run's primary metric on test rows, and Model Details formats each metric from stored Decimals (per the repository's `CLAUDE.md`). The Comparison tab's "Pairwise Significance" panel runs `py_yardstick.dm_test` on two models' test rows, within one group, through `GET /api/results/{job}/diebold-mariano` (per the repository's `CLAUDE.md`; I did not open that route's code).

Model Details with the performance metric tiles and residual diagnostics:

![Model Details: performance metric tiles, residual diagnostics and the Forecast vs Actuals plot.](../images/dash/dash_details_forecast_vs_actuals.png)

Model Comparison, metric selection chips and the summary-statistics ranking table:

![Model Comparison, Metrics and Ranking: metric selection chips and the summary statistics table.](../images/dash/dash_comparison_leaderboard.png)

The significance panel itself has no capture in the catalog.

## When to use it, pros and cons

Use `py_yardstick` functions directly for custom scoring, and `metric_set` / `group_evaluate` for tables. Choose scale-free metrics when comparing across series of different scale.

| Pros | Cons |
|---|---|
| 81 functions with one return shape (`metric`, `value`) | Direction is by name; a custom metric needs `register_metric_direction` before it can rank |
| Refuses to rank target-valued and diagnostic metrics | Unit differences (`mda`) are easy to trip over |
| Intervals, quantiles, tests and finance metrics in one package | Some functions need extra inputs (`train=` for `mase`, bounds for intervals) |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 160: py_parsnip](172-submodule-py_parsnip.md), whose `stats` frame is built from these metrics
- [Chapter 16: WAPE, Gini, calibration and shared residuals](95-wape-gini-calibration-and-shared-residuals.md)
- [Chapter 15: Diagnostic plots and residual tests](85-diagnostic-plots-and-residual-tests.md)
