# py_signals.tidymodels

Adapter between py-tidymodels workflows and `py_signals`. It refits a workflow at each forecast date on point-in-time data, turns the predictions into a vintaged fair-value curve, and scores the resulting divergence panel with yardstick-shaped metrics. Needs Python 3.10+.

```python
from py_signals.tidymodels import (
    vintaged_forecast_from_predictions, vintaged_forecast_from_backtest, signals_from_workflow,
    signals_from_workflow_set, entry_exit_pairs, signal_ic, convergence_hit_rate,
    SignalResult, SignalResultSet,
)
```

## Functions

| Name | Purpose |
|------|---------|
| `vintaged_forecast_from_predictions(per_vintage, *, date_col="date", pub_col="publication_date", product_type="spread", target_period_format="%Y-%m", group_col=None)` | Build a `VintagedForecast` from `{forecast_date: (fit_frame, predict_frame, predictions)}`. `data_vintage` is the latest `pub_col` among the rows passed to `fit()` and `predict()`. Raises `VintageIntegrityError` if any input row was published after its forecast date. `target_period_format` turns each prediction date into a `target_period`: a strftime format (contains `%`), or the pandas alias `"M"` (`YYYY-MM`) or `"Q"` (`YYYYQn`, a quarterly product). Any other alias, a format `parse_period` cannot read, or two predictions of one forecast date landing on the same period raises `ValueError`. `group_col` names a predict-frame column that identifies the series; each prediction is tagged with it and stored as `group`. |
| `vintaged_forecast_from_backtest(results, *, wflow_id=None, product_type="spread", target_period_format="%Y-%m")` | Build a `VintagedForecast` from a `BacktestResults` (reads `results.collect_predictions()` and `results.date_col`; `py_backtest` is not imported). `vintage_date` becomes `observation_date` and `data_vintage`, the date column becomes `target_period` through `target_period_format` (as in `vintaged_forecast_from_predictions`; default `"%Y-%m"`, the month), `.pred` becomes the forecast value (the `value` column of `to_dataframe()`). `wflow_id` is required when the results hold more than one workflow; a missing or unknown id raises `ValueError` listing the available ids. A vintage contributes one target month per assessed observation, so M+3 signals need `assess >= 4`. `BacktestResultsGrouped` is not accepted: call it once per `get_group_results(group)`. |
| `signals_from_workflow(wf, vintages, frames_for, forwards, settlements, *, predictors, outcome, target_period=None, product_type="spread", fit_at=None, restrict_forwards=False, assess=True, horizons=(1,), date_col="date", pub_col="publication_date", keep_fits=False, forward_columns=None, settlement_columns=None, target_period_format="%Y-%m", group_col=None, inference=False, alpha=0.05, n_resamples=2000, seed=0)` | Refit `wf` at each vintage, build fair values, `align()` with the forward curve and settlements, run `assess_signal()` (latest M+1 target unless `target_period` is given) and score the panel. Returns a `SignalResult`. Options: `fit_at` fits once on `frames_for(fit_at)[0]` and reuses that fit for every vintage; `restrict_forwards=True` keeps only forward rows whose `observation_date` is in `vintages`; `assess=False` skips `assess_signal` (`assessment` is `None`). `keep_fits=True` stores the fitted workflows on `SignalResult.fits` as `{vintage: fit}` (with `fit_at`, every vintage maps to the one shared fit) so they can go to `fit.sensitivity()` or `py_optimize.optimize_inputs()`. `forward_columns` / `settlement_columns` rename the input columns (`{"observation_date", "target_period", "value"}` and `{"settlement_period", "value"}`, plus `"group"` with `group_col`); an unknown key raises `ValueError`, and `restrict_forwards` reads the mapped observation-date column. `group_col` names the series column of the predict frames, forwards and settlements: the workflow is still fit once per vintage on all rows, `align()` matches within group, the panel gains a `group` column and the metrics score per group. `group_col` needs `assess=False` (a `ValueError` is raised before any refit otherwise); assess each series with `assess_signal(result.panel, target_period, group=...)`. `inference`, `alpha`, `n_resamples` and `seed` go to `signal_ic` and `convergence_hit_rate`. A `WorkflowSet` raises `TypeError`; use `signals_from_workflow_set`. The dashboard signals service calls this function. |
| `signals_from_workflow_set(ws, vintages, frames_for, forwards, settlements, **kwargs)` | Run `signals_from_workflow` for every workflow of a `WorkflowSet`, forwarding all keyword arguments. Returns a `SignalResultSet`; an error in one workflow propagates. |
| `entry_exit_pairs(panel, horizon=1)` | The `(divergence, move)` pair behind each cohort that `signal_ic` scores: columns `group`, `target_period`, `divergence`, `move`, sorted by group then chronologically. `len(entry_exit_pairs(p, h))` equals the summed `n` of `signal_ic(p, h)`. |
| `signal_ic(panel, horizon=1, pooled=False, *, inference=False, alpha=0.05, n_resamples=2000, seed=0)` | Spearman correlation between divergence at M+`horizon` and the forward's later move to M+0. Positive means forwards moved toward the fair value. One row per group: `group`, `metric`, `value`, `n`, `horizon` (a panel without a `group` column is one group named `"all"`). `pooled=True` appends a `"(pooled)"` row scoring every group's cohorts together. `inference=True` adds `p_value`, `conf_low`, `conf_high` and `n_eff`; see "Inference" below. See "Undefined rows" below. |
| `convergence_hit_rate(panel, horizon=1, pooled=False, *, inference=False, alpha=0.05, n_resamples=2000, seed=0)` | Share of complete cohorts whose forward moved in the direction of the divergence. Same columns and `pooled` option. Rows whose divergence or move is zero have no direction and are excluded. |
| `SignalResultSet` | Dataclass with `results` (`{wflow_id: SignalResult}` in workflow-set order) and `collect_metrics()`, a long frame `wflow_id, group, metric, value, n, horizon` (plus the inference columns when `inference=True`). |
| `SignalResult` | Dataclass with `panel` (`DivergencePanel`), `assessment` (`AssessmentResult` or `None`, the result of `assess_signal`) and `metrics` (`signal_ic` and `convergence_hit_rate` at horizon 1, stacked) and `fits` (`None` unless `keep_fits=True`). |

Both metrics are registered with `py_yardstick.register_metric_direction(..., "maximize")`, so `py_tune` and `WorkflowSet.rank_results` rank them highest-first.

## Undefined rows

Both metrics use one rule: a row whose sign or rank is undefined is not an observation.

- Rows with a NaN divergence or move are excluded.
- `convergence_hit_rate` also excludes rows where the divergence or the move is exactly zero. `n` is the number of rows used.
- `signal_ic` is NaN when divergence or move is constant across the remaining rows (rank correlation is undefined) or when 2 or fewer rows remain. `n` is still the number of cohorts used, so a NaN value with a positive `n` means "scored, but undefined"; consumers (the MCP tool, the dashboard) show it as `undefined`.
- `convergence_hit_rate` is NaN when no valid row remains. A zero move is never scored as a miss and a zero-divergence, zero-move pair is never scored as a hit.

## Inference

With `inference=True`, `signal_ic` and `convergence_hit_rate` add `p_value`, `conf_low`, `conf_high` and `n_eff`. A cohort scored at M+h spans h months, so neighbouring cohorts share h-1 months of forward moves and the pairs overlap: they are serially dependent. An i.i.d. Spearman or binomial p-value would then be too small. The columns come from the stationary block bootstrap in `py_signals.analysis.inference` with mean block length `max(1, horizon)` (`block_bootstrap_pvalue`, `block_bootstrap_ci`), and `n_eff` is `effective_sample_size(n, max(1, horizon))`, the number of roughly independent cohorts. The pairs are taken in `entry_exit_pairs` order, `alpha` sets the interval, `seed` makes repeated calls agree, and the columns are NaN wherever `value` is NaN. The default frame keeps its five columns.

## Input contract for `signals_from_workflow`

- `frames_for(v)` returns `(fit_frame, predict_frame)` for forecast date `v`. Both need a `date` column and a `publication_date` column; `fit_frame` also needs the `outcome` column. Every `predict_frame` row is a target month and must carry the driver values in `predictors`.
- Include the forecast month itself (M+0) in `predict_frame`: without an M+0 row no cohort completes and the metrics are NaN with `n = 0`.
- `forwards` has columns `observation_date`, `target_period` (`YYYY-MM`, or `YYYYQn` with `target_period_format="Q"`), `forward_value`. `settlements` has `settlement_period` and `settlement_value`. Other names go in `forward_columns` / `settlement_columns`.

## Example (real data)

Refinery margin signal from the dashboard sample data (`react-dashboard/backend/sample_data/refinery_margins.csv`): fit `margin ~ brent` on the months published by each forecast date, predict the current and next three months holding Brent at its last published value, and compare with a persistence forward curve built from the same series. Run from the repository root.

```python
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_signals.tidymodels import signals_from_workflow, signal_ic, convergence_hit_rate

raw = pd.read_csv("react-dashboard/backend/sample_data/refinery_margins.csv",
                  usecols=["date", "brent", "brent_cracking_nw_europe"], parse_dates=["date"])
m = (raw.drop_duplicates("date").set_index("date").sort_index()
        .resample("MS").last().dropna().rename(columns={"brent_cracking_nw_europe": "margin"}))
m["publication_date"] = m.index + pd.Timedelta(days=5)       # when each month's value became known
m = m.reset_index()

vintages = list(m.date[(m.date >= "2014-01-01") & (m.date <= "2016-12-01")] + pd.Timedelta(days=10))

def frames_for(v):
    known = m[m.publication_date <= v]
    last = known.iloc[-1]
    future = pd.DataFrame({"date": pd.date_range(last.date, periods=4, freq="MS"),
                           "brent": last.brent, "publication_date": last.publication_date})
    return known, future

fwd = []
for v in vintages:
    known, fut = frames_for(v)
    for d in fut.date:
        fwd.append({"observation_date": v, "target_period": f"{d:%Y-%m}",
                    "forward_value": float(known.margin.iloc[-1])})
forwards = pd.DataFrame(fwd)
settlements = pd.DataFrame({"settlement_period": m.date.dt.strftime("%Y-%m"), "settlement_value": m.margin})

wf = workflow().add_formula("margin ~ brent").add_model(linear_reg())
res = signals_from_workflow(wf, vintages, frames_for, forwards, settlements,
                            predictors=["brent"], outcome="margin")
print(res.metrics)
print(res.assessment.recommendation.trade_action)
print(signal_ic(res.panel, horizon=2))
print(convergence_hit_rate(res.panel, horizon=2))
# metric                  value   n  horizon
# signal_ic            0.428011  35        1
# convergence_hit_rate 0.685714  35        1
# TradeAction.NO_TRADE
```

## Look-ahead is rejected

```python
import numpy as np
from py_signals.exceptions import VintageIntegrityError

forecast_date = pd.Timestamp("2025-06-27")
fit = pd.DataFrame({"date": [pd.Timestamp("2025-05-01")], "publication_date": [pd.Timestamp("2025-06-20")]})
late = pd.DataFrame({"date": [pd.Timestamp("2025-07-01")], "publication_date": [pd.Timestamp("2025-07-04")]})
try:
    vintaged_forecast_from_predictions({forecast_date: (fit, late, np.array([1.0]))})
except VintageIntegrityError as exc:
    print(exc.violations[0]["column"], exc.violations[0]["frame"])  # publication_date predict
```
