# Chapter 108: The dashboard Signals tab

The Signals tab of the React dashboard runs the Chapter 105 bridge on three tables you upload, and shows the signal, the convergence metrics, four panel charts and a backtest by fold. This chapter explains where the tab sits, what each control does, and how to reproduce its numbers in Python. The screenshots are from the catalog in `.claude_plans/textbook-ledger/screenshot-catalog.md`; they were captured with the dashboard's own bundled synthetic tables. The page labels its output "Research signal - not investment advice", and so does this chapter.

## Learning Objectives

- Find the Signals tab and name the backend routes behind it
- Load the bundled sample tables and run them with the sample settings
- Read the summary block, the four charts and the backtest-by-fold table
- Reproduce the tab's numbers with the Python API, both through the backend service and through the public `py_signals.tidymodels` functions
- Know what the tab refuses, and what its "Try it on generated data" panel is

## Where it lives

| Layer | Location |
|---|---|
| Sidebar and URL | Dashboard section, "Signals", `/dashboard/signals` (also a Spatial Hub station) |
| Page component | `react-dashboard/frontend/src/features/dashboard/SignalsTab.tsx`, charts in `SignalsCharts.tsx`, chart list in `signalsChartCatalog.ts` |
| Routes | `react-dashboard/backend/api/routes/signals.py`, mounted at `/api/signals` |
| Library calls | `react-dashboard/backend/services/signals_service.py`, which calls `signals_from_workflow`, `signal_ic`, `convergence_hit_rate` and `create_signal_report` |

The router is mounted only when the server runs Python 3.10 or newer (`main.py` guards the import); on an older interpreter the tab shows "Signals are unavailable on this API". A run is a background job: the page posts the request, then polls `GET /api/signals/status/{job_id}` until it completes.

## Step 1: inputs

![Signals tab, empty inputs](../images/dash/dash_signals_inputs.png)

*The Signals tab on first open: the "Research signal - not investment advice" banner, the three table slots and the sample-table downloads.*

The tab needs three tables. Their columns are fixed:

| Table | Columns |
|---|---|
| Fundamentals | `as_of_date`, `date`, `variable`, `value`, `value_type`, `publication_date` |
| Forward curves | `observation_date`, `target_period`, `forward_value` |
| Settlements | `settlement_period`, `settlement_value` |

Fundamentals is a long table of what was known on each `as_of_date`: rows of `value_type` `vintage_actual` carry a `publication_date`; rows of `fundamental_forecast` are driver forecasts issued on the as-of date. If you have no tables, the "No tables yet? Download sample tables" block downloads the three synthetic CSVs from `GET /api/signals/samples/{fundamentals,forwards,settlements}`; they are the same files you read in Chapter 105. The block also tells you which settings to use with them. The route `GET /api/signals/samples` returns those settings, which the next block prints from the running code.

```python
import sys
sys.path.insert(0, "react-dashboard/backend")
from api.routes import signals as routes

print("router prefix routes:")
for r in routes.router.routes:
    print(" ", sorted(r.methods)[0], r.path)
print()
print("sample settings:", routes.SAMPLE_SETTINGS)
print("limits: run needs at least", routes.svc.MIN_FORECAST_DATES, "forecast dates; models", routes.svc.FAIR_VALUE_MODELS)
print("figure kinds:", routes.svc.FIGURE_KINDS)
```

```text
router prefix routes:
  GET /samples
  GET /samples/{table}
  POST /datasets
  POST /run
  POST /backtest/run
  GET /status/{job_id}
  GET /asof/options
  POST /asof/run
  GET /figure/{job_id}/{kind}

sample settings: {'target': 'gasoil_spread_m2_m3', 'drivers': ['ara_gasoil_stocks_kt', 'oecd_eur_gasoil_diesel_stocks_mb', 'float_storage_eur_diesel_gasoil_mb'], 'product_type': 'spread'}
limits: run needs at least 6 forecast dates; models ('linear_reg', 'rand_forest')
figure kinds: ('divergence_heatmap', 'coverage_heatmap', 'divergence_timeseries', 'divergence_distribution')
```

![Signals tab with the sample tables chosen](../images/dash/dash_signals_inputs_filled.png)

*The form filled with the sample settings: target `gasoil_spread_m2_m3`, three drivers, product type Spread, model Linear regression, 24 forecast dates, 3 backtest folds.*

The controls:

| Control | Meaning | Notes |
|---|---|---|
| Target variable | the outcome in the fundamentals table, the quantity the fair value predicts | must exist in `variable` |
| Driver variables | comma-separated predictors | the target cannot also be a driver; at least one needed |
| Product type | Outright, Spread or Margin | for spreads and margins the divergence stays "simple" because prices can cross zero (Chapter 104) |
| Fair-value model | Linear regression (`linear_reg`) or Random forest (`rand_forest`, 100 trees) | the only two the service accepts |
| Forecast dates | how many of the latest forecast dates to use (default 24), or pick dates from the list that appears after the first run | at least 6; picked dates must have driver forecasts and a forward curve |
| Backtest folds | number of folds for "Backtest by fold" (default 3) | at least 2, and at least 3 forecast dates per fold |

## Step 2: run and read the summary

"Run signals" uploads the three files, registers the dataset (`POST /api/signals/datasets`), starts the job (`POST /api/signals/run`) and polls it. The model is refit at each forecast date using only data published by then.

![Signals summary](../images/dash/dash_signals_summary.png)

*The summary for the sample tables: signal for 2026-11, direction long, strength none, confidence low, divergence 11.582, 23 complete cohorts, 24 forecast dates, `signal_ic` -0.031, `convergence_hit_rate` 0.565, and the key findings.*

The summary block shows the assessment of the month after the latest forecast date (direction, strength, confidence, divergence, the convergence probability labelled "Price convergence to settlement"), the number of complete cohorts and forecast dates, the overall verdict, a metrics table with the cohort count behind each metric, and the key findings and warnings from the signal report.

The next block reproduces that block two ways. First it calls the backend service the tab calls (`build_dataset`, `run_signals`). Then it recomputes the metrics and findings with the public functions and checks they agree.

```python
import sys
sys.path.insert(0, "react-dashboard/backend")
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
from services import signals_service as svc
from api.routes import signals as routes

d = routes.SAMPLE_DIR
ds = svc.build_dataset(pd.read_csv(d / "fundamentals.csv"), pd.read_csv(d / "forwards.csv"), pd.read_csv(d / "settlements.csv"),
                       routes.SAMPLE_SETTINGS["target"], routes.SAMPLE_SETTINGS["drivers"], routes.SAMPLE_SETTINGS["product_type"])
dates = [f"{v:%Y-%m-%d}" for v in svc.list_vintages(ds)[-24:]]
panel, out = svc.run_signals(ds, dates, "linear_reg")

a = out["assessment"]
print("assessed period:", out["assessed_period"], "| direction:", a["direction"], "| strength:", a["strength"], "| confidence:", a["confidence"])
print("divergence:", round(a["current_divergence"], 3), "| convergence_probability:", round(a["convergence_probability"], 3))
print("forecast dates:", out["n_forecast_dates"], "| complete cohorts:", out["n_complete_cohorts"], "| rows:", out["n_rows"], "| verdict:", out["overall_verdict"])
print(out["metrics"].round(3).to_string(index=False))
print("key findings:")
for line in out["key_findings"]:
    print(" -", line)
print("warnings:", a["warnings"])
```

```text
assessed period: 2026-11 | direction: long | strength: none | confidence: low
divergence: 11.582 | convergence_probability: 0.25
forecast dates: 24 | complete cohorts: 23 | rows: 144 | verdict: NO_SIGNAL
              metric  value  n  horizon  defined
           signal_ic -0.031 23        1     True
convergence_hit_rate  0.565 23        1     True
key findings:
 - Panel contains 144 observations across 29 target periods
 - Signal recommendation for 2026-11: NO TRADE (confidence: low)
 - Statistical validation: 0/4 tests passed (invalid)
 - Mean compression rate: -2.273 across 23 cohorts
 - Directional consistency: 46.0%
 - Optimal entry horizon: M+2 (Sharpe: -0.09, hit rate: 58.3%)
warnings: ['Very close to settlement - limited time for convergence']
```

The numbers match the screenshot: 11.582, 0.250 (the convergence probability), 23 cohorts, `signal_ic` -0.031 and `convergence_hit_rate` 0.565. The Chapter 105 block reached the same metrics through `signals_from_workflow` directly, which is the point of the tab: it is a front end to that function, not a separate method.

## Step 3: the four charts

![Signals charts: divergence heatmap and data coverage](../images/dash/dash_signals_charts.png)

*Below the summary: "Divergence by timeline cutoff and horizon" (heatmap), "Data coverage", then "Divergence over time" and "Divergence distribution".*

The tab draws four panel plots, from `GET /api/signals/figure/{job_id}/{kind}`, as interactive plotly figures: `divergence_heatmap`, `coverage_heatmap`, `divergence_timeseries` and `divergence_distribution`. They are the plotly versions of `plot_divergence_heatmap`, `plot_coverage_heatmap`, `plot_divergence_timeseries` and `plot_divergence_distribution` (Chapters 100 and 107), drawn with `backend="plotly"` on the job's panel. A request for any other kind is a 400, and a plot that cannot be drawn is a 422 with the reason.

To confirm the figure endpoint's code path, the block draws the four kinds from the panel the previous run returned and prints the trace types.

```python
import sys
sys.path.insert(0, "react-dashboard/backend")
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
from services import signals_service as svc
from api.routes import signals as routes

d = routes.SAMPLE_DIR
ds = svc.build_dataset(pd.read_csv(d / "fundamentals.csv"), pd.read_csv(d / "forwards.csv"), pd.read_csv(d / "settlements.csv"),
                       routes.SAMPLE_SETTINGS["target"], routes.SAMPLE_SETTINGS["drivers"], routes.SAMPLE_SETTINGS["product_type"])
dates = [f"{v:%Y-%m-%d}" for v in svc.list_vintages(ds)[-24:]]
panel, out = svc.run_signals(ds, dates, "linear_reg")
for kind in svc.FIGURE_KINDS:
    fig = svc.make_figure(panel, kind)
    print(f"{kind:24s} {type(fig).__name__:7s} traces: {[t.type for t in fig.data][:3]} ...")
try:
    svc.make_figure(panel, "equity_curve")
except KeyError as exc:
    print("unknown kind ->", type(exc).__name__, exc)
```

```text
divergence_heatmap       Figure  traces: ['heatmap'] ...
coverage_heatmap         Figure  traces: ['heatmap'] ...
divergence_timeseries    Figure  traces: ['scatter', 'scatter', 'scatter'] ...
divergence_distribution  Figure  traces: ['histogram'] ...
unknown kind -> KeyError 'equity_curve'
```

The heatmap in the screenshot shows the same pattern as Figure 196.2 on a shorter window: a deep blue block at M+0 and M+1 in mid-2026 and dark red at M+2 to M+4 in the last cells. The coverage panel is a single flat colour for the reason given in Chapter 107: one observation per horizon per forecast date.

## Step 4: backtest by fold

![Backtest by fold](../images/dash/dash_signals_backtest.png)

*"Backtest by fold" below the charts, with two metrics per fold. The "Try it on generated data" panel begins underneath.*

"Backtest by fold" splits the forecast dates into contiguous folds of equal size (the last fold takes the remainder) and, per fold, refits once at the fold's first date (`fit_at`) and scores that single fit on the fold's dates. The table shows the refit date, the metric, its value and the cohorts behind it. Three folds of 8 dates give the three refit dates in the screenshot, 2024-11-01, 2025-07-01 and 2026-03-01.

The block does the same with the public functions only: `signals_from_workflow(..., fit_at=origin, assess=False)` per fold, then `convergence_hit_rate` and `signal_ic` with `pooled=True`.

```python
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_signals.tidymodels import signals_from_workflow

SAMPLE = "react-dashboard/backend/sample_data/signals/"          # run from the repository root
fund = pd.read_csv(SAMPLE + "fundamentals.csv", parse_dates=["as_of_date", "date", "publication_date"])
fwd = pd.read_csv(SAMPLE + "forwards.csv", parse_dates=["observation_date"]).astype({"target_period": str})
settle = pd.read_csv(SAMPLE + "settlements.csv").astype({"settlement_period": str})
TARGET = "gasoil_spread_m2_m3"
DRIVERS = ["ara_gasoil_stocks_kt", "oecd_eur_gasoil_diesel_stocks_mb", "float_storage_eur_diesel_gasoil_mb"]

def frames_for(vintage):
    """Point-in-time frames for one forecast date: (fit frame, predict frame)."""
    cols = [TARGET] + DRIVERS
    at = fund[fund.as_of_date == vintage]
    actual = at[(at.value_type == "vintage_actual") & at.variable.isin(cols)]
    values = actual.pivot_table(index="date", columns="variable", values="value", aggfunc="first").reindex(columns=cols).dropna()
    published = actual.pivot_table(index="date", columns="variable", values="publication_date", aggfunc="first")
    fit = values.assign(publication_date=published.loc[values.index, cols].max(axis=1)).reset_index()
    fc = at[(at.value_type == "fundamental_forecast") & at.variable.isin(DRIVERS)]
    pred = fc.pivot_table(index="date", columns="variable", values="value", aggfunc="first").reindex(columns=DRIVERS).dropna()
    return fit, pred.assign(publication_date=vintage).reset_index()

VINTAGES = sorted(set(fund[fund.value_type == "fundamental_forecast"].as_of_date) & set(fwd.observation_date))
LAST24 = VINTAGES[-24:]
WF = workflow().add_formula(f"{TARGET} ~ " + " + ".join(DRIVERS)).add_model(linear_reg())
from py_signals.tidymodels import signals_from_workflow, signal_ic, convergence_hit_rate

folds = [LAST24[i * 8:(i + 1) * 8] for i in range(3)]
rows = []
for k, fold in enumerate(folds, start=1):
    origin = fold[0]
    panel = signals_from_workflow(WF, fold, frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                                  product_type="spread", fit_at=origin, restrict_forwards=True, assess=False).panel
    for frame in (convergence_hit_rate(panel, pooled=True), signal_ic(panel, pooled=True)):
        m = frame.loc[frame["group"] == "(pooled)"].iloc[0]
        rows.append(dict(fold=k, refit_date=origin.date(), metric=m["metric"], value=round(float(m["value"]), 3), cohorts=int(m["n"])))
print(pd.DataFrame(rows).to_string(index=False))
```

```text
 fold refit_date               metric  value  cohorts
    1 2024-11-01 convergence_hit_rate  1.000        7
    1 2024-11-01            signal_ic  0.286        7
    2 2025-07-01 convergence_hit_rate  0.571        7
    2 2025-07-01            signal_ic  0.107        7
    3 2026-03-01 convergence_hit_rate  0.286        7
    3 2026-03-01            signal_ic  0.429        7
```

The values agree with the screenshot's table. They also show why a backtest by fold is worth running: the hit rate runs 1.000, 0.571 and 0.286 across the three folds, and the IC 0.286, 0.107 and 0.429, from only 7 cohorts each. The folds disagree in sign of the story (the hit rate falls while the IC rises), so a single 24-date number such as -0.031 hides a lot of variation, and 7 cohorts is too few to say which fold is typical. The tab does not report inference columns, so Chapter 106's `inference=True` is the way to put an interval on these.

## What the tab refuses

Requests are validated before a job starts, so bad input is an HTTP 4xx rather than a failed job: an unknown model, unparseable dates, dates with no driver forecasts or forward curve, fewer than six forecast dates, too few dates per fold, and, through the library adapter, any input row published after its forecast date. The block triggers three of these on purpose.

```python
import sys
sys.path.insert(0, "react-dashboard/backend")
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
from services import signals_service as svc
from api.routes import signals as routes

d = routes.SAMPLE_DIR
fund = pd.read_csv(d / "fundamentals.csv")
args = (pd.read_csv(d / "forwards.csv"), pd.read_csv(d / "settlements.csv"),
        routes.SAMPLE_SETTINGS["target"], routes.SAMPLE_SETTINGS["drivers"], routes.SAMPLE_SETTINGS["product_type"])
ds = svc.build_dataset(fund, *args)
dates = [f"{v:%Y-%m-%d}" for v in svc.list_vintages(ds)[-24:]]

def attempt(label, fn):
    try:
        fn(); print(label, "-> accepted")
    except Exception as exc:
        print(label, "->", type(exc).__name__ + ":", str(exc)[:110])

attempt("3 forecast dates", lambda: svc.validate_run(ds, dates[:3], "linear_reg"))
attempt("unknown model", lambda: svc.validate_run(ds, dates, "xgboost"))
attempt("3 folds over 8 dates", lambda: svc.validate_run(ds, dates[:8], "linear_reg", n_folds=3))

leaky = fund.copy()
mask = (leaky.value_type == "vintage_actual") & (leaky.as_of_date == dates[-1])
leaky.loc[mask, "publication_date"] = "2027-01-01"
attempt("rows published after the forecast date", lambda: svc.validate_run(svc.build_dataset(leaky, *args), dates, "linear_reg"))
```

```text
3 forecast dates -> ValueError: need at least 6 forecast dates, got 3
unknown model -> ValueError: model must be one of ('linear_reg', 'rand_forest')
3 folds over 8 dates -> ValueError: n_folds must be >= 2 with at least 3 forecast dates per fold
rows published after the forecast date -> VintageIntegrityError: Look-ahead: fit frame column 'publication_date' has rows published 2027-01-01, after forecast date 2026-10-01 
```

## "Try it on generated data": the as-of workflow

Below the results sits a second panel, "As-of workflow: candidates, selection, signal and trades". It does not use the three tables above. Its Data select offers generated data or two uploaded CSVs (`data_source` `generated` or `upload`; the upload needs fundamentals and a curve file, whose format I did not examine here). In the generated case it makes a synthetic market twice, once with a signal planted in the forward curve and once with none, backtests four candidate models (a single-variable baseline, a multivariate ridge, a random forest and an ARIMA plus XGBoost model) point in time over horizons M+1 to M+6 on the first 75 percent of as-of dates, selects one by Pareto then desirability, and then scores signal tests and a costed trade simulation, with the last 25 percent held out. Its controls (planted strength, seed, daily rows per group, first training window in months, trade parameters) map to `POST /api/signals/asof/run`; the page says each trade parameter left blank is computed on the tuning slice, which is `default_trade_params` from Chapter 106.

No capture of this panel is available in the screenshot catalog, so none is shown. I also did not run the workflow for this chapter: it refits four models, one of them time series, across two variants, and it needs a synthetic generator script that a deployment may not have. The block checks only whether the generator is present in this checkout.

```python
import sys
sys.path.insert(0, "react-dashboard/backend")
from services import asof_signal_service as asof

print("generator found:", asof.resolve_generator_path() is not None)
print("candidates:", list(asof.CANDIDATES))
print("variants:", asof.VARIANTS, "| horizons:", asof.HORIZONS, "| tuning fraction:", asof.TUNING_FRACTION)
print("figure kinds:", asof.FIGURE_KINDS)
print("trade parameter keys:", asof.TRADE_PARAM_KEYS)
```

```text
generator found: True
candidates: ['baseline', 'ridge', 'forest', 'arima_boost']
variants: ('planted', 'null') | horizons: (1, 2, 3, 4, 5, 6) | tuning fraction: 0.75
figure kinds: ('error_by_horizon', 'direction_by_horizon', 'divergence_paths', 'convergence_paths', 'ic_by_horizon', 'hit_rate_by_horizon', 'equity_curve', 'drawdown')
trade parameter keys: ('entry_threshold', 'cost_per_trade', 'exit_fraction', 'stop_multiple', 'slippage_frac')
```

## When to use the tab, pros and cons

| Pros | Cons |
|---|---|
| Three files to a signal, metrics and charts without writing code | Two models only (linear and random forest); a custom workflow needs Python |
| Same code path as the library, so results match a script | The main run has no inference columns and no trade simulation; use Chapter 106 for those (the as-of panel simulates trades, but on its own data source) |
| Validation before the run, including the look-ahead check | One target and one product type per run; stacked series (group column) are not exposed |
| Interactive plotly charts | Four panel plots; the cohort, funnel and vintage-audit plots of Chapter 107 are Python only |

## Summary

- The Signals tab is a front end to `signals_from_workflow`; its numbers equal the Python run on the same inputs.
- Inputs are three tables with fixed columns, a target, drivers, a product type and a model.
- The summary, four charts and backtest by fold answer different questions; the fold table shows how unstable a small-cohort metric is.
- Bad input is refused before a job starts.
- The generated-data panel is a separate demonstration and was not run for this chapter.

## Exercises

1. In the form, set Forecast dates to 12 and compare the summary with `signals_from_workflow(WF, LAST24[-12:], ...)`.
2. Switch the model to Random forest and compare `signal_ic` with the forest row of Chapter 105.
3. Call `svc.run_backtest` with 4 folds on 24 dates. Why does the validation accept it, and how many cohorts does each fold score?

## Related chapters

Chapter 105 (the bridge), Chapter 106 (evaluation), Chapter 107 (EDA), Chapter 104 (panels), `quickstart/SIGNALS_GUIDE.md`.
