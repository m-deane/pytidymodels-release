# Chapter 105: Signals from a workflow on the bundled sample tables

This tutorial runs the py-tidymodels bridge, `py_signals.tidymodels`, on the three synthetic tables that ship with the React dashboard. The bridge refits a workflow at every forecast date on data published by that date, turns the predictions into point-in-time fair values, aligns them with the forward curve and settlements, and scores the result. It is the same code path the dashboard Signals tab calls, so the numbers here can be compared with that tab (Chapter 108). Everything is synthetic, labelled so by the dashboard, and not investment advice.

## Learning Objectives

- Read the three sample tables and say what each column means
- Write a `frames_for(vintage)` function that returns only data published by the forecast date
- Run `signals_from_workflow` and read `panel`, `assessment` and `metrics` on the result
- Watch the bridge refuse a leaky `frames_for`
- Use `horizons`, `fit_at`, `assess`, `keep_fits` and `inference`
- Compare workflows with `signals_from_workflow_set`
- Build a `VintagedForecast` by hand with `vintaged_forecast_from_predictions`

Chapter 99 develops the bridge on a different, longer scenario and covers grouped hubs and quarterly products; this page is the short path from three files to a result. Each block is self-contained and must be run from the repository root, because it reads the sample tables by relative path.

## The sample tables

The files live in `react-dashboard/backend/sample_data/signals/`. The dashboard serves them at `GET /api/signals/samples/{fundamentals,forwards,settlements}` and describes them as synthetic output of a pinned generator, cut to one target and its three drivers.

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

print("fundamentals", fund.shape, "| forwards", fwd.shape, "| settlements", settle.shape)
print(fund.value_type.value_counts().to_string())
print("variables:", sorted(fund.variable.unique()))
print("forecast dates (as_of_date):", fund.as_of_date.nunique(), fund.as_of_date.min().date(), "to", fund.as_of_date.max().date())
print("forward curve: target periods", fwd.target_period.min(), "to", fwd.target_period.max(), "| settlements", settle.settlement_period.min(), "to", settle.settlement_period.max())
one = fund[(fund.as_of_date == VINTAGES[40]) & (fund.variable == DRIVERS[0])]
print("\none forecast date, one driver:", VINTAGES[40].date())
print(one.groupby("value_type").agg(rows=("value", "size"), first_date=("date", "min"), last_date=("date", "max"), last_published=("publication_date", "max")).to_string())
```

```text
fundamentals (16869, 6) | forwards (636, 3) | settlements (36, 2)
value_type
vintage_actual          14961
fundamental_forecast     1908
variables: ['ara_gasoil_stocks_kt', 'float_storage_eur_diesel_gasoil_mb', 'gasoil_spread_m2_m3', 'oecd_eur_gasoil_diesel_stocks_mb']
forecast dates (as_of_date): 106 2018-01-01 to 2026-10-01
forward curve: target periods 2018-01 to 2027-03 | settlements 2023-10 to 2026-09

one forecast date, one driver: 2021-05-01
                      rows first_date  last_date last_published
value_type                                                     
fundamental_forecast     6 2021-05-01 2021-10-01            NaT
vintage_actual          36 2018-05-01 2021-04-01     2021-04-29
```

Each row says: on `as_of_date`, the variable `variable` for month `date` had `value`. Rows of type `vintage_actual` are history as published (they carry a `publication_date`); rows of type `fundamental_forecast` are the analyst's forward view issued on that `as_of_date` and have no publication date. A forecast date is usable only when it also has a forward curve.

## Point-in-time frames

The bridge asks for one function, `frames_for(vintage)`, that returns two frames: the rows to fit on (outcome, drivers and a `publication_date`) and the rows to predict from (drivers for each target month and a `publication_date`). Nothing after the vintage may appear in either.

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

fit, pred = frames_for(VINTAGES[40])
print("vintage", VINTAGES[40].date())
print("fit frame  :", fit.shape, "| months", fit.date.min().date(), "to", fit.date.max().date())
print("   latest publication_date in fit :", fit.publication_date.max().date())
print("predict    :", pred.shape, "| months", pred.date.min().date(), "to", pred.date.max().date())
print("   publication_date in predict    :", pred.publication_date.unique()[0].date())
print(fit.tail(2).round(2).to_string(index=False))
```

```text
vintage 2021-05-01
fit frame  : (34, 6) | months 2018-05-01 to 2021-02-01
   latest publication_date in fit : 2021-04-15
predict    : (6, 5) | months 2021-05-01 to 2021-10-01
   publication_date in predict    : 2021-05-01
      date  gasoil_spread_m2_m3  ara_gasoil_stocks_kt  oecd_eur_gasoil_diesel_stocks_mb  float_storage_eur_diesel_gasoil_mb publication_date
2021-01-01                -2.65               2314.97                            266.96                                3.32       2021-03-15
2021-02-01                -6.79               2105.57                            281.79                                5.10       2021-04-15
```

The fit frame holds only months whose latest `publication_date` is on or before the forecast date: here the last month in it is 2021-02, published 2021-04-15, while month 2021-03 is not yet in the frame, so a model fitted on it cannot know a later release. The predict frame has one row per target month for which the driver forecasts are complete, and the bridge turns each row into a fair value for that month.

## One call: refit, align, assess, score

`signals_from_workflow(wf, vintages, frames_for, forwards, settlements, predictors=..., outcome=..., product_type=...)` runs the whole loop. `restrict_forwards=True` keeps only forward-curve rows observed on the chosen vintages, which is what the dashboard does. The block uses the last 24 forecast dates and a linear regression of the spread on its three drivers.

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
import time
from py_signals.tidymodels import signals_from_workflow

t0 = time.time()
result = signals_from_workflow(WF, LAST24, frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True)
print(f"{time.time() - t0:.1f} s for {len(LAST24)} refits")
print(type(result).__name__, "| fields: panel, assessment, metrics, fits")
print()
print(result.panel.summary())
print(result.metrics.round(3).to_string(index=False))
print()
print(result.assessment)
d = result.assessment.to_dict()
print({k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in d.items() if k in ("target_period", "horizon", "current_divergence", "direction", "strength", "confidence", "convergence_probability", "recommendation")})
```

```text
0.6 s for 24 refits
SignalResult | fields: panel, assessment, metrics, fits

DivergencePanel Summary
============================================================
Rows: 144
Observation Date Range: 2024-11-01 to 2026-10-01
Unique Observation Dates: 24
Unique Target Periods: 29
Horizons: [0, 1, 2, 3, 4, 5]

Divergence Statistics:
  Mean:  -3.3656
  Std:   17.5642
  Min:   -78.8491
  25%:   -4.1751
  50%:   1.0682
  75%:   5.7937
  Max:   30.6083

Settlement Coverage:
  Settled: 23 (16.0%)
  Pending: 121 (84.0%)
group               metric  value  n  horizon
  all            signal_ic -0.031 23        1
  all convergence_hit_rate  0.565 23        1

AssessmentResult(2026-11 M+1 no_trade/low conv_prob=0.25)
{'target_period': '2026-11', 'horizon': 1, 'current_divergence': 11.582, 'recommendation': 'no_trade', 'confidence': 'low', 'direction': 'long', 'strength': 'none', 'convergence_probability': 0.25}
```

`metrics` has one row per metric and horizon. `signal_ic` is the rank correlation between the divergence at the entry horizon and the forward's later move to its M+0 price; `convergence_hit_rate` is the share of cohorts whose forward moved in the direction of the divergence. `n` is the number of cohorts scored, and a metric can be undefined while `n` is positive (a constant divergence has no rank correlation). The assessment is for the month after the latest forecast date (2026-11 here); the dashboard assesses the same month. These numbers, 144 rows, 29 target periods, `signal_ic` -0.031 and `convergence_hit_rate` 0.565 over 23 cohorts, are the same ones the dashboard shows for this input (Chapter 108). With 23 cohorts and an IC near zero, this signal has no demonstrated skill; the assessment says `no_trade` with `none` strength for that reason.

## The bridge refuses a leaky `frames_for`

The check runs on each pair of frames before that vintage is refit. The block makes the fit frame leak by stamping every row as published a month after the forecast date.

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
from py_signals.tidymodels import signals_from_workflow

def leaky_frames(vintage):
    fit, pred = frames_for(vintage)
    fit = fit.assign(publication_date=vintage + pd.Timedelta(days=30))
    return fit, pred

try:
    signals_from_workflow(WF, LAST24, leaky_frames, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                          product_type="spread", restrict_forwards=True)
except Exception as exc:
    print(type(exc).__name__)
    print(str(exc)[:400])
```

```text
VintageIntegrityError
Look-ahead: fit frame column 'publication_date' has rows published 2024-12-01, after forecast date 2024-11-01 (1 violation detected)
```

## Options: horizons, one fit, no assessment, kept fits

`horizons` sets which entry horizons are scored (default `(1,)`). `fit_at` fits once on `frames_for(fit_at)[0]` and reuses that fit for every vintage, each predicting from its own driver forecasts; the dashboard's backtest uses this to refit once per fold. `assess=False` skips the assessment. `keep_fits=True` stores `{vintage: fitted workflow}` on `result.fits`. `inference=True` adds overlap-aware columns to the metrics (Chapter 106 explains them).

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
from py_signals.tidymodels import signals_from_workflow

kw = dict(predictors=DRIVERS, outcome=TARGET, product_type="spread", restrict_forwards=True)
multi = signals_from_workflow(WF, LAST24, frames_for, fwd, settle, horizons=(1, 2, 3), assess=False, **kw)
print("horizons 1-3, no assessment:", multi.assessment)
print(multi.metrics.round(3).to_string(index=False))

once = signals_from_workflow(WF, LAST24, frames_for, fwd, settle, fit_at=LAST24[0], assess=False, keep_fits=True, **kw)
print("\nfit_at=first vintage:")
print(once.metrics.round(3).to_string(index=False))
print("fits kept:", len(once.fits), "| distinct fitted objects:", len({id(v) for v in once.fits.values()}))
```

```text
horizons 1-3, no assessment: None
group               metric  value  n  horizon
  all            signal_ic -0.031 23        1
  all convergence_hit_rate  0.565 23        1
  all            signal_ic -0.023 22        2
  all convergence_hit_rate  0.682 22        2
  all            signal_ic -0.086 21        3
  all convergence_hit_rate  0.667 21        3

fit_at=first vintage:
group               metric  value  n  horizon
  all            signal_ic  0.105 23        1
  all convergence_hit_rate  0.609 23        1
fits kept: 24 | distinct fitted objects: 1
```

The single-fit run scores differently from the refit-every-date run (IC 0.105 against -0.031 at horizon 1) because the two use different models at most dates. With 23 cohorts I have not tested whether that gap is more than noise, so do not read it as one scheme being better. All 24 entries of `fits` point at one fitted object under `fit_at`.

## Several workflows at once

`signals_from_workflow_set` runs the single-workflow function once per member of a `WorkflowSet`, with the same vintages and frames, and returns a `SignalResultSet`. A `WorkflowSet` passed to `signals_from_workflow` itself raises `TypeError`.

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
from py_workflowsets import WorkflowSet
from py_signals.tidymodels import signals_from_workflow_set

formula = f"{TARGET} ~ " + " + ".join(DRIVERS)
ws = WorkflowSet.from_workflows([
    ("linear", workflow().add_formula(formula).add_model(linear_reg())),
    ("forest", workflow().add_formula(formula).add_model(rand_forest(trees=100).set_mode("regression"))),
])
rs = signals_from_workflow_set(ws, LAST24, frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False, horizons=(1, 3))
print(type(rs).__name__, list(rs.results))
print(rs.collect_metrics().round(3).to_string(index=False))

try:
    signals_from_workflow(ws, LAST24, frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET)
except TypeError as exc:
    print("\nTypeError:", str(exc)[:140])
```

```text
SignalResultSet ['linear', 'forest']
wflow_id group               metric  value  n  horizon
  linear   all            signal_ic -0.031 23        1
  linear   all convergence_hit_rate  0.565 23        1
  linear   all            signal_ic -0.086 21        3
  linear   all convergence_hit_rate  0.667 21        3
  forest   all            signal_ic -0.138 23        1
  forest   all convergence_hit_rate  0.565 23        1
  forest   all            signal_ic -0.087 21        3
  forest   all convergence_hit_rate  0.619 21        3

TypeError: signals_from_workflow takes one workflow, got a WorkflowSet of 2 workflows; use signals_from_workflow_set to run each workflow of a Workflow
```

## What the bridge builds underneath

```mermaid
flowchart LR
    R["your refits<br/>one per vintage"] --> D["dict: vintage to<br/>fit, predict, predictions"]
    D --> VF["vintaged_forecast_from_predictions"]
    VF --> AL["align()"]
    FW["forwards"] --> AL
    SE["settlements"] --> AL
    AL --> PN["DivergencePanel"]
```

`vintaged_forecast_from_predictions` is the function that turns per-vintage predictions into a `VintagedForecast`: a dict from vintage to `(fit frame, predict frame, predictions)`. Calling it directly is useful when the refits happen elsewhere. The block repeats the refit by hand, builds the object, and checks that aligning it reproduces the panel from the bridge.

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
import numpy as np
from py_signals import ForwardCurve, Settlements, align
from py_signals.tidymodels import signals_from_workflow, vintaged_forecast_from_predictions

per_vintage = {}
for v in LAST24:
    fit, pred = frames_for(v)
    model_fit = WF.fit(fit)
    per_vintage[v] = (fit, pred, model_fit.predict(pred)[".pred"].to_numpy())
vf = vintaged_forecast_from_predictions(per_vintage, product_type="spread")
print(type(vf).__name__)

panel = align(vf,
              ForwardCurve.from_dataframe(fwd[fwd.observation_date.isin(LAST24)], observation_date="observation_date",
                                          target_period="target_period", value_col="forward_value", product_type="spread"),
              Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value"))
bridge = signals_from_workflow(WF, LAST24, frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False).panel
a, b = panel.to_dataframe(), bridge.to_dataframe()
print("rows by hand / bridge:", len(a), len(b))
print("divergence identical:", np.allclose(a.sort_values(["observation_date", "target_period"]).divergence.to_numpy(),
                                           b.sort_values(["observation_date", "target_period"]).divergence.to_numpy()))
```

```text
VintagedForecast
rows by hand / bridge: 144 144
divergence identical: True
```

Other inputs the bridge accepts: `forward_columns` and `settlement_columns` rename the columns of your forward and settlement tables, `target_period_format="Q"` gives quarterly products, `group_col` carries a series key through `align()` for several hubs in one panel (it needs `assess=False`), and `vintaged_forecast_from_backtest` converts a `VintageCV` backtest into a `VintagedForecast`. Chapter 99 runs each of these.

## When to use the bridge, pros and cons

| Pros | Cons |
|---|---|
| The refit, the vintage stamp and the look-ahead check are done for you, per forecast date | You must write `frames_for` correctly; the check catches publication dates after the vintage, not a feature that is itself computed with later data |
| Any py-tidymodels workflow can be the fair-value model, including recipes | One refit per forecast date; use `fit_at` or fewer vintages when a model is slow |
| Same code path as the dashboard, so a Python run and a dashboard run can be compared | Fair values come from your model, so signal quality is the model's quality, not the method's |

## Summary

- `frames_for(vintage)` is the contract: fit on what was published, predict from what was issued, nothing later.
- `signals_from_workflow` returns a `SignalResult` (`panel`, `assessment`, `metrics`, `fits`).
- A leaky frame fails on its first bad vintage with `VintageIntegrityError`.
- `fit_at`, `horizons`, `assess`, `keep_fits` and `inference` change cost and detail, not the method.
- `signals_from_workflow_set` compares workflows on identical inputs.

## Exercises

1. Change `LAST24` to the last 12 vintages. Which metric becomes undefined or changes sign?
2. Drop one driver from the formula and rerun the first bridge call. How does `signal_ic` move?
3. In `leaky_frames`, shift the publication date by only one day. Is it still refused?
4. Use `horizons=(1, 2, 3, 4, 5)` and note how `n` changes with the horizon.

## Related chapters

Chapter 99 (the bridge in depth), Chapter 104 (the three-table path), Chapter 106 (evaluation), Chapter 108 (the dashboard Signals tab), Chapter 109 (checklist).
