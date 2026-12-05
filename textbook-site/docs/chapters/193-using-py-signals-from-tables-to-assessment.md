# Chapter 104: Using py_signals: three tables, one panel, one assessment

This tutorial walks the core `py_signals` loop on a small seeded market: build the three input tables, align them into a divergence panel, read what `align()` dropped, then assess one delivery month and write a report. It is a research tool; nothing here is investment advice, and the market is synthetic.

## Learning Objectives

- Describe the three tables `py_signals` needs and what each one is allowed to know
- Build a `DivergencePanel` with `align()` and read its `alignment_report`
- Trigger and read the three refusals: look-ahead, an over-strict vintage lag and an invalid divergence method
- Choose between the `simple`, `percentage` and `log` divergence
- Assess one target period with `assess_signal()` and read the fields of the result
- Produce a `SignalReport` and the daily-style evolution of a recommendation

Chapters 94 and 95 introduced the same objects with a longer synthetic market; Chapter 180 tours the whole API. This page is the hands-on version: every block is self-contained, so you can paste any one of them into a fresh session.

## The three tables

A signal compares two prices for the same future delivery month and asks which one the settlement later agrees with.

| Table | Class | Columns it needs | What it may know |
|---|---|---|---|
| Fair values | `VintagedForecast` | observation date, target period, value, data vintage | only data published on or before the observation date |
| Forwards | `ForwardCurve` | observation date, target period, value | the curve as seen on that date |
| Settlements | `Settlements` | settlement period, value | the final price of a period, known only after it ends |

The generator below makes all three. A latent "view" drifts slowly; the spot price follows the view with a lag; fair values see the view, forwards do not. Observations are weekly, delivery months run 0 to 6 months ahead, and fair values are published two days before the observation date.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
fair, fwd, settle = make_market()
for name, df in [("fair values", fair), ("forwards", fwd), ("settlements", settle)]:
    print(f"{name}: {df.shape}")
    print(df.head(3).to_string(index=False))
    print()
print("delivery months per observation date:", fwd.groupby("observation_date").size().iloc[0])
```

```text
fair values: (910, 4)
observation_date data_vintage target_period  fair_value
      2022-01-03   2022-01-01       2022-01   49.978615
      2022-01-03   2022-01-01       2022-02   50.322162
      2022-01-03   2022-01-01       2022-03   50.086282

forwards: (910, 3)
observation_date target_period  forward_value
      2022-01-03       2022-01       50.01440
      2022-01-03       2022-02       50.31152
      2022-01-03       2022-03       50.76577

settlements: (30, 2)
settlement_period  settlement_value
          2022-01         49.828237
          2022-02         48.997338
          2022-03         46.308046

delivery months per observation date: 7
```

## Build the panel with `align()`

Each table has a `from_dataframe` constructor that names its columns, so your own column names do not matter. `VintagedForecast` checks at construction that no data vintage is later than its observation date. `align()` joins the three on observation date and target period and computes the divergence.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
from py_signals import ForwardCurve, Settlements, VintagedForecast, align

fair, fwd, settle = make_market()
V = VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period",
                                    value_col="fair_value", data_vintage="data_vintage")
F = ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period",
                                value_col="forward_value")
S = Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value")

panel = align(V, F, S)
print(panel.summary())
print("columns:", panel.to_dataframe().columns.tolist())
print("n_rows:", panel.n_rows, "| horizons:", panel.horizons, "| date_range:", panel.date_range)
print("alignment_report:", panel.alignment_report)
```

```text
DivergencePanel Summary
============================================================
Rows: 910
Observation Date Range: 2022-01-03 to 2024-06-24
Unique Observation Dates: 130
Unique Target Periods: 36
Horizons: [0, 1, 2, 3, 4, 5, 6]

Divergence Statistics:
  Mean:  -3.1301
  Std:   3.1061
  Min:   -14.1256
  25%:   -4.7742
  50%:   -2.5068
  75%:   -0.8558
  Max:   3.8431

Settlement Coverage:
  Settled: 130 (14.3%)
  Pending: 780 (85.7%)
columns: ['observation_date', 'target_period', 'fundamental_value', 'data_vintage', 'forward_value', 'relative_horizon', 'settlement_value', 'divergence']
n_rows: 910 | horizons: [0, 1, 2, 3, 4, 5, 6] | date_range: (Timestamp('2022-01-03 00:00:00'), Timestamp('2024-06-24 00:00:00'))
alignment_report: {'fundamental_rows': 910, 'forward_rows': 910, 'panel_rows': 910, 'dropped_m0_forward_rows': 0, 'dropped_vintage_lag_rows': 0, 'cleared_premature_settlements': 691}
```

The settlement coverage line is the one to read first. A row counts as settled only when its target period has a settlement value; most rows of a live panel are pending, because their delivery month has not ended. `align()` also clears any settlement value that sits on a row observed before the month was over, so a settlements table that already holds a later value cannot leak the outcome into an earlier observation. The count of cleared rows is `cleared_premature_settlements` in the report.

## What `align()` refuses

Three mistakes are caught at the door. Each block below makes the mistake on purpose.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
from py_signals import ForwardCurve, Settlements, VintagedForecast, align

fair, fwd, settle = make_market()
kw_v = dict(observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage")
V = VintagedForecast.from_dataframe(fair, **kw_v)
F = ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period", value_col="forward_value")
S = Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value")

# 1. A vintage published after the observation date (look-ahead)
late = fair.copy()
late["data_vintage"] = late["observation_date"] + pd.Timedelta(days=1)
try:
    VintagedForecast.from_dataframe(late, **kw_v)
except Exception as exc:
    print("1.", type(exc).__name__, "-", str(exc).splitlines()[0])

# 2. A vintage lag stricter than the data allows (data is published 2 days ahead)
for lag in (2, 3):
    try:
        p = align(V, F, S, vintage_lag_days=lag)
        print(f"2. vintage_lag_days={lag}: {p.n_rows} rows kept")
    except Exception as exc:
        print(f"2. vintage_lag_days={lag}:", type(exc).__name__, "-", str(exc).splitlines()[0])

# 3. A divergence method that does not exist
try:
    align(V, F, S, compute_divergence="percent")
except Exception as exc:
    print("3.", type(exc).__name__, "-", str(exc).splitlines()[0])
```

```text
1. VintageIntegrityError - Look-ahead bias detected in VintagedForecast (data_vintage): 910 violation(s). First offenders:
2. vintage_lag_days=2: 910 rows kept
2. vintage_lag_days=3: AlignmentError - No rows remain after vintage_lag_days=3 filter. All aligned rows had data_vintage more recent than the conservative cutoff (observation_date - lag).
3. ConfigurationError - Invalid compute_divergence method 'percent'. Must be one of ['log', 'percentage', 'simple'] or False. (parameter: compute_divergence)
```

`vintage_lag_days` keeps a row only when `data_vintage <= observation_date - vintage_lag_days`. It is a way to ask "what if this data reached me a few days later than the file says", and it never rewrites the stored vintage. When it removes every row you get an `AlignmentError` instead of an empty panel.

## Divergence: simple, percentage or log

`compute_divergence` takes `"simple"` (fair value minus forward), `"percentage"`, `"log"` or `False` (leave the column empty). Spreads and margins can cross zero, so for those product types `align()` switches percentage and log back to simple and warns; the next block shows the three methods on an outright price and then the switch on a spread.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
import warnings
from py_signals import ForwardCurve, Settlements, VintagedForecast, align

fair, fwd, settle = make_market()
V = VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage")
F = ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period", value_col="forward_value")
S = Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value")

rows = {}
for method in ("simple", "percentage", "log"):
    d = align(V, F, S, compute_divergence=method).to_dataframe()
    rows[method] = d["divergence"].describe()[["mean", "std", "min", "max"]]
print(pd.DataFrame(rows).round(4).to_string())

first = align(V, F, S, compute_divergence="simple").to_dataframe().iloc[0]
print("\nfirst row: fair", round(first.fundamental_value, 3), "forward", round(first.forward_value, 3), "divergence", round(first.divergence, 3))

Vs = VintagedForecast.from_dataframe(fair, product_type="spread", **dict(observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    align(Vs, F, S, compute_divergence="log")
print("\nspread + log ->", [str(w.message)[:110] for w in caught])
```

```text
       simple  percentage     log
mean  -3.1301    -11.8223 -0.1382
std    3.1061     12.5287  0.1672
min  -14.1256    -67.6870 -1.1297
max    3.8431     18.3336  0.1683

first row: fair 49.979 forward 50.014 divergence -0.036

spread + log -> ["compute_divergence='log' is ill-defined for product_type='spread' products (forward value can cross zero). Aut"]
```

## Assess one delivery month

![Left: fair value and forward for delivery month 2024-03 against observation date, from September 2023 to March 2024, with the settlement as a dashed horizontal line near 14.9. Right: the divergence (fair minus forward) at each weekly observation, positive in blue and negative in red.](../images/ch193_cohort_fair_vs_forward.png)

*One cohort (delivery month 2024-03) from the seeded weekly market of this chapter (seed 7): the two prices and their gap through time.*

`assess_signal(panel, target_period, as_of=...)` looks at one target period as it appeared on one observation date. `as_of` must be an observation date that exists for that target; leaving it out uses the latest one. The block lists the observation dates that exist for 2024-03, picks one, and prints the result.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
from py_signals import ForwardCurve, Settlements, VintagedForecast, align, assess_signal

fair, fwd, settle = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value"))

dates = sorted(panel.to_dataframe().query("target_period == '2024-03'").observation_date.unique())
print("observation dates for 2024-03:", len(dates), "from", pd.Timestamp(dates[0]).date(), "to", pd.Timestamp(dates[-1]).date())

as_of = dates[-8]
result = assess_signal(panel, "2024-03", as_of=as_of)
print(result)
print({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in result.to_dict().items()})
print("key_factors:", result.key_factors)
print("warnings:", result.warnings)

try:
    assess_signal(panel, "2024-03", as_of="2024-01-02")
except Exception as exc:
    print("\nas_of not an observation date ->", type(exc).__name__, "-", str(exc).splitlines()[0][:120])
```

```text
observation dates for 2024-03: 30 from 2023-09-04 to 2024-03-25
AssessmentResult(2024-03 M+1 no_trade/low conv_prob=0.33)
{'observation_date': Timestamp('2024-02-05 00:00:00'), 'target_period': '2024-03', 'horizon': 1, 'current_divergence': -1.4702, 'recommendation': 'no_trade', 'confidence': 'low', 'direction': 'short', 'strength': 'none', 'percentile': 55.9633, 'z_score': 0.3147, 'convergence_probability': 0.3333, 'expected_return': 0.0135, 'risk_reward_ratio': 0.7287, 'statistical_significance': 0.0, 'economic_significance': 0.2277, 'regime_break_detected': True, 'relative_threshold': 0.5, 'absolute_threshold': 0.5, 'pooling': 'pooled', 'calibration_ece': 0.0133, 'convergence_posterior_mean': 0.3333, 'convergence_ci_lower': 0.194, 'convergence_ci_upper': 0.487}
key_factors: ['Pooling: fully pooled Beta (cohorts treated as i.i.d.)']
warnings: ['Very close to settlement - limited time for convergence', 'Recent structural break (CUSUM) detected in divergence series — pre-break history is less reliable; confidence downgraded.']

as_of not an observation date -> ValueError - No observation found for date=2024-01-02 00:00:00, target_period=2024-03. Available observation dates for this target: [
```

Read the result in this order. `direction` and `strength` come from the divergence's z-score against its history: by default `strong` needs a z-score of at least 2.5 and `moderate` at least 1.5 (`strong_signal_threshold`, `moderate_signal_threshold` on `SignalAssessor`). `convergence_probability` is a Beta-Binomial estimate over cohorts that have already settled. A cohort counts as converged when `|divergence at settlement| <= relative_threshold * |divergence at entry|`, with `relative_threshold` defaulting to 0.5, so a larger threshold is a looser test. `confidence` reflects how much history supports the estimate and is lowered one level when a recent CUSUM structural break is found in the divergence series (`regime_break_detected`). `expected_return` and `risk_reward_ratio` are illustrative: they use a heuristic capture rate, not a measured one. `warnings` lists anything that weakens the call. Chapter 98 covers the Beta-Binomial update.

`relative_threshold`, `pooling` and `regime_aware` change the probability or the confidence. The next block compares them on the same date.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
from py_signals import ForwardCurve, Settlements, VintagedForecast, align, assess_signal

fair, fwd, settle = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value"))
dates = sorted(panel.to_dataframe().query("target_period == '2024-03'").observation_date.unique())
as_of = dates[-8]

rows = []
for label, kw in [("default", {}), ("relative_threshold=0.25", dict(relative_threshold=0.25)),
                  ("relative_threshold=0.75", dict(relative_threshold=0.75)),
                  ("pooling=hierarchical", dict(pooling="hierarchical")),
                  ("regime_aware=False", dict(regime_aware=False))]:
    r = assess_signal(panel, "2024-03", as_of=as_of, **kw).to_dict()
    rows.append(dict(setting=label, recommendation=r["recommendation"], confidence=r["confidence"],
                     conv_prob=round(r["convergence_probability"], 3),
                     ci=f'[{r["convergence_ci_lower"]:.2f}, {r["convergence_ci_upper"]:.2f}]',
                     regime_break=r["regime_break_detected"]))
print(pd.DataFrame(rows).to_string(index=False))
```

```text
                setting recommendation confidence  conv_prob           ci  regime_break
                default       no_trade        low      0.333 [0.19, 0.49]          True
relative_threshold=0.25       no_trade        low      0.185 [0.08, 0.32]          True
relative_threshold=0.75       no_trade        low      0.481 [0.33, 0.64]          True
   pooling=hierarchical       no_trade        low      0.320 [0.01, 0.84]          True
     regime_aware=False       no_trade        low      0.333 [0.19, 0.49]         False
```

## A report and the evolution of a recommendation

`create_signal_report(panel)` runs the validation battery, the convergence analysis and the timing search, and returns a `SignalReport` with an `overall_verdict` and plain-language `key_findings`. `assess_signal_evolution` repeats the assessment of one target period along the calendar, so you can see when the recommendation changed.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
from py_signals.assessment import assess_signal_evolution, create_signal_report

fair, fwd, settle = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value"))

report = create_signal_report(panel)
print("verdict:", report.overall_verdict)
for line in report.key_findings:
    print(" -", line)

evo = assess_signal_evolution(panel, "2024-03", start_date="2023-12-01", end_date="2024-03-25", freq="W-MON")
print()
print(evo.round(3).to_string(index=False))
```

```text
verdict: NO_SIGNAL
 - Panel contains 910 observations across 36 target periods
 - Signal recommendation: NO TRADE (confidence: low)
 - Statistical validation: 0/4 tests passed (invalid)
 - Mean compression rate: 0.183 across 30 cohorts
 - Directional consistency: 60.9%
 - Optimal entry horizon: M+6 (Sharpe: 0.51, hit rate: 73.3%)

observation_date recommendation direction confidence  current_divergence  convergence_probability strength
      2023-12-04      weak_long      long        low               0.793                    0.435     weak
      2023-12-11       no_trade     short        low              -1.005                    0.435     none
      2023-12-18       no_trade     short        low              -0.859                    0.435     none
      2023-12-25           long      long        low               2.448                    0.391 moderate
      2024-01-01      weak_long      long        low               0.813                    0.400     weak
      2024-01-08      weak_long      long        low               0.540                    0.360     weak
      2024-01-15      weak_long      long        low               0.827                    0.360     weak
      2024-01-22       no_trade     short        low              -0.839                    0.360     none
      2024-01-29       no_trade     short        low              -0.931                    0.400     none
      2024-02-05       no_trade     short        low              -1.470                    0.333     none
      2024-02-12       no_trade     short        low              -2.387                    0.296     none
      2024-02-19       no_trade     short        low              -2.661                    0.296     none
      2024-02-26       no_trade     short        low              -3.972                    0.296     none
      2024-03-04       no_trade     short        low              -3.366                    0.034     none
      2024-03-11       no_trade     short        low              -4.930                    0.034     none
      2024-03-18       no_trade     short        low              -6.383                    0.034     weak
      2024-03-25       no_trade     short        low              -4.776                    0.034     none
```

Two things stand out in the evolution table. The recommendation moves with the sign and size of the divergence: it is `long` only on 2023-12-25, when the z-score reaches the moderate band, and `no_trade` when the strength is `none`, even where the direction column says `short`. The convergence probability, by contrast, barely moves from week to week and steps down at 2024-03-04, because it only changes when another cohort settles. The report's verdict is `NO_SIGNAL` and 0 of 4 validation tests pass on this market, even though the fair values were built from the latent view; Chapter 106 shows how to measure that more carefully with signal IC and its inference columns.

## Slicing and saving a panel

A panel is immutable: every method that narrows it returns a new one. `as_of(date)` keeps only rows observed on or before a date (the point-in-time view, used in Chapter 95), `at_horizon(h)` keeps one horizon, `at_target(period)` keeps one delivery month, and `to_csv` / `from_csv` round-trip it.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

def make_market(seed=7, k=3.0):
    """Seeded synthetic market: fair values see a latent view, forwards do not."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2022-01-03", "2024-06-28")[::5]          # one observation per week
    months = pd.period_range("2022-01", "2025-01", freq="M")
    view = np.zeros(len(obs)); spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        view[i] = 0.9 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.3 * view[i - 1] + rng.normal(0, 0.6)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd.append(dict(observation_date=d, target_period=str(p), forward_value=spot[i] + 0.3 * h + rng.normal(0, 0.3)))
                fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=str(p), fair_value=spot[i] + k * view[i] + rng.normal(0, 0.4)))
    settle = []
    for p in months:
        m = obs[obs.to_period("M") == p]
        if len(m) and p <= pd.Period("2024-06", "M"):
            settle.append(dict(settlement_period=str(p), settlement_value=spot[obs.get_loc(m[-1])] + rng.normal(0, 0.2)))
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)
import tempfile, os
from py_signals import DivergencePanel, ForwardCurve, Settlements, VintagedForecast, align

fair, fwd, settle = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value"))

print("full panel     :", panel.n_rows)
print("as_of 2023-06-30:", panel.as_of("2023-06-30").n_rows)
print("at_horizon(1)  :", panel.at_horizon(1).n_rows)
print("at_target 2024-03:", panel.at_target("2024-03").n_rows)
print("original unchanged:", panel.n_rows)

path = os.path.join(tempfile.mkdtemp(), "panel.csv")
panel.to_csv(path)
back = DivergencePanel.from_csv(path)
same = np.allclose(back.to_dataframe()["divergence"], panel.to_dataframe()["divergence"])
print("csv round trip rows:", back.n_rows, "| divergence identical:", same)
```

```text
full panel     : 910
as_of 2023-06-30: 546
at_horizon(1)  : 130
at_target 2024-03: 30
original unchanged: 910
csv round trip rows: 910 | divergence identical: True
```

## When to use this path, and when not to

| Use the three-table path when | Use the workflow bridge (Chapter 105) when |
|---|---|
| Fair values already exist as a table from a model run outside Python | You want py_signals to refit a model at each date from point-in-time data |
| You need full control of the vintage column | You want the refit, the vintage stamp and the assessment in one call |

Pros: no model coupling, fast, every step inspectable. Cons: the vintage column is your promise, not something `py_signals` can verify; if the fair values were produced with later data and stamped with an earlier vintage, the panel looks clean and is not.

## Summary

- Three tables in, one `DivergencePanel` out; `alignment_report` says what `align()` dropped or cleared.
- Look-ahead, an over-strict `vintage_lag_days` and a bad divergence method are refused, not silently handled.
- `assess_signal` needs an `as_of` that is a real observation date for the target; defaults are the latest.
- `relative_threshold`, `pooling` and `regime_aware` change the convergence probability, so state them when you report one.
- Slicing returns new panels; `to_csv` / `from_csv` round-trips.

## Exercises

1. Re-run the first fence with `seed=11` and `k=0.0` (fair values then carry no information). What happens to the verdict in the report fence?
2. Change the vintage in the look-ahead block to `observation_date` (same day). Does `VintagedForecast` accept it? Which comparison does the error message report?
3. Pick another target month and list its observation dates before choosing `as_of`.

## Related chapters

Chapters 94 and 95 (concepts, timing), Chapter 98 (Bayesian convergence), Chapter 180 (API tour), Chapter 105 (workflow bridge), Chapter 106 (evaluation), Chapter 107 (EDA).
