# Chapter 99: Signals from a workflow

Chapters 94 to 98 took the fair values as given. Someone handed you a table and you compared it with the forward curve. This chapter builds that table yourself, from a model you fit, and then asks whether the gap between the model and the market tended to close.

The hard part is timing. A fair value for July 2019 is only usable in a backtest if the model that produced it saw nothing published after the day you say it was made. The bridge in `py_signals.tidymodels` refits your workflow at every forecast date on only what was public by then, and it refuses to continue if any input comes from later.

If you act on the result, here's the short version. Each forecast date gets its own refit, and each fair value carries the date its newest input was published. Then 2 numbers say whether the forward moved toward the model: a rank correlation (`signal_ic`) and a hit rate (`convergence_hit_rate`). Each target month counts once, even on a weekly panel. Read the long horizons with care, because the forward curve's own carry falls away by delivery and flatters them.

If you build the model, the rest of the chapter goes through the arguments of `signals_from_workflow`, the point-in-time frame contract, the look-ahead refusal, both metrics written as formulas, and the options that skip refits or the assessment.

## Learning Objectives

- Write a `frames_for` function that returns point-in-time fit and predict frames with a `publication_date` column
- Run `signals_from_workflow` and read the `SignalResult` fields `panel`, `assessment` and `metrics`
- Explain how `vintaged_forecast_from_predictions` sets `data_vintage` and why a frame published after its forecast date raises `VintageIntegrityError`
- Compute `signal_ic` and `convergence_hit_rate` at several horizons and read them against the carry in the forward curve
- Use `fit_at`, `restrict_forwards` and `assess=False`, and say what each changes
- Score weekly panels, where a target month has many rows at one horizon, and score several horizons in one call

## The shared scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. They aren't market prices, and nothing in them is a finding about coal.

The scenario is thermal coal in USD per tonne. `drivers` holds 84 monthly rows with `stocks`, `demand` and a monthly `price`, and each row has a `publication_date` that's 15 days after month end. `fwd_df` holds weekly forward prices for target months M+0 to M+6, `fair_df` holds a house fair value for the same keys (chapters 100 and 101 use it), and `settle_df` holds the 78 monthly settlements. This chapter fits a workflow on `drivers`.

The library behind Part X is `py_signals`, the same package chapters 94 to 98 use. The bridge module `py_signals.tidymodels` is the part that connects it to py-tidymodels.

```python
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def make_coal_market(seed=76):
    """Synthetic thermal coal in USD/t: monthly drivers, weekly forwards and fair values."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2018-01-01", "2024-12-01", freq="MS")
    stocks, demand = np.zeros(len(months)), np.zeros(len(months))
    for i in range(1, len(months)):
        stocks[i] = 0.8 * stocks[i - 1] + rng.normal(0, 1.0)
        demand[i] = 0.6 * demand[i - 1] + rng.normal(0, 1.0)
    price = 110 - 6 * stocks + 4 * demand + rng.normal(0, 2.0, len(months))
    drivers = pd.DataFrame({"date": months, "stocks": stocks, "demand": demand, "price": price})
    drivers["publication_date"] = drivers["date"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=15)

    tilt, fwd_rows, fair_rows = 0.0, [], []
    for d in pd.date_range("2019-01-04", "2024-06-28", freq="W-FRI"):
        tilt = 0.9 * tilt + rng.normal(0, 1.0)  # sentiment the fundamentals do not share
        bias = 5.0 if d >= pd.Timestamp("2023-01-01") else 0.0  # the model drifts in 2023
        for h in range(7):
            m = d.to_period("M") + h
            p = float(price[months.get_loc(m.to_timestamp())])
            key = {"observation_date": d, "target_period": str(m)}
            fwd_rows.append({**key, "forward_value": p + 0.8 * h + tilt * h / 2 + rng.normal(0, 1.0)})
            fair_rows.append({**key, "fair_value": p + bias + rng.normal(0, 3.0 + 1.5 * h),
                              "data_vintage": d - pd.Timedelta(days=3)})
    settled = drivers["date"] <= "2024-06-01"
    settle_df = pd.DataFrame({"settlement_period": drivers["date"].dt.strftime("%Y-%m"),
                              "settlement_value": price})[settled].reset_index(drop=True)
    return drivers, pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), settle_df


drivers, fair_df, fwd_df, settle_df = make_coal_market()
print(len(drivers), len(fair_df), len(fwd_df), len(settle_df))
```

```text
84 2009 2009 78
```

## What the bridge does

A workflow predicts. A signal needs a prediction made on a specific day, from data public on that day, set against a market price from the same day. The bridge turns the first into the second.

For each forecast date `v` in a list of vintages, `signals_from_workflow` does 6 things in order:

1. Calls your `frames_for(v)` to get a fit frame and a predict frame.
2. Refits the workflow on `fit_frame[[outcome] + predictors]`.
3. Predicts the predict frame, one prediction per target month.
4. Stamps each prediction with a `data_vintage`: the newest `publication_date` in either frame.
5. Checks that no `publication_date` is later than `v`.
6. Lines the fair values up with the forward curve and settlements, assesses the latest signal, and scores the panel.

```mermaid
flowchart TD
    V["vintage v"] --> FF["frames_for(v)"]
    FF --> FIT["refit workflow on fit frame"]
    FIT --> PR["predict the predict frame"]
    PR --> ST["stamp data_vintage"]
    ST --> G{"publication_date <= v?"}
    G -- "no" --> X["refuse: look-ahead"]
    G -- "yes" --> AL["align with forwards and settlements"]
    AL --> OUT["assess and score"]
```

The return value is a `SignalResult` with 3 fields: `panel` (a `DivergencePanel`), `assessment` (an `AssessmentResult`, or `None`) and `metrics` (a small table).

> **Coming from R?** There's no R package that does this. The closest is a `tune`-style refit loop over time slices plus custom `yardstick` metrics. What the bridge adds is the publication-date check and the signal scoring.

## Point-in-time frames

In plain terms: on 5 July 2019 the June data wasn't out yet. It came out on 15 July. A model run on 5 July can use data up to May, and the fair value has to say so.

`frames_for(v)` is the one function you write. It returns 2 frames. The fit frame is every historical row published by `v`. The predict frame has one row per target month, a `date` column holding the first day of that month, and the predictor values the model will use. Both frames need a `publication_date` column, and the predict frame's value is the publication date of the data its predictors came from.

The model here is deliberately plain: price on stocks and demand, fitted with `linear_reg`. The predict frame holds the last published `stocks` and `demand` for every target month, so the fair value is the same for every horizon on a given date. That's a persistence design. It makes the first-run result easy to read, and a later example shrinks the predictors toward zero instead.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-02"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-02

from py_parsnip import linear_reg
from py_workflows import workflow
from py_signals import DivergencePanel, ForwardCurve, Settlements, VintagedForecast, align
from py_signals.exceptions import VintageIntegrityError
from py_signals.tidymodels import (convergence_hit_rate, signal_ic, signals_from_workflow,
                                   vintaged_forecast_from_predictions)
from py_yardstick import get_metric_direction

# first Friday of each month, from the seventh month on so the fit frame has rows
vintages = list(fwd_df.groupby(fwd_df.observation_date.dt.to_period("M")).observation_date.min())[6:]


def frames_for(v):
    fit = drivers[drivers.publication_date <= v]          # only what was public on v
    last = fit.iloc[-1]                                   # latest published month
    m0 = v.to_period("M").to_timestamp()
    pred = pd.DataFrame({"date": [m0 + pd.DateOffset(months=h) for h in range(7)],
                         "stocks": last.stocks, "demand": last.demand,
                         "publication_date": last.publication_date})
    return fit, pred


fit, pred = frames_for(vintages[0])
print(len(vintages), vintages[0].date(), vintages[-1].date())
print(len(fit), fit.publication_date.max().date(), len(pred))
print(pred.head(3).round(3).to_string())
```

```text
60 2019-07-05 2024-06-07
17 2019-06-15 7
        date  stocks  demand publication_date
0 2019-07-01   1.481   1.833       2019-06-15
1 2019-08-01   1.481   1.833       2019-06-15
2 2019-09-01   1.481   1.833       2019-06-15
```

There are 60 vintages, from 5 July 2019 to 7 June 2024. On the first one the fit frame has 17 months, the newest published on 15 June 2019, and the predict frame has 7 rows for July 2019 to January 2020.

> **Note:** `frames_for` must return `publication_date` in both frames. The bridge reads the column by that name. It reads `date` in the predict frame and `.pred` in the model output the same way. If your columns have other names, pass `date_col` and `pub_col` to `signals_from_workflow`, which hands them to `vintaged_forecast_from_predictions`.

## A first run

In plain terms: this is the whole backtest in 1 call. You get back a panel of fair values against forwards, a verdict on the latest date, and 2 summary numbers.

`predictors` and `outcome` name the columns the bridge passes to the workflow. Pass `product_type="outright"` for a single-leg price like coal. The default is `"spread"`, which tells the alignment step that the series can cross zero and steers percentage and log divergence away.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-03"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-03

wf = workflow().add_formula("price ~ stocks + demand").add_model(linear_reg())
res = signals_from_workflow(wf, vintages, frames_for, fwd_df, settle_df,
                            predictors=["stocks", "demand"], outcome="price",
                            product_type="outright")
print(type(res).__name__)
print(res.metrics)
print(res.assessment)
df = res.panel.to_dataframe()
print(df.shape, df.observation_date.nunique())
print(df.head(3).round(3).to_string())
```

```text
SignalResult
  group                metric     value   n  horizon
0   all             signal_ic  0.047341  59        1
1   all  convergence_hit_rate  0.474576  59        1
AssessmentResult(2024-07 M+1 no_trade/low conv_prob=0.21)
(420, 8) 60
  observation_date target_period  fundamental_value data_vintage  forward_value  relative_horizon  settlement_value  divergence
0       2019-07-05       2019-07             109.43   2019-06-15        113.025                 0            113.25      -3.595
1       2019-07-05       2019-08             109.43   2019-06-15        124.754                 1               NaN     -15.323
2       2019-07-05       2019-09             109.43   2019-06-15        127.416                 2               NaN     -17.986
```

The call refit 60 times and returned a panel with 420 rows: 60 dates times 7 target months. Look at the first 3 rows. Every target month has the same fair value of 109.43, because the predict frame is the same for every horizon. The `data_vintage` is 15 June 2019: that's the `publication_date` of the newest row either frame held, even though the forecast date is 5 July.

The `divergence` column is the fair value minus the forward. At M+1 on that first date it's -15.3 USD/t, so the model thought coal was cheap relative to the forward. Chapter 94 covers how the panel is built and what the other columns mean.

The `metrics` table scores horizon 1 unless you pass `horizons`, as the options section does. Its `group` column reads `all` because this panel has no group column; a panel with one gets a row per group. A signal IC of 0.047 and a hit rate of 0.475 over 59 pairs say that, at 1 month out, the forward moved toward this model's fair value about as often as it moved away.

The `assessment` is chapter 95's `assess_signal` run on the latest date: 2024-07 at M+1, `no_trade`, `low` confidence, a convergence probability of 0.21. Those labels describe the gap between a model and a market. They aren't advice to do anything.

## Look-ahead is refused

In plain terms: if a model used data that wasn't public yet, the backtest would look better than anything you could have run. The bridge checks every frame and stops.

`vintaged_forecast_from_predictions` is the function that builds the fair values, and `signals_from_workflow` calls it. It compares the newest `publication_date` in each frame with the forecast date. If the fit or predict frame holds anything later, it raises `VintageIntegrityError`. The exception carries a `violations` list.

The classic way to trigger it is to filter the history on the calendar month instead of the publication date. July 2019 data exists on 5 July in a calendar sense, but it wasn't published until 15 August.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-04"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-04

def leaky_frames(v):
    fit = drivers[drivers.date <= v]                      # calendar date, not publication date
    last = fit.iloc[-1]
    m0 = v.to_period("M").to_timestamp()
    pred = pd.DataFrame({"date": [m0 + pd.DateOffset(months=h) for h in range(7)],
                         "stocks": last.stocks, "demand": last.demand,
                         "publication_date": last.publication_date})
    return fit, pred


try:
    signals_from_workflow(wf, vintages, leaky_frames, fwd_df, settle_df,
                          predictors=["stocks", "demand"], outcome="price",
                          product_type="outright")
except VintageIntegrityError as e:
    print(type(e).__name__, e)
    print(e.violations[0])
```

```text
VintageIntegrityError Look-ahead: fit frame column 'publication_date' has rows published 2019-08-15, after forecast date 2019-07-05 (1 violation detected)
{'forecast_date': Timestamp('2019-07-05 00:00:00'), 'column': 'publication_date', 'frame': 'fit', 'published': Timestamp('2019-08-15 00:00:00')}
```

The very first vintage trips it. The check runs on each vintage's frames before that vintage is refit, so the error comes before any model is fit and you don't pay for the loop first. The violation names the forecast date, the column, which frame it came from and the later publication date.

A missing publication date is refused for a different reason. If `publication_date` holds `NaT`, or the frame is empty, the library can't show that the rows were public, so it raises the same error with an "Unknown publication date" message. You can call `vintaged_forecast_from_predictions` directly with a dict that maps each forecast date to `(fit_frame, predict_frame, predictions)`.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-05"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-05

fp, pp = frames_for(vintages[0])
try:
    vintaged_forecast_from_predictions(
        {vintages[0]: (fp, pp.assign(publication_date=pd.NaT), np.zeros(7))},
        product_type="outright")
except VintageIntegrityError as e:
    print(e)

vf = vintaged_forecast_from_predictions(
    {vintages[0]: (fp, pp, np.arange(7.0) + 100)}, product_type="outright")
print(vf.to_dataframe().head(3).to_string())
```

```text
Unknown publication date: predict frame column 'publication_date' has 7 missing value(s) (or no rows) for forecast date 2019-07-05; point-in-time use cannot be verified (1 violation detected)
  observation_date target_period  value data_vintage
0       2019-07-05       2019-07  100.0   2019-06-15
1       2019-07-05       2019-08  101.0   2019-06-15
2       2019-07-05       2019-09  102.0   2019-06-15
```

The second call shows the contract on a toy input: 7 predictions in, 7 rows out, one per `date` in the predict frame, each labelled with its `target_period` as `YYYY-MM`. A prediction count that differs from the predict frame's row count raises a plain `ValueError`.

> **Warning:** The check trusts the `publication_date` column you supply. It can prove that a column's dates are early enough. It can't prove the column is right. If your `frames_for` stamps every row with an early date by mistake, the bridge accepts it. Build `publication_date` from the source's release calendar. Deriving it from the observation month stamps rows too early.

Chapter 52 uses `VintageCV` for the same purpose in model backtests, and chapter 95 shows `VintageIntegrityError` firing when a `VintagedForecast` is constructed.

## Scoring by horizon

In plain terms: did the forward move toward the model's fair value after the gap opened, and did it do that more often than a coin flip?

Write the divergence at entry as the fair value minus the forward, for target month $\tau$ observed $h$ months ahead:

$$d_{\tau,h} = F_{\tau,h} - P_{\tau,h}$$

and the later move as the forward at delivery minus the forward at entry:

$$m_{\tau,h} = P_{\tau,0} - P_{\tau,h}$$

If the market converges on the model, $m$ has the sign of $d$. The two metrics read that in 2 ways.

- `signal_ic(panel, h)` is the Spearman rank correlation of $d_{\tau,h}$ with $m_{\tau,h}$ across target months. Positive means forwards moved toward the fair value. The `n` column is the number of target months used. If $d$ or $m$ is constant it returns NaN, and `n` still counts the target months that were scored, so a NaN with a positive `n` means the correlation is undefined rather than that data is missing. Both functions return one row per group, with columns `group`, `metric`, `value`, `n` and `horizon`. A panel without a `group` column is one group, `all`, and `pooled=True` adds a `(pooled)` row that scores every group's target months together.
- `convergence_hit_rate(panel, h)` is the share of target months where $\operatorname{sign}(d)=\operatorname{sign}(m)$. Rows where either is exactly 0 or undefined are dropped.

Neither function takes a vintage list. They read the panel, so you can call them at any horizon from 1 to 6, not only the horizon 1 that `res.metrics` reports.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-06"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-06

def score_by_horizon(panel, horizons=range(1, 7)):
    rows = []
    for h in horizons:
        ic, hit = signal_ic(panel, h).iloc[0], convergence_hit_rate(panel, h).iloc[0]
        rows.append({"h": h, "ic": round(ic.value, 3), "n_ic": int(ic.n),
                     "hit": round(hit.value, 3), "n_hit": int(hit.n),
                     "hit_se": round(float(np.sqrt(0.25 / hit.n)), 3)})
    return pd.DataFrame(rows)


print(score_by_horizon(res.panel).to_string(index=False))
```

```text
 h    ic  n_ic   hit  n_hit  hit_se
 1 0.047    59 0.475     59   0.065
 2 0.160    58 0.552     58   0.066
 3 0.149    57 0.544     57   0.066
 4 0.381    56 0.554     56   0.067
 5 0.476    55 0.709     55   0.067
 6 0.595    54 0.778     54   0.068
```

The rank correlation climbs from 0.05 at 1 month to 0.60 at 6, and the hit rate from 0.47 to 0.78. The `hit_se` column is the binomial standard error of a hit rate under a fair coin, $\sqrt{0.25/n}$. At h=1 the 0.475 sits well inside 1 standard error of 0.5. At h=6 the 0.778 is more than 4 standard errors above it.

That looks like a signal that works better the further out you go. Read it against the generator first. The forward carries a premium of 0.8 USD/t per month of horizon, plus a market sentiment term that's proportional to horizon. Both are zero at delivery. So at long horizons a large part of $m$ is the forward's own premium decaying, and any fair value that sits below the forward gets credit for a move it didn't predict. The mean divergence by horizon shows it.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-07"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-07

by_h = res.panel.to_dataframe().groupby("relative_horizon").divergence.mean().round(2)
print(by_h.to_string())
```

```text
relative_horizon
0   -0.01
1   -0.86
2   -1.62
3   -2.35
4   -3.01
5   -3.71
6   -4.70
```

![Line chart of mean divergence in USD per tonne against relative horizon from 6 to 0, with error bars of one naive standard error, following a dashed line of the generator's forward premium of 0.8 per month.](../images/ch76_mean_divergence_by_horizon.png)

Figure: the mean gap by horizon against the premium built into the generator. The mean follows the premium line, which is why the long-horizon scores above say little about the model. The error bars are naive standard errors, because rows at neighbouring dates overlap.

The average gap falls from about 0 at M+0 to -4.7 at M+6. A fair value that doesn't depend on horizon will show a negative gap that deepens with horizon, and a forward that falls back toward spot will appear to converge on it. Chapter 95 makes the same point about timing. Chapter 101 removes the carry with `carry_adjusted_divergence` before it asks again.

To see how much the design matters, rebuild the fair value so it decays. Each target month gets the last published predictors shrunk by the month count since that publication: `stocks` by $0.8^k$ and `demand` by $0.6^k$, which are the AR(1) coefficients the generator used. Everything else stays the same.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-08"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-08

def frames_decay(v):
    fit, pred = frames_for(v)
    last = fit.iloc[-1]
    k = np.array([(d.year - last.date.year) * 12 + d.month - last.date.month for d in pred.date])
    return fit, pred.assign(stocks=last.stocks * 0.8 ** k, demand=last.demand * 0.6 ** k)


dec = signals_from_workflow(wf, vintages, frames_decay, fwd_df, settle_df,
                            predictors=["stocks", "demand"], outcome="price",
                            product_type="outright")
print(dec.assessment)
print(score_by_horizon(dec.panel).to_string(index=False))
```

```text
AssessmentResult(2024-07 M+1 no_trade/low conv_prob=0.23)
 h    ic  n_ic   hit  n_hit  hit_se
 1 0.024    59 0.475     59   0.065
 2 0.145    58 0.500     58   0.066
 3 0.141    57 0.509     57   0.066
 4 0.399    56 0.625     56   0.067
 5 0.539    55 0.636     55   0.067
 6 0.684    54 0.759     54   0.068
```

![Two panels against horizon in months. Left: signal_ic rising from about 0.05 at 1 month to 0.6 at 6 for constant predictors, and to 0.68 for decaying predictors. Right: convergence_hit_rate rising from 0.475 to about 0.78, with a shaded band of one standard error around 0.5.](../images/ch76_ic_hit_by_horizon.png)

Figure: the two score tables as curves. Both designs rise with horizon, and the constant-predictor hit rates at 1 to 4 months, and the decaying-predictor rates at 1 to 3, sit inside one standard error of a coin toss.

The decaying design is the better model of the generator, and it moves the long-horizon IC from 0.595 to 0.684 while the hit rate dips from 0.778 to 0.759. At h=1 the two designs differ by 0.02 in IC and the hit rate is the same. That's the size of difference you can expect from a model change, and it's smaller than the standard error of either estimate. With 54 to 59 target months, a change this size isn't something to build a story on.

> **Note:** A high IC is a statement about prediction. It says the rank of the gap lined up with the rank of the later move. It doesn't say that stocks or demand moved the price. Chapter 119 draws that line for models in general, and it applies here without change.

## One row per target and horizon

In plain terms: a weekly forward curve shows the same target month on 4 or 5 dates at each horizon. The scoring functions have to pick one of them.

The bridge's refit loop uses monthly vintages here, so the panel has exactly 1 row per target and horizon. `fwd_df` is weekly, though, and chapters 100 and 101 line it up with `fair_df` directly. That panel has about 4 observation dates per target month at each horizon.

`signal_ic` and `convergence_hit_rate` use one pair per target month. The entry is the target's earliest observation at the scored horizon, the first date you could have acted. The exit is its latest observation at M+0, the one nearest settlement. With monthly vintages that's the single row there is. Build the weekly panel and see.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-09"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-09

fund = VintagedForecast.from_dataframe(fair_df, observation_date="observation_date",
    target_period="target_period", value_col="fair_value", data_vintage="data_vintage")
fwd = ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date",
    target_period="target_period", value_col="forward_value")
st = Settlements.from_dataframe(settle_df, settlement_period="settlement_period",
    value_col="settlement_value")
weekly = align(fund, fwd, st)
wdf = weekly.to_dataframe()
print(len(wdf), wdf.target_period.nunique(), wdf.observation_date.nunique())
print(wdf[wdf.relative_horizon == 1].groupby("target_period").size().value_counts().to_dict())
print(signal_ic(weekly, 1).to_string(index=False))
print(convergence_hit_rate(weekly, 1).to_string(index=False))
```

```text
2009 72 287
{4: 43, 5: 23}
group    metric    value  n  horizon
  all signal_ic 0.127448 65        1
group               metric    value  n  horizon
  all convergence_hit_rate 0.553846 65        1
```

The weekly panel has 2009 rows over 72 target months. Of the 66 targets with an M+1 row, 43 have 4 rows and 23 have 5. `signal_ic` reports an `n` of 65, one pair per target that has both an M+1 and an M+0 row and a defined gap and move, and `convergence_hit_rate` reports the same count. Check `n` against the number of target months: it can't exceed it.

Another rule gives another number. To use the first observation date of each calendar month at every horizon, including the exit, take those rows and rebuild a `DivergencePanel` from them.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-10"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-10

first = wdf.groupby(wdf.observation_date.dt.to_period("M")).observation_date.transform("min")
monthly = DivergencePanel.from_dataframe(wdf[wdf.observation_date == first].reset_index(drop=True))
print(len(monthly.to_dataframe()))
print(score_by_horizon(monthly).to_string(index=False))
```

```text
462
 h    ic  n_ic   hit  n_hit  hit_se
 1 0.119    65 0.477     65   0.062
 2 0.322    64 0.594     64   0.062
 3 0.367    63 0.635     63   0.063
 4 0.318    62 0.629     62   0.064
 5 0.469    61 0.639     61   0.064
 6 0.402    60 0.700     60   0.065
```

The monthly panel has 462 rows, and the counts are 65 target months at h=1 falling to 60 at h=6. At h=1 the first-date rule gives an IC of 0.119 against 0.127 for the weekly rule, because the exit is the first M+0 date instead of the last. These scores come from the house fair values in `fair_df`, not from the workflow, so they aren't comparable to the table above.

## Options: one fit, fewer forwards, no assessment

In plain terms: these arguments change what the bridge does, and each one answers a different question.

- `fit_at=v0` fits once, on `frames_for(v0)[0]`, and reuses that fit for every vintage. Each vintage still predicts from its own predict frame. This asks how much of the result comes from refitting and how much from fresh predictors. It also needs 1 fit instead of 60.
- `restrict_forwards=True` keeps only forward-curve rows whose `observation_date` is one of the vintages, which matters when you pass a big weekly forward table.
- `assess=False` skips `assess_signal` and returns `assessment=None`.
- `horizons=(1, 3)` scores those horizons in `metrics`, a pair of rows for each. The default is `(1,)`. `date_col` and `pub_col` name the date and publication columns when yours differ from `date` and `publication_date`.

The look-ahead check still runs under `fit_at`. It reads the single fit frame, which is stamped onto every vintage, and each vintage's own predict frame.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-11"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-11

one = signals_from_workflow(wf, vintages, frames_for, fwd_df, settle_df,
                            predictors=["stocks", "demand"], outcome="price",
                            product_type="outright", fit_at=vintages[0], assess=False,
                            horizons=(1, 3))
print(one.metrics.round(3).to_string(index=False))
print(one.assessment)

lean = signals_from_workflow(wf, vintages, frames_for, fwd_df, settle_df,
                             predictors=["stocks", "demand"], outcome="price",
                             product_type="outright", restrict_forwards=True)
print(lean.panel.to_dataframe().shape, lean.metrics.value.round(3).tolist())
```

```text
group               metric  value  n  horizon
  all            signal_ic  0.006 59        1
  all convergence_hit_rate  0.424 59        1
  all            signal_ic  0.093 57        3
  all convergence_hit_rate  0.526 57        3
None
(420, 8) [0.047, 0.475]
```

The single fit gives an IC of 0.006 and a hit rate of 0.424 at h=1, against 0.047 and 0.475 for the refit run. The refit run is a little better, and the difference is well inside the noise, which fits the generator: its coefficients don't change, so refitting on more months has little to find. With `horizons=(1, 3)` the table also scores h=3: an IC of 0.093 and a hit rate of 0.526 over 57 pairs.

`restrict_forwards=True` returns the same 420-row panel and the same metrics. Here it changes nothing, because the panel already holds only the 60 dates the fair values cover. It matters when you want the forward table itself cut down to the refit dates.

## Several workflows at once

In plain terms: when you have 2 candidate models, run them through the same vintages and compare the scores in one table.

`signals_from_workflow_set` takes a `WorkflowSet` where `signals_from_workflow` takes one workflow. It runs the single-workflow function once per member with the same vintages, point-in-time frames, forwards and settlements, and forwards every other keyword unchanged. The return value is a `SignalResultSet`, a dataclass with one field, `results`, and one method, `collect_metrics()`. `collect_metrics()` stacks the per-workflow metric tables into one long frame led by `wflow_id`. The full `SignalResult` for each member stays in `.results[wflow_id]`. If one workflow raises, the whole call raises; none is skipped. Passing a `WorkflowSet` to `signals_from_workflow` itself raises a `TypeError` that points here.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-12"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-12

from py_workflowsets import WorkflowSet
from py_signals.tidymodels import signals_from_workflow_set

wf_stocks = workflow().add_formula("price ~ stocks").add_model(linear_reg())
ws = WorkflowSet.from_workflows([("stocks_demand", wf), ("stocks_only", wf_stocks)])
rs = signals_from_workflow_set(ws, vintages, frames_for, fwd_df, settle_df,
                               predictors=["stocks", "demand"], outcome="price",
                               product_type="outright", assess=False, horizons=(1, 3))
print(type(rs).__name__, list(rs.results))
print(rs.collect_metrics().round(3).to_string(index=False))
```

```text
SignalResultSet ['stocks_demand', 'stocks_only']
     wflow_id group               metric  value  n  horizon
stocks_demand   all            signal_ic  0.047 59        1
stocks_demand   all convergence_hit_rate  0.475 59        1
stocks_demand   all            signal_ic  0.149 57        3
stocks_demand   all convergence_hit_rate  0.544 57        3
  stocks_only   all            signal_ic  0.164 59        1
  stocks_only   all convergence_hit_rate  0.559 59        1
  stocks_only   all            signal_ic  0.267 57        3
  stocks_only   all convergence_hit_rate  0.596 57        3
```

The leaner model, price on `stocks` alone, scores higher than the one with `demand` as well: an IC of 0.164 against 0.047 at h=1, and 0.267 against 0.149 at h=3. Don't read that as "drop `demand`". These metrics ask whether the forward moved toward the fair value, not whether the fair value was close to the price, and with 59 pairs the standard error of a rank correlation is about 0.13, so the gap at h=1 is under 1 standard error. The table is for comparing how each model's gap behaves against the market, and a forecast-accuracy score answers a different question.

## Fair values from a vintage backtest

In plain terms: if you have already backtested the workflows on point-in-time folds, the fold predictions are fair values with a date on them, and you can reuse them.

`vintaged_forecast_from_backtest` takes the `BacktestResults` that `WorkflowSet.fit_backtests()` returns on a `VintageCV` (Chapter 52) and builds a `VintagedForecast`. It reads `collect_predictions()` and nothing else. Each fold's `vintage_date` becomes both `observation_date` and `data_vintage`, the month of each assessed date becomes `target_period`, and `.pred` becomes the value. When the results hold several workflows, `wflow_id` picks one.

The vintage table below is `drivers` with `publication_date` renamed to the as-of column. Each fold trains on the months published by its vintage date and assesses the next 4 months. `future_predictors="persistence"` gives those 4 months the last published `stocks` and `demand`, the same design as `frames_for`.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-13"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-13

from py_backtest import VintageCV
from py_signals.tidymodels import vintaged_forecast_from_backtest
from py_yardstick import metric_set, rmse

vintage_df = drivers.rename(columns={"publication_date": "as_of_date"})
vcv = VintageCV(vintage_df, as_of_col="as_of_date", date_column="date", outcome_col="price",
                initial=18, assess=4, step=1, expanding=True, future_predictors="persistence")
bt = ws.fit_backtests(vcv, metrics=metric_set(rmse))
try:
    vintaged_forecast_from_backtest(bt, product_type="outright")
except ValueError as e:
    print(e)

vf_bt = vintaged_forecast_from_backtest(bt, wflow_id="stocks_demand", product_type="outright")
bdf = vf_bt.to_dataframe()
print(len(vcv), type(vf_bt).__name__, len(bdf))
print(bdf.head(5).round(3).to_string())
```

```text
results holds 2 workflows; pass wflow_id= one of ['stocks_demand', 'stocks_only']
63 VintagedForecast 252
  observation_date target_period    value data_vintage
0       2019-06-01       2019-07   98.231   2019-06-01
1       2019-06-01       2019-08   98.231   2019-06-01
2       2019-06-01       2019-09   98.231   2019-06-01
3       2019-06-01       2019-10   98.231   2019-06-01
4       2019-07-01       2019-08  109.430   2019-07-01
```

The 63 folds give 252 fair values, 4 target months per vintage. The first vintage is 1 June 2019 and its targets are July to October. A fold's first assessed month is the month after its vintage date, so the horizons run from M+1 to M+4 and there is no M+0 row. Without `wflow_id` the call raises and lists the two ids.

The fair values are dated on the first of the month and the forward curve is observed on Fridays. The next block gives each vintage the curve from the last Friday on or before it, which is a price the desk had on that day, and lines the two up with `align`.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-14"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-14

fridays = np.sort(fwd_df.observation_date.unique())
fwd_bt = pd.concat([fwd_df[fwd_df.observation_date == fridays[fridays <= v][-1]].assign(observation_date=v)
                    for v in bdf.observation_date.unique()])
bt_panel = align(vf_bt, ForwardCurve.from_dataframe(fwd_bt, observation_date="observation_date",
    target_period="target_period", value_col="forward_value"), st)
bt_df = bt_panel.to_dataframe()
print(len(bt_df), bt_df.groupby("relative_horizon").size().to_dict())
print(bt_df.groupby("relative_horizon").divergence.mean().round(2).to_dict())
print(signal_ic(bt_panel, 1).to_string(index=False))
```

```text
252 {1: 63, 2: 63, 3: 63, 4: 63}
{1: -1.84, 2: -2.52, 3: -3.2, 4: -3.42}
group    metric  value  n  horizon
  all signal_ic    NaN  0        1
```

The panel has 252 rows, 63 at each horizon from 1 to 4, and the mean divergence falls from -1.84 at M+1 to -3.42 at M+4, the same carry pattern as the bridge run. `signal_ic` returns `NaN` with `n=0`. It needs each target's M+0 row for the exit, and a backtest fold never assesses the vintage month itself. Use this route to inspect or plot backtested fair values against the curve, and use `signals_from_workflow` when you need the convergence metrics.

## Several hubs in one panel

In plain terms: real desks watch more than one hub, region or grade. `group_col` keeps the series apart so each is scored on its own rows.

`group_col` names a column that identifies the series. It must appear in the predict frame that `frames_for` returns, in the forwards and in the settlements, or be renamed through the column maps in the next section. The workflow is still fit once per vintage, on whatever rows the fit frame holds, so a stacked fit frame gives one model across all hubs. Each prediction is tagged with its row's group, the panel gains a `group` column, `align()` matches within group, and the metrics come back with one row per group. `VintagedForecast`, `ForwardCurve`, `Settlements` and `align()` take the same `group_col=` if you build the pieces by hand.

The block below adds a second hub, built with the chapter's generator and seed 77, and stacks both hubs into one set of frames. The fit frame carries a `hub` column too, but `fit_frame[[outcome] + predictors]` is all the workflow sees.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-15"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-15

from py_signals import assess_signal

drivers_s, _, fwd_s, settle_s = make_coal_market(seed=77)   # a second hub, same generator
hubs = {"north": (drivers, fwd_df, settle_df), "south": (drivers_s, fwd_s, settle_s)}


def frames_hubs(v):
    fits, preds = [], []
    for hub, (drv, _, _) in hubs.items():
        f = drv[drv.publication_date <= v].assign(hub=hub)
        m0, last = v.to_period("M").to_timestamp(), f.iloc[-1]
        preds.append(pd.DataFrame({"hub": hub, "date": [m0 + pd.DateOffset(months=h) for h in range(7)],
                                   "stocks": last.stocks, "demand": last.demand,
                                   "publication_date": last.publication_date}))
        fits.append(f)
    return pd.concat(fits, ignore_index=True), pd.concat(preds, ignore_index=True)


fwd_g = pd.concat([f.assign(hub=h) for h, (_, f, _) in hubs.items()], ignore_index=True)
set_g = pd.concat([s.assign(hub=h) for h, (_, _, s) in hubs.items()], ignore_index=True)
```

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-16"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-16

gres = signals_from_workflow(wf, vintages, frames_hubs, fwd_g, set_g,
                             predictors=["stocks", "demand"], outcome="price",
                             product_type="outright", group_col="hub", assess=False,
                             horizons=(1, 3))
print(gres.panel.to_dataframe().groupby("group").size().to_dict())
print(gres.metrics.round(3).to_string(index=False))
try:
    signals_from_workflow(wf, vintages, frames_hubs, fwd_g, set_g, predictors=["stocks", "demand"],
                          outcome="price", product_type="outright", group_col="hub")
except ValueError as e:
    print(str(e)[:44])
```

```text
{'north': 420, 'south': 420}
group               metric  value  n  horizon
north            signal_ic  0.059 59        1
south            signal_ic  0.149 59        1
north convergence_hit_rate  0.475 59        1
south convergence_hit_rate  0.542 59        1
north            signal_ic  0.156 57        3
south            signal_ic -0.025 57        3
north convergence_hit_rate  0.544 57        3
south convergence_hit_rate  0.526 57        3
group_col requires assess=False: assess_sign
```

Each hub has 420 rows, the same 60 dates times 7 horizons. The north hub's IC at h=1 is 0.059 here against 0.047 in the single-hub run, because the model is now fitted on both hubs' rows. The south hub scores 0.149 at h=1 but -0.025 at h=3, which is the kind of swing 57 overlapping pairs produce.

`group_col` needs `assess=False`. `assess_signal` scores one series at a time, and the bridge refuses before any refit rather than assess stacked series together. The error says what to do instead: call `assess_signal(panel, target_period, group=...)` for each group.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-17"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-17

for hub in ["north", "south"]:
    print(hub, assess_signal(gres.panel, "2024-07", group=hub))
print(signal_ic(gres.panel, 1, pooled=True).round(3).to_string(index=False))
```

```text
north AssessmentResult(2024-07 M+1 no_trade/low conv_prob=0.21)
south AssessmentResult(2024-07 M+1 no_trade/low conv_prob=0.30)
   group    metric  value   n  horizon
   north signal_ic  0.059  59        1
   south signal_ic  0.149  59        1
(pooled) signal_ic  0.111 118        1
```

`pooled=True` adds a `(pooled)` row that scores every hub's cohorts together. Its `n` of 118 is the sum of the 2 hubs' 59, and its IC of 0.111 sits between the two single-hub values. It treats the 2 hubs as one sample, so use it only when you want 1 number for the whole book.

The classes behind these calls are exported at the top level: `AssessmentResult` is the type of `SignalResult.assessment`, and `SignalAssessor` is the class that `assess_signal` wraps (chapter 95 calls `assess_signal`).

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-18"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-18

from py_signals import AssessmentResult, SignalAssessor

print(isinstance(res.assessment, AssessmentResult), SignalAssessor.__name__)
```

```text
True SignalAssessor
```

## Renaming columns

In plain terms: your forward table rarely arrives with this library's column names. Say what yours are called instead of renaming the frames.

`forward_columns` maps `observation_date`, `target_period` and `value` to your names, and `settlement_columns` maps `settlement_period` and `value`. Add a `group` key to either when `group_col` is set. Keys you leave out keep their defaults, and an unknown key raises `ValueError` with the allowed list. `restrict_forwards` reads the mapped observation-date column.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-19"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-19

fw = fwd_df.rename(columns={"observation_date": "asof", "target_period": "delivery",
                            "forward_value": "settle_px"})
sd = settle_df.rename(columns={"settlement_period": "month", "settlement_value": "realised"})
ren = signals_from_workflow(wf, vintages, frames_for, fw, sd, predictors=["stocks", "demand"],
    outcome="price", product_type="outright", assess=False,
    forward_columns={"observation_date": "asof", "target_period": "delivery", "value": "settle_px"},
    settlement_columns={"settlement_period": "month", "value": "realised"})
print(ren.metrics.value.round(3).tolist(), ren.panel.to_dataframe().shape)
try:
    signals_from_workflow(wf, vintages, frames_for, fw, sd, predictors=["stocks", "demand"],
        outcome="price", product_type="outright", assess=False, forward_columns={"price": "settle_px"})
except ValueError as e:
    print(e)
```

```text
[0.047, 0.475] (420, 8)
forward_columns has unknown key(s) ['price']; allowed keys: ['observation_date', 'target_period', 'value'] ('group' needs group_col=)
```

Renaming doesn't change the result: the metrics and the 420-row panel match the first run exactly.

## Quarterly products

In plain terms: some products trade by quarter, and a quarter ahead is 1 step where a count of months would give 3. `target_period_format="Q"` makes the target a quarter and the horizon a count of quarters.

The predict frame's `date` column is turned into a `YYYYQn` label, and `align()` counts `relative_horizon` in quarters. Forwards and settlements must use the same labels. A coarser format doesn't aggregate: if 2 predictions on one forecast date map to the same quarter, the bridge raises `ValueError` and asks for one prediction per period. Pandas aliases other than `M` and `Q`, such as `W`, `D` or `Y`, are refused.

The chapter's tables are monthly, so the block builds quarterly versions of them. A quarter's forward on a date is the mean of the monthly forwards the curve quotes for its months, and its settlement is the mean of the monthly prices. Each date predicts 2 quarters, the current one and the next.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-20"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-20

qlab = lambda s: pd.PeriodIndex(s, freq="M").asfreq("Q").astype(str)
fq = (fwd_df[fwd_df.observation_date.isin(vintages)]
      .assign(target_period=lambda d: qlab(d.target_period))
      .groupby(["observation_date", "target_period"], as_index=False).forward_value.mean())
sq = (drivers[drivers.date <= "2024-06-01"]
      .assign(settlement_period=lambda d: qlab(d.date.dt.strftime("%Y-%m")))
      .groupby("settlement_period", as_index=False).price.mean()
      .rename(columns={"price": "settlement_value"}))


def frames_q(v):
    fit, pred = frames_for(v)
    q0 = v.to_period("Q").to_timestamp()
    return fit, pred.iloc[:2].assign(date=[q0, q0 + pd.DateOffset(months=3)])
```

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-21"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-21

qres = signals_from_workflow(wf, vintages, frames_q, fq, sq, predictors=["stocks", "demand"],
    outcome="price", product_type="outright", assess=False, target_period_format="Q")
qdf = qres.panel.to_dataframe()
print(qdf.target_period.iloc[[0, -1]].tolist(), qdf.relative_horizon.unique().tolist())
print(qdf.head(3).round(2).to_string(index=False))
print(qres.metrics.round(3).to_string(index=False))
```

```text
['2019Q3', '2024Q3'] [0, 1]
observation_date target_period  fundamental_value data_vintage  forward_value  relative_horizon  settlement_value  divergence
      2019-07-05        2019Q3             109.43   2019-06-15         121.73                 0            118.95      -12.30
      2019-07-05        2019Q4             109.43   2019-06-15         120.23                 1               NaN      -10.80
      2019-08-02        2019Q3             111.07   2019-07-15         123.38                 0            118.95      -12.31
group               metric  value  n  horizon
  all            signal_ic  0.388 19        1
  all convergence_hit_rate  0.632 19        1
```

The metrics score 19 quarters: 20 targets settle, and the first has no entry a quarter ahead. The panel has 2 horizons, 0 for the current quarter and 1 for the next. The settlement shows on the horizon 0 row and is blank on horizon 1, as in the monthly panel. The IC of 0.388 and hit rate of 0.632 are over 19 pairs, so the standard error of the IC is roughly 0.24 and neither number tells you much. On the current quarter, the forward averages only the months still quoted, so its horizon 0 gap compares a full-quarter fair value with a part-quarter forward.

## What the metrics do not say

3 limits hold whatever the numbers look like.

- **Horizon 1 unless you ask.** `res.metrics` holds the horizons in `horizons`, which defaults to `(1,)`. Call `signal_ic` and `convergence_hit_rate` on `res.panel` for any other, as above.
- **Overlap.** Monthly vintages with horizons out to 6 reuse the same target month at 6 different dates. Neighbouring target months share autocorrelated drivers, and the same target month appears at every horizon, so the observations in the score table aren't independent and the effective sample size is smaller than the counts suggest. Chapter 101 takes this up.
- **Carry and sentiment.** A forward that decays toward spot gives a long-horizon score an upward push that has nothing to do with the model. Compare a fair value that ignores horizon with one that doesn't, as the decay design above does.

None of this makes a signal a recommendation. A model's fair value against a market is a description of a gap. Whether the gap pays after costs, or can be traded at all, needs evidence this chapter doesn't produce. Chapter 34 argues for evaluating a forecast by the decision it drives, and that's the place to go next.

> **py-tidymodels Extra:** Importing `py_signals.tidymodels` registers both metrics with `py_yardstick`, so ranking code treats them as larger-is-better.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "76-signals-from-a-workflow.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch76-22"
    here = next(i for i, part in enumerate(parts) if mark in part)

    def body(part):
        tag = "\n# end-replay\n"
        return part.split(tag, 1)[1] if tag in part else part

    ns = {"__name__": "__replay__"}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for part in parts[:here]:
            exec(body(part), ns)
    globals().update({k: v for k, v in ns.items() if not str(k).startswith("__")})

_replay_earlier()
# end-replay
# replay-id: ch76-22

print(get_metric_direction("signal_ic"), get_metric_direction("convergence_hit_rate"))
```

```text
maximize maximize
```

## Keeping the fitted workflows

`keep_fits` defaults to `False`, and `SignalResult.fits` is `None`. Pass `keep_fits=True` and `.fits` maps each vintage to the workflow fitted on the rows published by that vintage. The four predictions below move from 1.991 to 1.990 as two more months enter the fit. With `fit_at` set, every vintage would point at that one shared fit instead. `WorkflowFit.sensitivity()` can take one of these fits afterwards. This block only checks that the dict is there and that the fits are not copies of one object.

`assess=False` skips the signal assessment. The forwards and settlements exist so `align` has something to join. They are not the point of the block.

```python
# standalone
import warnings

import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_signals.tidymodels import signals_from_workflow
from py_workflows import workflow

rng = np.random.default_rng(11)
vintages = [pd.Timestamp("2024-02-15") + pd.DateOffset(months=i) for i in range(4)]
dates = pd.date_range("2022-01-01", periods=36, freq="MS")
x = rng.normal(size=len(dates))
hist = pd.DataFrame({
    "date": dates,
    "x": x,
    "y": 2.0 * x + rng.normal(0, 0.1, len(dates)),
    "publication_date": dates + pd.DateOffset(days=20),
})


def frames_for(v):
    fit_frame = hist[hist.publication_date <= v].copy()
    month = pd.Timestamp(v).replace(day=1)
    pred = pd.DataFrame({"date": [month], "x": [1.0], "publication_date": [v]})
    return fit_frame, pred


fwd_rows, periods = [], set()
for vintage in vintages:
    period = f"{pd.Timestamp(vintage):%Y-%m}"
    fwd_rows.append({"observation_date": vintage, "target_period": period, "forward_value": 1.5})
    periods.add(period)
wf = workflow().add_formula("y ~ x").add_model(linear_reg())
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    plain = signals_from_workflow(
        wf, vintages, frames_for, pd.DataFrame(fwd_rows),
        pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0}),
        predictors=["x"], outcome="y", assess=False,
    )
    kept = signals_from_workflow(
        wf, vintages, frames_for, pd.DataFrame(fwd_rows),
        pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0}),
        predictors=["x"], outcome="y", assess=False, keep_fits=True,
    )
print("default fits:", plain.fits)
print("kept vintages:", len(kept.fits))
scores = [round(float(f.predict(pd.DataFrame({"x": [1.0]}))[".pred"].iloc[0]), 3) for f in kept.fits.values()]
print("prediction at x=1 by vintage:", scores)
```

```text
default fits: None
kept vintages: 4
prediction at x=1 by vintage: [1.991, 1.991, 1.99, 1.99]
```

## Summary

- `signals_from_workflow(wf, vintages, frames_for, forwards, settlements, predictors=, outcome=)` refits the workflow at each vintage, builds point-in-time fair values, lines them up with the forwards and settlements, and returns a `SignalResult` with `panel`, `assessment` and `metrics`.
- `frames_for(v)` returns `(fit_frame, predict_frame)`. Both need `publication_date`, the predict frame needs `date`, and the fit frame must hold only rows published by `v`.
- `data_vintage` is the newest `publication_date` across both frames: 15 June 2019 for the 5 July 2019 forecast.
- Rows published after the forecast date raise `VintageIntegrityError` with a `violations` list; a missing publication date raises it too, with "Unknown publication date".
- On the 60-vintage run, `signal_ic` is 0.047 and `convergence_hit_rate` 0.475 at h=1, rising to 0.595 and 0.778 at h=6. The rise tracks the forward's carry, and the mean divergence falls from -0.01 at M+0 to -4.7 at M+6.
- The scoring functions count each target month once. On the 2009-row weekly panel they use the earliest observation at the scored horizon and the latest at M+0, and report `n=65` for 72 targets.
- `signals_from_workflow_set` returns a `SignalResultSet`, and `vintaged_forecast_from_backtest` turns the predictions of a `VintageCV` backtest into a `VintagedForecast` with horizons M+1 to M+`assess`.
- `fit_at` reuses 1 fit, `restrict_forwards` trims the forward table, `assess=False` skips the assessment, and `horizons` sets the horizons in `metrics`. Both metrics are registered as `maximize` with `py_yardstick`.
- `keep_fits=True` stores `{vintage: fitted workflow}` on `SignalResult.fits`. The default leaves `.fits` as `None`.

## Exercises

1. Change `frames_for` so the fit frame holds only the last 24 published months. Compare the horizon 1 and horizon 6 IC with the full-history run.
2. Add `price` lagged 1 month as a third predictor, built only from rows already published. Does the h=3 IC change?
3. Use `frames_decay` with `fit_at=vintages[0]`. How much of the h=6 IC survives with a single fit?
4. Make `leaky_frames` leak by only 1 row, then print `e.violations[0]["published"]`. How far past the forecast date does the library report?
5. Build `score_by_horizon` for the monthly panel from `fair_df` at `horizons=range(1, 4)` and compare the `n_ic` column with the weekly `n`, and say why they differ.
6. Write a `frames_for` whose predict frame has 6 rows instead of 7. What does the panel contain at M+6 for that vintage, and does `signals_from_workflow` still run?

## Further reading

Chapter 105 runs the same bridge on the three sample tables bundled with the dashboard and compares the result with the dashboard Signals tab (Chapter 108). Chapter 109 is a checklist for a signal study.
