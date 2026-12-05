# Chapter 94: Signals: Core Concepts

![Part X opener: a noisy waveform filtered into a clean signal with marked peaks, with a night owl on a radio antenna.](../images/art/art-part10-signals.jpg)

Chapter 110 searched the inputs of a fitted model. Part X turns to a different decision. A fundamental model gives a fair value for a commodity delivered in a future month, and the market gives a forward price for the same delivery. The gap between the two is the raw material of a signal. The question the library is built around is "Is this divergence tradeable, and when should I trade it?" The first half of that question comes first here: what the gap is, which objects hold it, and what a first signal looks like. Chapter 95 covers assessment, timing, and the vintage rules that stop a backtest from using information that was not available on the day.

The package for this part is `py_signals`. Only that package is documented here. A standalone copy of the same code is published as `py_tidysignals`; everything below applies to it with the name swapped. Every number in this chapter comes from a synthetic market that the code builds from a seeded random generator. The data are not real prices. Nothing in the results should be read as evidence about any commodity.

## Learning Objectives

- Define divergence as fundamental value minus forward price, and read its sign
- Build a `VintagedForecast`, a `ForwardCurve` and a `Settlements` table, and combine them into a `DivergencePanel` with `align()`
- Explain a cohort as one settlement month tracked through time
- Read the main fields of an `assess_signal` result
- Read `similar_cohorts` as a count of settlement months and `similar_observations` as a count of panel rows
- Pass `reference_price` explicitly for reproducibility, and know what the point-in-time default does
- See why `as_cohorts()` refuses a panel that stacks more than one series

## A synthetic market

The generator in the first block builds three tables. Business days run from 4 January 2021 to 28 June 2024, and the delivery months run from January 2021 to June 2025. Each observation day gives a fair value and a forward price for every delivery month from zero to six months ahead. The horizon is the number of months between the observation month and the delivery month. Horizon zero is the delivery month itself.

The market has four parts. A latent view moves slowly, with a persistence of 0.97 per day. The spot price is a random walk whose drift follows the view. The fair value equals spot plus three times the view, plus noise. The fundamental model therefore sees the view, and the view predicts later spot moves. The forward price equals spot plus 0.3 times the horizon, plus noise. That term is a built-in premium that falls to zero at delivery. The settlement for each delivery month is the spot price on its last business day, plus a small noise.

Each fair value's data vintage is two calendar days before its observation date, so the fair value was built from data that was already public on the day it is used. Chapter 95 checks this column.

```python
import warnings

import numpy as np
import pandas as pd

from py_signals import (
    ForwardCurve,
    Settlements,
    VintagedForecast,
    align,
)
from py_signals.assessment import assess_signal

warnings.filterwarnings("ignore")


def make_market(view_k=3.0, seed=52):
    """Synthetic fair values, forward prices and settlements on business days."""
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")

    # A slowly moving view that the fundamental model can see.
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)

    # Spot is a random walk whose drift follows the view.
    spot = np.empty(len(obs))
    spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)

    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({
                    "observation_date": d,
                    "target_period": str(p),
                    "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3),
                })
                fair_rows.append({
                    "observation_date": d,
                    "data_vintage": d - pd.Timedelta(days=2),
                    "target_period": str(p),
                    "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4),
                })

    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({
                "settlement_period": str(p),
                "settlement_value": spot[last] + rng.normal(0, 0.2),
            })

    return (
        pd.DataFrame(fair_rows),
        pd.DataFrame(fwd_rows),
        pd.DataFrame(settle_rows),
    )


fair_df, fwd_df, settle_df = make_market()
print(fair_df.head(3).to_string(index=False))
```

Each row of the fair value table holds an observation date, a data vintage, a target period and a fair value. The output shows the first three rows for January 2021.

```text
observation_date data_vintage target_period  fair_value
      2021-01-04   2021-01-02       2021-01   50.537494
      2021-01-04   2021-01-02       2021-02   49.911641
      2021-01-04   2021-01-02       2021-03   49.919307
```

## From three tables to a panel

The library works with four objects. `VintagedForecast` holds the fundamental forecasts. It checks at construction that the data vintage is no later than the observation date, and it refuses rows that break that rule. `ForwardCurve` holds the market forward prices, keyed by observation date and target period. `Settlements` holds one realised value per settlement period. `align` joins the three. It matches forecasts to forwards on observation date and target period, computes the relative horizon, attaches settlements, and computes the divergence. Its result is a `DivergencePanel`.

```mermaid
flowchart LR
    V["VintagedForecast<br/>fair values"] --> A["align()"]
    F["ForwardCurve<br/>market prices"] --> A
    S["Settlements<br/>final prices"] --> A
    A --> P["DivergencePanel"]
    P --> C["as_cohorts()"]
    P --> AS["assess_signal()"]
```

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "51-signals-core-concepts.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch51-02"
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
# replay-id: ch51-02

fundamentals = VintagedForecast.from_dataframe(
    fair_df,
    observation_date="observation_date",
    target_period="target_period",
    value_col="fair_value",
    data_vintage="data_vintage",
)
forwards = ForwardCurve.from_dataframe(
    fwd_df,
    observation_date="observation_date",
    target_period="target_period",
    value_col="forward_value",
)
settlements = Settlements.from_dataframe(
    settle_df,
    settlement_period="settlement_period",
    value_col="settlement_value",
)
panel = align(fundamentals, forwards, settlements=settlements, compute_divergence="simple")

print(f"Rows: {panel.n_rows}")
print(f"Horizons: {panel.horizons}")
print(f"Target periods: {len(panel.target_periods)}")
print(f"Date range: {panel.date_range[0].date()} to {panel.date_range[1].date()}")
print(panel.to_dataframe().columns.tolist())
```

The panel has 6,370 rows, one for each combination of an observation day and a target month within six months. It holds seven horizons, from zero to six. The data vintage and the settlement are carried along as columns. The output lists those columns so you can see what the panel keeps.

```text
Rows: 6370
Horizons: [0, 1, 2, 3, 4, 5, 6]
Target periods: 48
Date range: 2021-01-04 to 2024-06-28
['observation_date', 'target_period', 'fundamental_value', 'data_vintage', 'forward_value', 'relative_horizon', 'settlement_value', 'divergence']
```

## Divergence

Divergence is the fundamental value minus the forward value. A positive divergence means the model sees the delivery month above the market price. A negative divergence means the model sees it below. The `align` call above used `compute_divergence="simple"`, and the first check in the next block confirms that the column is exactly that difference.

The second part of the block picks one row: the observation of 30 June 2023 for delivery in September 2023. That observation is three months before delivery. The fundamental value is 73.357, the forward is 74.46, and the divergence is -1.103. The settlement column is empty. This is correct. `align` attaches a settlement only to rows at horizon zero, and it clears any settlement on earlier rows. A reader of an earlier observation cannot know the September price in June.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "51-signals-core-concepts.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch51-03"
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
# replay-id: ch51-03

df = panel.to_dataframe()
print("divergence == fundamental_value - forward_value:",
      np.allclose(df["divergence"], df["fundamental_value"] - df["forward_value"]))

row = df[(df["observation_date"] == "2023-06-30") & (df["target_period"] == "2023-09")]
print(row[["observation_date", "target_period", "relative_horizon",
           "fundamental_value", "forward_value", "divergence", "settlement_value"]]
      .round(3).to_string(index=False))
```

```text
divergence == fundamental_value - forward_value: True
observation_date target_period  relative_horizon  fundamental_value  forward_value  divergence  settlement_value
      2023-06-30       2023-09                 3             73.357          74.46      -1.103               NaN
```

![Two stacked line charts for delivery month 2023-09. Top: fundamental value and forward price against observation date from March to September 2023, with the realised settlement of 68.3 as a dashed line. Bottom: their difference, shaded green where the model is above the market and red where it is below.](../images/ch51_fair_vs_forward_divergence.png)

Figure: the September 2023 delivery month through time. The row for 30 June 2023 in the text is one point on this path. The divergence crosses zero several times before delivery, so a single reading says little on its own.

## Cohorts

A cohort is one settlement month followed through time. The cohort for September 2023 holds every observation of that delivery month, from six months out to zero. A cohort is complete when its zero-horizon row carries a settlement value. In this panel 42 of the 48 cohorts are complete. The six incomplete cohorts are delivery months after the data end in June 2024, and the settlement for those months does not exist yet.

The cohort is the unit that matters for convergence. The question is whether the divergence for one delivery month shrinks as the month approaches. Convergence means the absolute divergence falls as the horizon falls.

The fourth block takes the September 2023 cohort and summarises it by horizon. Each horizon holds around twenty rows. Each mean summarises one path of one cohort. In this cohort the mean at horizon zero, -4.462, is close to the mean at horizon six, -4.921. The divergence did not shrink toward zero. The mean at horizon four is positive, +1.866, while the means at the horizons on either side are negative. A single path can change sign from one month to the next.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "51-signals-core-concepts.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch51-04"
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
# replay-id: ch51-04

cohorts = panel.as_cohorts()
print(f"Cohorts: {cohorts.n_cohorts}, complete: {cohorts.n_complete}")

cohort = cohorts["2023-09"]
print(f"Complete: {cohort.is_complete}, observations: {cohort.n_observations}")
print(f"Realised settlement: {cohort.realized_settlement:.3f}")
path = cohort.convergence_path
print(path.groupby("relative_horizon")["divergence"].agg(["count", "mean"]).round(3).to_string())
```

```text
Cohorts: 48, complete: 42
Complete: True, observations: 153
Realised settlement: 68.259
                  count   mean
relative_horizon              
0                    21 -4.462
1                    23 -4.432
2                    21 -1.316
3                    22 -0.895
4                    23  1.866
5                    20 -0.817
6                    23 -4.921
```

![Line chart of mean divergence against relative horizon from 6 months to 0 for 42 complete cohorts as faint grey lines, the 2023-09 cohort in orange and the cross-cohort mean in blue.](../images/ch51_cohort_paths.png)

Figure: all 42 complete cohorts on one axis. The blue mean stays within about -1.5 and -0.6 at every horizon, while single cohorts, grey, spread far wider around it. The orange line is the September 2023 path from the table above.

## A first signal

`assess_signal` scores one target period as at one observation date. It is designed to use only information dated on or before `as_of`. Chapter 95 checks that rule directly. The function is in the `py_signals.assessment` module, and the `DivergencePanel` method of the same name forwards to it.

The call below scores the March 2024 delivery month as at 29 December 2023, which is three months before delivery. The settlement for March 2024 is not known on that date. Only the history before that date can be used.

The call passes `reference_price=50.0`. The reference price scales the illustrative expected return. When it is omitted, the default is the median forward price over the rows observable on the as-of date, so the default is point-in-time. Passing the value explicitly still has two uses: the number is then visible in the code, and it stays fixed when the same signal is compared across several dates. The value 50.0 used here is the starting spot price of the synthetic market, which was chosen when the market was designed. It was not taken from the data.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "51-signals-core-concepts.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch51-05"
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
# replay-id: ch51-05

result = assess_signal(panel, "2024-03", as_of="2023-12-29", reference_price=50.0)
print(f"Horizon: M+{result.horizon}")
print(f"Current divergence: {result.current_divergence:.3f}")
print(f"Recommendation: {result.recommendation.value}")
print(f"Trade action: {result.recommendation.trade_action.value}")
print(f"Direction: {result.direction.value}, strength: {result.strength.value}")
print(f"Confidence: {result.confidence.value}")
print(f"Convergence probability: {result.convergence_probability:.3f}")
print(f"Similar historical cohorts: {result.historical_context.similar_cohorts}")
print(f"Similar historical observations: {result.historical_context.similar_observations}")
print(f"Warnings: {result.warnings}")
```

```text
Horizon: M+3
Current divergence: 2.492
Recommendation: no_trade
Trade action: no_trade
Direction: long, strength: none
Confidence: low
Convergence probability: 0.371
Similar historical cohorts: 34
Similar historical observations: 464
Warnings: ['Recent structural break (CUSUM) detected in divergence series — pre-break history is less reliable; confidence downgraded.']
```

The result is a `NO_TRADE` with low confidence, and the warning says the library found a recent structural break in the divergence series. The fields in the output are read as follows.

`recommendation` is one of nine values, from `STRONG_LONG` to `STRONG_SHORT`, plus `HOLD`, `WAIT` and `NO_TRADE`. `recommendation.trade_action` is the simplified view: `TRADE`, `NO_TRADE` or `WAIT`. `direction` says which side the divergence points to. The current divergence is +2.492, so the model sits above the market and the direction is long. `confidence` is `HIGH`, `MODERATE`, `LOW` or `INSUFFICIENT_DATA`. `convergence_probability` is the posterior mean of the probability that a settled cohort's divergence shrinks to within a fraction of its entry value, here 0.371.

`historical_context.similar_cohorts` counts the distinct settlement months, at the same horizon, in which some historical row has a divergence within one standard deviation of the current value. Here that is 34 cohorts. `historical_context.similar_observations` holds the number of panel rows behind those cohorts, 464 here. Several rows of one cohort can be similar to the current value, which is why the row count is far larger than the cohort count. Rows from one cohort are not independent, so the cohort count is the better measure of how much separate history supports the call.

## Watching one target as the date moves

Read the same delivery month on more than one date. The next block assesses March 2024 at three observation dates. The panel holds horizons zero to six, so each date must fall within six months of the target.

```python
def _replay_earlier():
    # Earlier blocks built these names. Replay them so this block runs alone.
    import contextlib, io, re
    from pathlib import Path
    name = "51-signals-core-concepts.md"
    path = None
    for base in [Path.cwd(), *Path.cwd().parents]:
        cand = base / "textbook" / "textbook" / "chapters" / name
        if cand.is_file():
            path = cand
            break
    text = path.read_text(encoding="utf-8")
    fence = "`" * 3
    parts = re.findall(fence + r"python\n(.*?)" + fence, text, flags=re.S)
    mark = "replay-id: ch51-06"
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
# replay-id: ch51-06

for as_of in ["2023-09-29", "2023-12-29", "2024-02-29"]:
    r = assess_signal(panel, "2024-03", as_of=as_of, reference_price=50.0)
    print(as_of, f"M+{r.horizon}", f"{r.current_divergence:+.3f}",
          r.recommendation.value, r.confidence.value, f"{r.convergence_probability:.3f}")
```

```text
2023-09-29 M+6 -4.851 no_trade low 0.276
2023-12-29 M+3 +2.492 no_trade low 0.371
2024-02-29 M+1 -4.170 no_trade low 0.282
```

The current divergence changes sign between the three dates. It is -4.851 in late September 2023, +2.492 in late December 2023, and -4.170 in late February 2024. Every reading is `NO_TRADE` with low confidence. The lesson is that the assessment compares the current reading with its own history at the same horizon. It does not read the current gap alone. A gap that looks large in one month can be ordinary in another, and the library's job is to say which.

## Two series do not share a cohort

`as_cohorts()` groups by `target_period` only. Brent and WTI can both settle in February 2024. One cohort would then average a gap of 1 with a gap of 9 and call the result February. The call raises `ConfigurationError` and names the groups. Filter to one series, then build the cohorts. A panel with no `group` column, or with exactly one group, is unchanged.

```python
# standalone
import numpy as np
import pandas as pd
from py_signals import DivergencePanel
from py_signals.exceptions import ConfigurationError

rows = []
for group, gap in (("brent", 1.0), ("wti", 9.0)):
    for horizon, when in ((1, "2024-01-15"), (0, "2024-02-15")):
        rows.append({
            "observation_date": when,
            "target_period": "2024-02",
            "relative_horizon": horizon,
            "fundamental_value": 50.0 + gap,
            "forward_value": 50.0,
            "divergence": gap,                 # the two series disagree by 8
            "data_vintage": "2024-01-10",
            "settlement_value": np.nan if horizon else 51.0,
            "group": group,
        })
stacked = DivergencePanel.from_dataframe(pd.DataFrame(rows))
try:
    stacked.as_cohorts()
except ConfigurationError as err:
    print(type(err).__name__ + ":", err)
brent = DivergencePanel.from_dataframe(stacked.to_dataframe().query("group == 'brent'"))
print("brent cohorts:", brent.as_cohorts().n_cohorts)
```

```text
ConfigurationError: Panel has 2 groups ['brent', 'wti']; filter to one series before as_cohorts(). Stacked groups would mix series. (parameter: group)
brent cohorts: 1
```

![Bar chart of February divergence for Brent (1) and WTI (9), with a grey tick at 5 marking the average a mixed cohort would report.](../images/ch51_one_series_per_cohort.png)

Figure: the two gaps. The grey tick at 5 is the average you would get by pooling them into one February cohort. `as_cohorts()` refuses that pool.

## What the outputs mean

The panel answers the question "what is the gap, and which months does it belong to?" The cohorts answer "does a given gap shrink as delivery approaches?" The assessment answers "is the current gap large against its own history, and how often has a gap like it converged?" None of these is a trading decision on its own. The decision needs the validation and timing checks in chapter 95, and it needs the vintage discipline that makes those checks honest.

Two habits follow from this chapter. First, state the reference price in the code, even though the default is point-in-time, so that the scale is explicit and does not move between dates. Second, read `similar_cohorts` as the number of separate delivery months behind the call, `similar_observations` as the row count, and `confidence` as the library's judgement of how much history supports the call.

## Summary

A panel with two values in `group` cannot become cohorts until you filter it to one series. A signal in `py_signals` starts with a fair value and a forward price for the same delivery month. The divergence is their difference. `VintagedForecast`, `ForwardCurve` and `Settlements` hold the three inputs, and `align` joins them into a `DivergencePanel` with a relative horizon, a divergence and, for completed months, a settlement. A cohort follows one delivery month through time. `assess_signal` scores one target as at one date, and it returns a recommendation, a confidence level and a convergence probability. On the synthetic market the first assessment returned `NO_TRADE` with low confidence, and the same delivery month gave three different readings across three dates. Chapter 95 tests whether the assessment can be trusted, and it shows what look-ahead bias would look like in this same setup.

## Exercises

1. Set `view_k` to zero in `make_market` and rerun the assessment for March 2024 as at 29 December 2023 with `reference_price=50.0`. Which fields change, and which stay the same? Explain the result in terms of what the view contributes to the fair value.
2. Using `panel.to_dataframe()`, compute for each `relative_horizon` the share of rows where the divergence is positive. Explain whether the share changes with horizon, and say what would have to be true of the forward curve for the share to stay near one half.
3. The row for 30 June 2023 and delivery in September 2023 has an empty settlement. Explain why `align` clears settlement values on rows whose relative horizon is greater than zero, and say what would go wrong for a backtest if it did not.
4. Pick three delivery months with complete cohorts. For each, compute the mean divergence at horizon zero and at horizon six, and state how many of the three show a smaller absolute value at horizon zero. Explain why one cohort is not enough to say anything about convergence.
5. Read the `assess_signal` source and identify where the observation date is used to restrict history. Write one sentence saying what the restriction guarantees and one sentence saying what it does not guarantee.

## Further reading

Chapter 104 repeats this loop on a smaller market with the three refusals made on purpose, Chapter 107 is an exploratory pass over a panel, and Chapter 106 shows how to score the signal with inference.
