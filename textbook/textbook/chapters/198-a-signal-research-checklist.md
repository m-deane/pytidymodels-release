# Chapter 109: A signal research checklist: choosing tools, failure modes and what to report

Chapters 104 to 108 each cover one step. This chapter puts them in order, says which tool answers which question, shows two failure modes by running them, and ends with what to report. Everything is synthetic or seeded and nothing here is investment advice.

## Learning Objectives

- Choose between the three-table path, the workflow bridge and the dashboard tab
- Order the steps of a signal study and say what each step can and cannot establish
- Recognise a perfect-looking IC built on a handful of cohorts and a missing settlement table
- Write a short, honest result statement

## Which path for which job

```mermaid
flowchart TD
    Q["What do you have?"] --> A{"Fair values from<br/>a table, with vintages?"}
    A -- "yes" --> A1["VintagedForecast + align()"]
    A -- "no" --> B{"A py-tidymodels workflow<br/>and point-in-time data?"}
    B -- "yes" --> B1["signals_from_workflow"]
    B -- "no" --> C{"Three CSVs and no code?"}
    C -- "yes" --> C1["dashboard Signals tab"]
    C -- "no" --> D["build the tables first"]
```

| You have | Use | Chapter |
|---|---|---|
| Fair values from a model run elsewhere, as a table with vintages | `VintagedForecast` + `ForwardCurve` + `Settlements` + `align()` | 193 |
| A py-tidymodels workflow and point-in-time driver data | `signals_from_workflow` (or `signals_from_workflow_set`) | 194 (and 76) |
| Three CSVs and no code | the dashboard Signals tab | 197 |
| Several hubs or products in one panel | `group_col` on the bridge, `assess=False`, then `assess_signal(..., group=...)` | 76 |
| Quarterly products | `target_period_format="Q"` | 76 |
| A vintage backtest of a model | `vintaged_forecast_from_backtest` | 76 |

## The order of a signal study

| Step | Question | Tools | Chapter |
|---|---|---|---|
| 1. Inputs | Is every value known at its observation date? | `from_dataframe` constructors, `frames_for`, look-ahead refusals | 193, 194 |
| 2. Panel | What did `align()` keep, drop and clear? | `alignment_report`, `summary()` | 193, 196 |
| 3. EDA | Where is the gap large, is it filled, how does it travel? | ranked tables, plots, cohorts | 196, 77 |
| 4. Carry and overlap | How much of the gap is curve slope, and how many cohorts are independent? | `carry_adjusted_divergence`, `n_eff` | 78, 195 |
| 5. Score | Does the gap predict the forward's move? | `signal_ic`, `convergence_hit_rate`, `inference=True` | 195 |
| 6. Assess | What does this month look like today? | `assess_signal`, `create_signal_report` | 193 |
| 7. Trade | Could a rule profit after costs, out of sample? | `simulate_trades`, `random_entry_baseline` | 195, 100 |

## Failure mode 1: a perfect IC from three cohorts

`signal_ic` returns a value whenever `n` is greater than 2. The block builds a panel with only five months of data and scores it.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from py_signals import (ForwardCurve, Settlements, VintagedForecast, align, simulate_trades,
                        default_trade_params, random_entry_baseline)
from py_signals.tidymodels import signal_ic, convergence_hit_rate, entry_exit_pairs

def make_panel(skill, carry=0.0, fwd_noise=0.3, seed=21, n_months=102):
    """Monthly synthetic market. `skill` scales how much of a persistent latent view the fair values carry; `carry` tilts the forward curve upward by that much per month ahead; `fwd_noise` is the sd of the transient noise in each forward quote."""
    rng = np.random.default_rng(seed)
    obs = pd.date_range("2016-01-01", periods=n_months, freq="MS")
    months = [d.to_period("M") for d in obs]
    view = np.zeros(n_months); spot = np.empty(n_months); spot[0] = 50.0
    for i in range(1, n_months):
        view[i] = 0.8 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.8 * view[i - 1] + rng.normal(0, 1.0)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for h in range(0, 7):
            p = str(months[i] + h)
            fwd.append(dict(observation_date=d, target_period=p, forward_value=spot[i] + carry * h + rng.normal(0, fwd_noise)))
            fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=p,
                             fair_value=spot[i] + skill * view[i] + rng.normal(0, 0.4)))
    settle = [dict(settlement_period=str(m), settlement_value=spot[i] + rng.normal(0, 0.2)) for i, m in enumerate(months)]
    return align(
        VintagedForecast.from_dataframe(pd.DataFrame(fair), observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
        ForwardCurve.from_dataframe(pd.DataFrame(fwd), observation_date="observation_date", target_period="target_period", value_col="forward_value"),
        Settlements.from_dataframe(pd.DataFrame(settle), settlement_period="settlement_period", value_col="settlement_value"))
from py_signals import assess_signal

full = make_panel(skill=3.0)
d = full.to_dataframe()
short = d[d.observation_date < "2016-06-01"]
fair = short[["observation_date", "target_period", "fundamental_value", "data_vintage"]].rename(columns={"fundamental_value": "fair_value"})
forw = short[["observation_date", "target_period", "forward_value"]]
settle = d[(d.relative_horizon == 0) & (d.target_period < "2016-06")][["target_period", "settlement_value"]].rename(columns={"target_period": "settlement_period"})
panel = align(
    VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(forw, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    Settlements.from_dataframe(settle, settlement_period="settlement_period", value_col="settlement_value"))
print("panel rows:", panel.n_rows, "| forecast dates:", short.observation_date.nunique())
print(signal_ic(panel, horizon=2).round(3).to_string(index=False))
print(signal_ic(panel, horizon=2, inference=True).round(3).to_string(index=False))
res = assess_signal(panel, "2016-05")
print(res)
print("confidence:", res.confidence, "| warnings:", res.warnings)
```

```text
panel rows: 35 | forecast dates: 5
group    metric  value  n  horizon
  all signal_ic    1.0  3        2
group    metric  value  n  horizon  p_value  conf_low  conf_high  n_eff
  all signal_ic    1.0  3        2      0.0       NaN        NaN    1.5
AssessmentResult(2016-05 M+0 no_trade/insufficient_data conv_prob=0.14)
confidence: Confidence.INSUFFICIENT_DATA | warnings: ['Limited historical data (0 similar observations, 0 cohorts)', 'Very close to settlement - limited time for convergence', 'Pooled-constant forecast is poorly calibrated (ECE=0.14).']
```

An IC of 1.0 on `n` = 3 is the arithmetic of three ranks, not skill. The assessment says so in its own way: its confidence is `insufficient_data`. The inference columns do not rescue it: `n_eff` is 1.5, the interval is `NaN` and the `p_value` prints as 0.0, none of which is usable. Always print `n` (and `n_eff`) next to a metric, and refuse to report a statistic below a cohort count you fixed in advance.

![Box plots of the rank IC at M+2 for a market with no skill, by number of months in the panel (6, 8, 12, 24, 48, 102). The spread narrows from about -0.8 to 1.0 at 6 months to about -0.2 to 0.2 at 102.](../images/ch198_ic_vs_cohort_count.png)

*Rank IC from `signal_ic` on a synthetic market with no skill and clean forwards, 40 seeds for each panel length.*

## Failure mode 2: no settlements

Without a settlements table the panel still builds, the IC is still computed (it uses the forward's own M+0 observation, not the settlement), and the assessment reports no history to learn from.

```python
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from py_signals import (ForwardCurve, Settlements, VintagedForecast, align, simulate_trades,
                        default_trade_params, random_entry_baseline)
from py_signals.tidymodels import signal_ic, convergence_hit_rate, entry_exit_pairs

def make_panel(skill, carry=0.0, fwd_noise=0.3, seed=21, n_months=102):
    """Monthly synthetic market. `skill` scales how much of a persistent latent view the fair values carry; `carry` tilts the forward curve upward by that much per month ahead; `fwd_noise` is the sd of the transient noise in each forward quote."""
    rng = np.random.default_rng(seed)
    obs = pd.date_range("2016-01-01", periods=n_months, freq="MS")
    months = [d.to_period("M") for d in obs]
    view = np.zeros(n_months); spot = np.empty(n_months); spot[0] = 50.0
    for i in range(1, n_months):
        view[i] = 0.8 * view[i - 1] + rng.normal(0, 0.5)
        spot[i] = spot[i - 1] + 0.8 * view[i - 1] + rng.normal(0, 1.0)
    fair, fwd = [], []
    for i, d in enumerate(obs):
        for h in range(0, 7):
            p = str(months[i] + h)
            fwd.append(dict(observation_date=d, target_period=p, forward_value=spot[i] + carry * h + rng.normal(0, fwd_noise)))
            fair.append(dict(observation_date=d, data_vintage=d - pd.Timedelta(days=2), target_period=p,
                             fair_value=spot[i] + skill * view[i] + rng.normal(0, 0.4)))
    settle = [dict(settlement_period=str(m), settlement_value=spot[i] + rng.normal(0, 0.2)) for i, m in enumerate(months)]
    return align(
        VintagedForecast.from_dataframe(pd.DataFrame(fair), observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
        ForwardCurve.from_dataframe(pd.DataFrame(fwd), observation_date="observation_date", target_period="target_period", value_col="forward_value"),
        Settlements.from_dataframe(pd.DataFrame(settle), settlement_period="settlement_period", value_col="settlement_value"))
from py_signals import assess_signal

d = make_panel(skill=3.0).to_dataframe()
fair = d[["observation_date", "target_period", "fundamental_value", "data_vintage"]].rename(columns={"fundamental_value": "fair_value"})
forw = d[["observation_date", "target_period", "forward_value"]]
panel = align(
    VintagedForecast.from_dataframe(fair, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(forw, observation_date="observation_date", target_period="target_period", value_col="forward_value"))
print([line for line in panel.summary().splitlines() if "Settle" in line or "Pending" in line])
print(signal_ic(panel, horizon=2).round(3).to_string(index=False))
res = assess_signal(panel, "2016-05")
print(res)
print("confidence:", res.confidence, "| convergence_probability:", res.to_dict()["convergence_probability"])
```

```text
['Settlement Coverage:', '  Settled: 0 (0.0%)', '  Pending: 714 (100.0%)']
group    metric  value   n  horizon
  all signal_ic  0.576 100        2
AssessmentResult(2016-05 M+0 no_trade/insufficient_data conv_prob=0.50)
confidence: Confidence.INSUFFICIENT_DATA | convergence_probability: 0.5
```

The IC is 0.576 on 100 cohorts, identical to the informative market in Chapter 106, so the IC does not depend on the settlement table. What changes is the assessment: `insufficient_data` confidence and a convergence probability of exactly 0.5, the value a Beta posterior with no cohorts returns. A settlement table is not optional for an assessment, even though it is optional for the IC.

## What to report

A short result statement carries the numbers a reader needs to judge it. For the dashboard sample tables the facts from Chapters 105 and 106 give:

> On the bundled synthetic tables, a linear fair-value model refit at each of the last 24 forecast dates scores `signal_ic` -0.031 and `convergence_hit_rate` 0.565 over 23 cohorts at horizon 1. Over 76 forecast dates the IC is 0.049 to 0.245 across horizons 1 to 4, with block-bootstrap intervals that all include zero (horizon 4: 0.245, [-0.062, 0.524], 18 effective cohorts). No rank skill is demonstrated. The hit rate reaches 0.639 at horizon 4 (p 0.024) without a matching IC; that was not explained, and carry was not checked.

| Include | Because |
|---|---|
| inputs and vintage rule | the reader cannot see the look-ahead guard |
| `n`, `n_eff`, horizon and window | overlap and sample size set the meaning of every metric |
| interval or p-value from the block bootstrap | a point estimate has no scale |
| what was tried (horizons, windows, models) | the multiple-looks problem |
| what was not checked | carry, regime changes, costs on your market |
| the synthetic or real label | a synthetic result says nothing about a market |

## Pros and cons of the whole approach

| Pros | Cons |
|---|---|
| Point-in-time discipline is built in: vintages are checked and settlement values are cleared before their month ends | The checks verify the stamps, not whether the stamps are true |
| Metrics come with overlap-aware inference | Cohorts are few (one per delivery month), so intervals are wide |
| One panel feeds assessment, plots, metrics and trades | A hit rate and a trade profit can both be produced by carry or forward-quote noise (Chapter 106) |
| Same code in Python and in the dashboard | The dashboard covers a subset |

## Summary

- Pick the path by what you have: a table of fair values, a workflow, or three CSVs.
- Study in order: inputs, panel, EDA, carry and overlap, scores, assessment, trades.
- A metric without `n` and an interval is not a result.
- A settlement table is needed for the assessment, not for the IC.
- Write down what was not checked.

## Exercises

1. Run the first failure-mode block with `d.observation_date < "2017-01-01"`. At what `n` does the IC stop being 1.0, and how does `confidence` change?
2. Add a settlements table covering only the last six months to the second block. What does the assessment say now?
3. Write the result statement for the Chapter 106 "informative fair values" scenario.

## Related chapters

Chapters 104 to 108 (this block), Chapter 99 (grouped, quarterly, backtest inputs), Chapter 101 (carry and overlap), Chapter 103 (trade simulator).
