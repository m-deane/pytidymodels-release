# Chapter 106: Evaluating a signal: IC, hit rate, inference and trade simulation

A fair-value gap is only a signal if prices later move toward it more often than chance, by an amount that survives the overlap in the data and the cost of trading it. This tutorial scores a signal four ways, in the order you would want to trust them: rank IC, hit rate, overlap-aware inference, and a trade simulation with a random-entry baseline. To know whether the scores can tell skill from none, it uses seeded markets whose answer is known. Everything is synthetic and nothing here is investment advice.

## Learning Objectives

- Say what `signal_ic` and `convergence_hit_rate` measure, and what `n` and `n_eff` count
- Read `p_value`, `conf_low` and `conf_high` from `inference=True` and know why they come from a block bootstrap
- Tell apart four markets with the same tools: informative fair values, no skill with clean forwards, no skill with noisy forwards, and no skill with a forward-curve carry
- Reproduce `signal_ic` by hand from `entry_exit_pairs`
- Run `simulate_trades` on a tuning slice and a holdout slice and compare with `random_entry_baseline`
- Apply the same scoring to the dashboard sample tables and state what it does and does not show

## The four questions

| Question | Tool | Answer it gives | Where it can mislead |
|---|---|---|---|
| Do bigger gaps precede bigger forward moves toward fair value? | `signal_ic` | rank correlation between the entry divergence and the forward's later move to M+0 | needs enough independent cohorts; noisy forward quotes inflate it |
| Does the forward move the way the gap points? | `convergence_hit_rate` | share of cohorts that moved in the direction of the divergence | a persistent curve slope (carry) makes it high with no skill |
| Is that more than chance, given overlap? | `inference=True` | block-bootstrap `p_value`, interval, `n_eff` | a short sample still gives wide intervals |
| Could a rule make money from it after costs? | `simulate_trades`, `random_entry_baseline` | a ledger and a comparison with random entries | few trades on the holdout; a random baseline is a weak null |

Both metrics score each `(group, target_period)` cohort once: the earliest observation at M+`horizon`, and the forward's latest M+0 observation. Neither needs the settlement table; the settlement matters for the assessment and the trade simulation.

## A scenario lab with a known answer

The generator makes a monthly market (102 observation months, delivery 0 to 6 months ahead). A persistent latent view drives the spot price. Fair values equal spot plus `skill` times the view plus noise; forwards equal spot plus `carry` per month ahead plus `fwd_noise` noise. Four settings:

| Scenario | `skill` | `carry` | `fwd_noise` | What it represents |
|---|---|---|---|---|
| informative fair values | 3.0 | 0 | 0.3 | the model sees something the curve does not |
| no skill, clean forwards | 0 | 0 | 0 | a true null |
| no skill, noisy forwards | 0 | 0 | 0.3 | fair values are noise, forward quotes jitter |
| no skill, 0.3 carry | 0 | 0.3 | 0 | fair values are noise, the curve slopes up |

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

SCENARIOS = {
    "informative fair values": dict(skill=3.0),
    "no skill, clean forwards": dict(skill=0.0, fwd_noise=0.0),
    "no skill, noisy forwards": dict(skill=0.0),
    "no skill, 0.3 carry": dict(skill=0.0, carry=0.3, fwd_noise=0.0),
}
rows = []
for name, kw in SCENARIOS.items():
    panel = make_panel(**kw)
    ic = signal_ic(panel, horizon=2, inference=True).iloc[0]
    hr = convergence_hit_rate(panel, horizon=2, inference=True).iloc[0]
    rows.append(dict(scenario=name, ic=ic.value, ic_p=ic.p_value, ic_low=ic.conf_low, ic_high=ic.conf_high,
                     n=int(ic.n), n_eff=ic.n_eff, hit=hr.value, hit_p=hr.p_value))
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

```text
                scenario    ic  ic_p  ic_low  ic_high   n  n_eff  hit  hit_p
 informative fair values 0.576 0.000   0.395    0.700 100   50.0 0.72  0.000
no skill, clean forwards 0.129 0.155  -0.053    0.302 100   50.0 0.53  0.582
no skill, noisy forwards 0.230 0.012   0.060    0.410 100   50.0 0.61  0.025
     no skill, 0.3 carry 0.129 0.155  -0.053    0.302 100   50.0 0.73  0.000
```

![Two panels for the four synthetic markets at M+2. Left: rank IC with its block-bootstrap interval, about 0.58 for informative fair values and 0.13 to 0.23 for the three null markets, with the interval of the clean null and carry nulls spanning zero. Right: hit rate with interval, 0.72 informative, 0.53 clean null, 0.61 noisy forwards, 0.73 carry null, against a chance line at 0.5.](../images/ch195_scenario_ic_and_hit.png)

*`signal_ic` and `convergence_hit_rate` with `inference=True` on the four seeded markets above (seed 21, 102 months).*

Read the table row by row.

- The informative market has an IC of 0.576 whose interval stays well above zero. It is much larger than any null row, and its interval does not overlap the clean null's. (The noisy-forward row also clears 5 percent on both metrics, as the next bullets explain.)
- The clean null has an IC of 0.129 with an interval that includes zero (p about 0.16) and a hit rate near one half. That is what no skill looks like on 100 cohorts: not zero, but indistinguishable from it.
- The noisy-forward null has a positive IC with p about 0.012. Fair values are pure noise here, so this is not skill. Divergence is fair value minus forward, and the move is the forward's change; both contain the forward's own noise with opposite sign, so they correlate mechanically. Transient noise in a forward quote looks like convergence. If you can trade that noise it is a real effect, but it is not evidence that the fundamental model is right.
- The carry null leaves the IC unchanged from the clean null (the rank order of gaps does not change) but lifts the hit rate to about 0.73 with p near zero. A forward curve that slopes up by 0.3 a month makes the gap negative and the forward roll down, so direction is predicted without any skill. A hit rate on its own cannot separate this from skill; Chapter 101 shows how to take carry out of the gap.

`n` is 100 cohorts and `n_eff` is 50. A cohort scored at M+2 spans two months, so neighbouring cohorts share part of their move and the pairs are serially dependent. `n_eff` is the effective number of independent cohorts, and the interval and `p_value` come from a stationary block bootstrap with mean block length `max(1, horizon)` instead of an i.i.d. test.

## Is the bootstrap p-value any different from a naive one?

Compute the naive Spearman test on the same pairs and set it beside the library's.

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
from scipy import stats

SCENARIOS = {
    "informative fair values": dict(skill=3.0),
    "no skill, clean forwards": dict(skill=0.0, fwd_noise=0.0),
    "no skill, noisy forwards": dict(skill=0.0),
    "no skill, 0.3 carry": dict(skill=0.0, carry=0.3, fwd_noise=0.0),
}
rows = []
for name, kw in SCENARIOS.items():
    panel = make_panel(**kw)
    pairs = entry_exit_pairs(panel, horizon=2)
    naive = stats.spearmanr(pairs["divergence"], pairs["move"])
    lib = signal_ic(panel, horizon=2, inference=True).iloc[0]
    rows.append(dict(scenario=name, pairs=len(pairs), n_from_signal_ic=int(lib.n),
                     ic_by_hand=naive.statistic, ic_library=lib.value,
                     naive_p=naive.pvalue, block_bootstrap_p=lib.p_value))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print()
print(entry_exit_pairs(make_panel(skill=3.0), horizon=2).head(4).round(3).to_string(index=False))
```

```text
                scenario  pairs  n_from_signal_ic  ic_by_hand  ic_library  naive_p  block_bootstrap_p
 informative fair values    100               100      0.5756      0.5756   0.0000             0.0005
no skill, clean forwards    100               100      0.1289      0.1289   0.2013             0.1554
no skill, noisy forwards    100               100      0.2299      0.2299   0.0214             0.0120
     no skill, 0.3 carry    100               100      0.1289      0.1289   0.2013             0.1554

group target_period  divergence   move
  all       2016-03       0.383  3.782
  all       2016-04       0.374  0.336
  all       2016-05      -1.936 -2.966
  all       2016-06      -2.057 -1.570
```

The first two numeric columns agree, so `signal_ic` is the plain Spearman correlation of the `(divergence, move)` pairs that `entry_exit_pairs` returns: `len(pairs)` equals `n`. The two p-values do not move in one direction: the bootstrap p-value is larger than the naive one on the informative market (0.0005 against 0.0000) and smaller on the clean null (0.155 against 0.201) and on the noisy-forward null (0.012 against 0.021). The bootstrap is not "always more conservative" in this lab; its purpose is to avoid an assumption of independent pairs that does not hold, and its `n_eff` and interval make the overlap visible. With 100 cohorts and one seed, do not read much into any single gap; I have not repeated the comparison over many seeds.

## IC and hit rate by horizon

Entry horizon is a choice, and so is the claim. The next block scores the informative market and the clean null at horizons 1 to 4.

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

rows = []
for name, kw in {"informative": dict(skill=3.0), "clean null": dict(skill=0.0, fwd_noise=0.0)}.items():
    panel = make_panel(**kw)
    for h in (1, 2, 3, 4):
        ic = signal_ic(panel, horizon=h, inference=True).iloc[0]
        hr = convergence_hit_rate(panel, horizon=h, inference=True).iloc[0]
        rows.append(dict(market=name, horizon=h, n=int(ic.n), n_eff=ic.n_eff, ic=ic.value, ic_p=ic.p_value,
                         hit=hr.value, hit_p=hr.p_value))
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

```text
     market  horizon   n  n_eff     ic  ic_p   hit  hit_p
informative        1 101  101.0  0.521 0.000 0.723  0.000
informative        2 100   50.0  0.576 0.000 0.720  0.000
informative        3  99   33.0  0.635 0.000 0.768  0.000
informative        4  98   24.5  0.630 0.000 0.684  0.001
 clean null        1 101  101.0  0.023 0.817 0.574  0.136
 clean null        2 100   50.0  0.129 0.155 0.530  0.582
 clean null        3  99   33.0  0.168 0.095 0.596  0.039
 clean null        4  98   24.5 -0.177 0.055 0.378  0.014
```

`n_eff` falls as the horizon grows because longer cohorts overlap more. Scoring four horizons and reporting the best one is a multiple-comparison problem. The clean null here has no skill at all, yet its hit rate has a p-value of 0.039 at horizon 3 and 0.014 at horizon 4 (where the hit rate is 0.378, below one half), and its IC p-value at horizon 4 is 0.055. One p-value below 0.05 among several looks is not surprising. State the horizon before the run, or correct for the number of horizons looked at.

## Trade simulation and the random-entry baseline

`default_trade_params(panel, entry_horizon=...)` proposes a threshold (one standard deviation of the divergence on the tuning slice) and a cost (5 percent of the settlement standard deviation on that slice), and returns the cut date `tuning_cutoff`. `simulate_trades` then runs the rule on a date range, and `random_entry_baseline` asks how often random targets and random directions with the same number of trades, exits, stop and cost do as well. Chapter 103 covers the simulator in depth; the point here is to score it on the informative market and the clean null, on the tuning slice and on the holdout slice.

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

rows = []
for name, kw in {"informative": dict(skill=3.0), "clean null": dict(skill=0.0, fwd_noise=0.0)}.items():
    panel = make_panel(**kw)
    tp = default_trade_params(panel, entry_horizon=2)
    cut = tp["tuning_cutoff"]
    dates = sorted(panel.to_dataframe().observation_date.unique())
    slices = {"tuning": (dates[0], cut), "holdout": (cut + pd.Timedelta(days=1), dates[-1])}
    for label, rng in slices.items():
        res = simulate_trades(panel, 2, tp["entry_threshold"], cost_per_trade=tp["cost_per_trade"], entry_date_range=rng)
        base = random_entry_baseline(res, n_sims=1000, seed=0)
        rows.append(dict(market=name, slice=label, threshold=tp["entry_threshold"], trades=res.metrics["n_trades"],
                         total_pnl=res.metrics["total_pnl"], hit_rate=res.metrics["hit_rate"],
                         baseline_mean=base["baseline_mean"], baseline_p=base["p_value"]))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\ncut date:", cut.date(), "| rule assumptions:")
for line in tp["assumptions"]:
    print(" -", line)
```

```text
     market   slice  threshold  trades  total_pnl  hit_rate  baseline_mean  baseline_p
informative  tuning      2.084      22     31.162     0.864         -5.810       0.001
informative holdout      2.084       2      2.568     1.000         -0.544       0.039
 clean null  tuning      0.356      22     -0.596     0.545         -5.155       0.217
 clean null holdout      0.356       9      3.626     0.778         -2.314       0.017

cut date: 2022-04-01 | rule assumptions:
 - entry_threshold = 1 std of divergence on the tuning slice
 - cost_per_trade = 5% of settlement std on the tuning slice
 - exit_fraction = 0.5 of entry divergence closed
 - stop_multiple = 2.0 x entry divergence
 - slippage_frac = 0 of entry divergence
```

What the table does and does not show:

- On the informative market the tuning slice has 22 trades and a total profit of 31.2, against a random baseline whose mean is negative. The holdout slice has only 2 trades. A profit of 2.6 on two trades is not evidence; the count of trades is the first column to read.
- On the clean null the tuning slice makes about nothing (total -0.6, baseline p 0.22), as it should. The holdout slice has 9 trades with a profit of 3.6 and a baseline p-value of 0.017. That looks significant and the market has no skill in it. The random baseline draws random directions, which on average lose after costs, so it is an easy bar; beating it shows the rule is better than random, not that the signal is real. Judge the holdout alongside the IC and its interval, and on more than a handful of trades.
- `default_trade_params` fixes the threshold on the tuning slice only; the holdout uses the same threshold, which is why the threshold column repeats within a market.

## The same scoring on the dashboard sample tables

The three sample tables from Chapter 105 give a market with real structure (stocks drive a spread) but unknown ground truth. The block scores the linear fair-value model over the last 76 and the last 46 forecast dates at horizons 1 to 4 with inference on.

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

for start in (30, 60):
    r = signals_from_workflow(WF, VINTAGES[start:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                              product_type="spread", restrict_forwards=True, assess=False,
                              horizons=(1, 2, 3, 4), inference=True)
    print(f"last {len(VINTAGES[start:])} forecast dates (from {VINTAGES[start].date()})")
    print(r.metrics.drop(columns="group").round(3).to_string(index=False))
    print()
```

```text
last 76 forecast dates (from 2020-07-01)
              metric  value  n  horizon  p_value  conf_low  conf_high  n_eff
           signal_ic  0.049 75        1    0.692    -0.196      0.307 75.000
convergence_hit_rate  0.547 75        1    0.412     0.440      0.667 75.000
           signal_ic  0.158 74        2    0.281    -0.161      0.434 37.000
convergence_hit_rate  0.595 74        2    0.122     0.473      0.716 37.000
           signal_ic  0.192 73        3    0.187    -0.094      0.454 24.333
convergence_hit_rate  0.589 73        3    0.172     0.466      0.712 24.333
           signal_ic  0.245 72        4    0.096    -0.062      0.524 18.000
convergence_hit_rate  0.639 72        4    0.024     0.528      0.750 18.000

last 46 forecast dates (from 2023-01-01)
              metric  value  n  horizon  p_value  conf_low  conf_high  n_eff
           signal_ic -0.075 45        1    0.650    -0.373      0.253 45.000
convergence_hit_rate  0.556 45        1    0.418     0.400      0.689 45.000
           signal_ic  0.099 44        2    0.668    -0.335      0.501 22.000
convergence_hit_rate  0.659 44        2    0.066     0.500      0.795 22.000
           signal_ic  0.197 43        3    0.375    -0.307      0.601 14.333
convergence_hit_rate  0.698 43        3    0.008     0.558      0.837 14.333
           signal_ic  0.234 42        4    0.312    -0.210      0.682 10.500
convergence_hit_rate  0.667 42        4    0.032     0.524      0.810 10.500
```

Across both windows the IC has an interval that includes zero at every horizon, so there is no demonstrated rank skill. The hit rate at horizon 3 and 4 is above one half with a small p-value in some rows, while the IC is not. Given the carry lesson above, that pattern is a prompt to check whether the forward curve's slope explains the hit rate before believing it; I did not run that check on these tables, so I cannot say what causes it. Window choice also matters: the two windows give different estimates, and the shorter one has fewer effective cohorts.

## A reporting checklist

| Report | Why |
|---|---|
| the horizon and why it was chosen before the run | avoids picking the best of several looks |
| `n` and `n_eff` | the overlap is part of the result |
| the IC with its interval, not just a star | the interval is what separates 0.13 from 0.58 |
| hit rate next to IC | a hit rate without a matching IC points at carry or noise |
| trade count and the slice | a holdout with 2 trades is an anecdote |
| the baseline and what it is | a random-direction baseline is an easy bar |

## Summary

- `signal_ic` is a Spearman correlation of `entry_exit_pairs`; `convergence_hit_rate` is the share of cohorts that moved in the direction of the divergence.
- `inference=True` replaces an i.i.d. test with a block bootstrap and reports `n_eff`.
- The lab shows three ways to get a positive reading with no skill: finite-sample noise, noisy forward quotes and carry.
- A trade simulation needs a tuning slice, a holdout slice, a trade count and a baseline that is not the only evidence.
- On the sample tables, the linear model shows no demonstrated IC.

## Exercises

1. Change `seed` in `make_panel` to 5, 6 and 7 and rerun the scenario table. How often does "no skill, clean forwards" give an IC p-value below 0.05?
2. Set `skill=1.0`. At what `n_months` does the IC interval stop including zero?
3. Run the horizon table with `horizon` up to 6 and watch `n_eff`.
4. In the trade block, double the threshold on the informative market. What happens to the trade count on each slice?

## Related chapters

Chapter 101 (carry, half-life, overlap), Chapter 102 (rank IC across dates), Chapter 103 (trade simulator), Chapter 104 (panels), Chapter 105 (the bridge), Chapter 108 (dashboard), Chapter 109 (checklist).
