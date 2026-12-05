# Chapter 103: Simulating trades from a signal panel

Chapters 94 to 98 built a divergence panel with `align()` and asked whether the gap between a fair value and a forward price closes by settlement. Chapter 101 reduced that question to one pair per target month with `entry_exit_pairs` and scored the pairs with `signal_ic`. This chapter adds the next layer: a small trade simulator, `simulate_trades`, that turns the same panel into a ledger of entries and exits with a stop, a cost and a profit figure, and a null, `random_entry_baseline`, to compare the ledger against.

Use it when a rank correlation is not enough and you want to know what an entry threshold, an exit rule and a cost do to the result. It is a signal assessment tool. The module's own docstring calls it "a small, point-in-time trade simulator" and says its default parameters "are ASSUMPTIONS, not market facts". It holds one position per target month, marks it once a month, and knows nothing about position size, capital, margin or liquidity. The simulator's source does not present its output as a portfolio backtest or as a recommendation to trade, and this chapter does not either.

## Learning Objectives

- Build a monthly fair-value-versus-forward panel with `align()` in the shape the simulator needs
- State the entry rule, the three exit rules and the profit formula of a simulated trade, and where `default_trade_params` gets each default
- Run `simulate_trades` and read every column of the ledger and every metric
- Split as-of dates with `split_as_of_dates`, choose a threshold on the tuning slice only, and score it on the holdout
- Compare a result with `random_entry_baseline`, and know what its seed and number of draws change
- Relate the ledger to `entry_exit_pairs`, and recognise the deprecated aliases and the errors a bad panel raises

## A monthly panel

The simulator works on the long frame behind a `DivergencePanel`. For each target month it looks up the row at the entry horizon and then one row per later horizon, so it needs exactly one row per target month and horizon. The panels in Chapter 94 are daily. This one is monthly: one as-of date at each month end, with a fair value and a forward price for the delivery months zero to four months ahead. The market follows the design of Chapter 94 at monthly steps. A latent view has a persistence of 0.7. Spot is a random walk whose drift follows the view. The fair value is spot plus three times the view plus noise, so the fundamental model sees something the forward does not. The forward is spot plus a small noise, and the forward for the delivery month itself equals spot. The settlement of each month is the spot at its month end.

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import (
    AlignmentError, ForwardCurve, Settlements, TidySignalsError, TradeAction, TradeResult,
    VintagedForecast, align, default_trade_params, random_entry_baseline, simulate_trades,
    split_as_of_dates,
)
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)


def make_market(seed=100, view_k=3.0):
    rng = np.random.default_rng(seed)
    obs = pd.period_range("2016-01", "2023-12", freq="M").to_timestamp(how="end").normalize()
    n = len(obs)
    view, spot = np.zeros(n), np.full(n, 50.0)
    for i in range(1, n):
        view[i] = 0.7 * view[i - 1] + rng.normal(0, 1.0)
        spot[i] = spot[i - 1] + 0.8 * view[i - 1] + rng.normal(0, 1.5)
    fair, fwd, settle = [], [], []
    for i, d in enumerate(obs):
        p0 = d.to_period("M")
        settle.append({"settlement_period": str(p0), "settlement_value": spot[i]})
        for h in range(0, 5):
            key = {"observation_date": d, "target_period": str(p0 + h)}
            fwd.append({**key, "forward_value": spot[i] + (rng.normal(0, 0.3) if h else 0.0)})
            fair.append({**key, "data_vintage": d - pd.Timedelta(days=2),
                         "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.8)})
    return pd.DataFrame(fair), pd.DataFrame(fwd), pd.DataFrame(settle)


fair_df, fwd_df, settle_df = make_market()
keys = {"observation_date": "observation_date", "target_period": "target_period"}
fundamentals = VintagedForecast.from_dataframe(
    fair_df, value_col="fair_value", data_vintage="data_vintage", **keys)
forwards = ForwardCurve.from_dataframe(fwd_df, value_col="forward_value", **keys)
settlements = Settlements.from_dataframe(
    settle_df, settlement_period="settlement_period", value_col="settlement_value")
panel = align(fundamentals, forwards, settlements=settlements, compute_divergence="simple")
frame = panel.to_dataframe()
print(panel.n_rows, panel.horizons, len(panel.target_periods))
print(frame.columns.tolist())
one = frame[frame["target_period"] == "2016-10"].drop(columns="data_vintage")
print(one.round(3).to_string(index=False))
```

```text
480 [0, 1, 2, 3, 4] 100
['observation_date', 'target_period', 'fundamental_value', 'data_vintage', 'forward_value', 'relative_horizon', 'settlement_value', 'divergence']
observation_date target_period  fundamental_value  forward_value  relative_horizon  settlement_value  divergence
      2016-06-30       2016-10             57.102         53.437                 4               NaN       3.665
      2016-07-31       2016-10             62.865         53.559                 3               NaN       9.306
      2016-08-31       2016-10             62.955         57.993                 2               NaN       4.962
      2016-09-30       2016-10             62.224         60.298                 1               NaN       1.927
      2016-10-31       2016-10             58.682         60.473                 0            60.473      -1.791
```

The panel has 480 rows: 96 month ends times five horizons. The five rows printed are one cohort, the delivery month October 2016, seen from four months out down to settlement. The settlement value sits only on the horizon-zero row. Keep this cohort in mind, because the simulator trades it below. The simulator reads six columns: `target_period`, `observation_date`, `relative_horizon`, `forward_value`, `settlement_value`, and `divergence` (computed as `fundamental_value - forward_value` when the column is absent). A `group` column is optional. Without one, every row belongs to a group named `"all"`.

## What a trade is here

The rules come from the docstring of `py_signals/analysis/trading.py` and the code beneath it.

- **One position per group and target month.** It is entered at `entry_horizon` months before settlement, at that row's forward price, and only when `abs(divergence) > entry_threshold`. The comparison is strict. The position is long (`direction` 1) when the fair value is above the forward, and short (`direction` -1) otherwise.
- **Monthly marks.** At each later horizon the forward price is the only thing observed. The favourable move is `direction * (forward - entry forward)`.
- **Three exits, tested in this order at each mark.** A stop when the move is at or below `-stop_multiple` times the entry `abs(divergence)`. A convergence exit when the move is at or above `exit_fraction` times the entry `abs(divergence)`. If neither happens at any mark, the position is closed at the settlement value. The stop is tested first, which the docstring calls conservative.
- **Profit.** `gross_pnl = direction * (exit_price - entry_price)` and `net_pnl = gross_pnl - cost_per_trade`. `slippage_frac` times the entry `abs(divergence)` is added against you at the entry fill and at a stop or convergence fill. A settlement exit takes no slippage.
- **Incomplete targets are not traded.** A target with a missing later mark, a missing settlement or a missing entry divergence is counted in `skipped_incomplete`.

```mermaid
flowchart TD
    E["entry at entry_horizon<br/>abs(divergence) > threshold"] --> M["next monthly mark"]
    M --> S{"move <= -stop_multiple x entry gap?"}
    S -- "yes" --> SX["stop exit"]
    S -- "no" --> C{"move >= exit_fraction x entry gap?"}
    C -- "yes" --> CX["convergence exit"]
    C -- "no" --> L{"another mark before settlement?"}
    L -- "yes" --> M
    L -- "no" --> SE["settlement exit"]
```

The October 2016 cohort above shows the rule at a three-month entry. The divergence on 31 July is 9.306, so the position is long from 53.559 and the convergence level is 53.559 + 0.5 x 9.306 = 58.212. The August forward of 57.993 is below it. The September forward of 60.298 is above it, so the trade exits there, one month before settlement.

## Where the defaults come from

`simulate_trades(panel, entry_horizon, entry_threshold, cost_per_trade=0.0, exit_fraction=0.5, stop_multiple=2.0, slippage_frac=0.0, entry_date_range=None)` has no default for the horizon or the threshold. `default_trade_params(panel, tuning_fraction=0.75, entry_horizon=None)` proposes a threshold and a cost scaled to the data.

```python
dp = default_trade_params(panel, entry_horizon=3)
print({k: round(v, 4) for k, v in dp.items() if isinstance(v, float)})
print(dp["tuning_cutoff"].date(), *dp["assumptions"], sep="\n  ")
tuning_rows = frame[frame["observation_date"] <= dp["tuning_cutoff"]]
h3 = tuning_rows[tuning_rows["relative_horizon"] == 3]
h0 = tuning_rows[tuning_rows["relative_horizon"] == 0]
print(round(h3["divergence"].std(ddof=1), 4), round(0.05 * h0["settlement_value"].std(ddof=1), 4))
print(round(default_trade_params(panel)["entry_threshold"], 4))
```

```text
{'entry_threshold': 3.945, 'cost_per_trade': 0.4682, 'exit_fraction': 0.5, 'stop_multiple': 2.0, 'slippage_frac': 0.0, 'tuning_fraction': 0.75}
2021-12-31
  entry_threshold = 1 std of divergence on the tuning slice
  cost_per_trade = 5% of settlement std on the tuning slice
  exit_fraction = 0.5 of entry divergence closed
  stop_multiple = 2.0 x entry divergence
  slippage_frac = 0 of entry divergence
3.945 0.4682
3.8327
```

Two of the values are computed and three are constants. The threshold is one sample standard deviation of the divergence, taken on the tuning slice and, because `entry_horizon=3` was given, on the three-month rows only. Without `entry_horizon` it uses every row with a horizon above zero, which gives 3.8327 here. The cost is 5% of the standard deviation of the settlement values observed in the tuning slice. The second-to-last output line reproduces both from the frame. The 5% cost, the half-closed exit and the two-times stop are placeholders to replace with figures you can defend for your market. The function labels all five as assumptions for that reason.

## Tuning dates and holdout dates

`split_as_of_dates(panel, tuning_fraction=0.75)` sorts the distinct as-of dates, takes the first `floor(n * tuning_fraction)` of them (at least one) as the tuning slice, and returns the last tuning date together with a boolean mask over the frame's rows.

```python
cutoff, tuning_mask = split_as_of_dates(panel)
first_date = frame["observation_date"].min()
last_date = frame["observation_date"].max()
tuning_range = (first_date, cutoff)
holdout_range = (cutoff + pd.Timedelta(days=1), last_date)
print(cutoff.date(), type(tuning_mask).__name__, int(tuning_mask.sum()), len(tuning_mask))
print(frame.loc[tuning_mask, "observation_date"].nunique(), frame.loc[~tuning_mask, "observation_date"].nunique())
print(split_as_of_dates(panel, tuning_fraction=0.5)[0].date())
```

```text
2021-12-31 Series 360 480
72 24
2019-12-31
```

Of the 96 as-of dates, 72 fall in the tuning slice and 24 in the holdout. The function returns a cut date and a row mask. It does not build two panels. To score a slice, pass the dates to `simulate_trades` as `entry_date_range=(start, end)`. Both ends are inclusive and the filter applies to the entry date. The marks and the settlement of a trade entered near the cutoff still come from the full panel, which is correct: they are observed after the entry, and the entry decision used nothing later than its own date.

## Running the simulator

This run scores the tuning slice with the default threshold and cost.

```python
thr, cost = dp["entry_threshold"], dp["cost_per_trade"]
tuned = simulate_trades(panel, entry_horizon=3, entry_threshold=thr, cost_per_trade=cost,
                        entry_date_range=tuning_range)
print(type(tuned).__name__, isinstance(tuned, TradeResult))
print(tuned.ledger.shape, tuned.n_candidates, tuned.skipped_incomplete)
left = ["group", "target_period", "entry_date", "exit_date", "entry_horizon", "exit_horizon", "direction"]
right = ["entry_divergence", "entry_price", "exit_price", "exit_reason", "gross_pnl", "cost", "net_pnl", "holding_months"]
print(tuned.ledger[left].head(3).to_string(index=False))
print(tuned.ledger[right].head(3).round(3).to_string(index=False))
print(tuned.ledger["exit_reason"].value_counts().to_dict())
print({k: round(v, 4) for k, v in tuned.metrics.items()})
print(tuned.summary().columns.tolist(), tuned.summary().shape, sorted(tuned.params))
```

```text
TradeResult True
(30, 15) 72 3
group target_period entry_date  exit_date  entry_horizon  exit_horizon  direction
  all       2016-05 2016-02-29 2016-05-31              3             0         -1
  all       2016-10 2016-07-31 2016-09-30              3             1          1
  all       2016-11 2016-08-31 2016-11-30              3             0          1
 entry_divergence  entry_price  exit_price exit_reason  gross_pnl  cost  net_pnl  holding_months
           -4.034       50.390      52.179  settlement     -1.790 0.468   -2.258               3
            9.306       53.559      60.298 convergence      6.738 0.468    6.270               2
            6.253       58.327      57.055  settlement     -1.272 0.468   -1.740               3
{'settlement': 18, 'convergence': 12}
{'n_trades': 30, 'total_pnl': 68.0235, 'mean_pnl': 2.2675, 'hit_rate': 0.8333, 'sharpe_per_trade': 0.9558, 'sharpe_monthly': 1.564, 'max_drawdown': 2.5423, 'avg_holding_months': 2.5667, 'trades_per_asof_month': 0.4167, 'skipped_incomplete': 3}
['metric', 'value'] (10, 2) ['cost_per_trade', 'entry_horizon', 'entry_threshold', 'exit_fraction', 'slippage_frac', 'stop_multiple']
```

The result is a `TradeResult`, a dataclass with five public fields. `ledger` has one row per trade taken. `metrics` is a dictionary of ten summary numbers. `params` holds the six rule parameters used. `n_candidates` counts the complete targets whose entry date is inside `entry_date_range`, traded or not. `skipped_incomplete` counts targets with an entry row but a missing mark, settlement or divergence. Here 72 targets were candidates and 30 of them had a divergence beyond the threshold. The ledger columns read as follows.

| Column | Meaning |
|---|---|
| `group`, `target_period` | The cohort traded |
| `entry_date`, `exit_date` | As-of dates of the entry row and of the exit mark (or the horizon-zero row) |
| `entry_horizon`, `exit_horizon` | Months to settlement at entry and at exit; `exit_horizon` 0 means held to settlement |
| `direction`, `entry_divergence` | 1 long or -1 short, and the signed divergence at entry |
| `entry_price`, `exit_price` | Forward at entry and the forward or settlement at exit, after slippage |
| `exit_reason` | `"stop"`, `"convergence"` or `"settlement"` |
| `gross_pnl`, `cost`, `net_pnl` | `direction * (exit_price - entry_price)`, the flat cost, and their difference |
| `holding_months` | `entry_horizon - exit_horizon` |

> **Note:** `skipped_incomplete` is counted over the whole panel and ignores `entry_date_range`. The three skipped targets here are January to March 2024, entered in the last three months of 2023 and never settled, and they are reported even though this run covers the tuning dates only. Targets with no row at the entry horizon at all, such as January to March 2016, are passed over without being counted.

The second row is the October 2016 cohort traced by hand earlier: long from 53.559, out at 60.298 by convergence after two months. The first row is a short that was held to settlement and lost, because the market settled at 52.179 against an entry of 50.390. The second-to-last output line is `metrics`. `summary()` returns the same ten numbers as a frame with the columns `metric` and `value`.

| Metric | How it is computed |
|---|---|
| `n_trades`, `total_pnl`, `mean_pnl`, `hit_rate` | Count, sum and mean of `net_pnl`, and the share of trades with `net_pnl > 0` |
| `sharpe_per_trade` | Mean over sample standard deviation of `net_pnl`, per trade, not annualised |
| `sharpe_monthly` | `net_pnl` summed by exit month, months without an exit filled with zero, mean over standard deviation times the square root of 12 |
| `max_drawdown` | Largest fall of cumulative `net_pnl` from its running peak (starting at zero), trades ordered by exit date |
| `trades_per_asof_month` | Trades divided by the number of distinct candidate entry dates |
| `avg_holding_months`, `skipped_incomplete` | Mean of `holding_months`, and the same count as the field |

All profit figures are in the price units of the panel, per one unit of the contract. There is no notional, no capital and no return on capital, so neither Sharpe figure is comparable with a fund's Sharpe ratio. Chapter 102 covers return-series metrics and the deflated Sharpe ratio for a series of strategy returns.

## Choosing the threshold in-sample

The threshold is a tuned parameter. If you try several and keep the best one, the best one's profit is biased upwards on the data you searched. The remedy is the one used for any hyperparameter (Chapter 25): search on the tuning dates, then score the single chosen value once on the holdout.

```python
rows = []
for mult in (0.0, 0.5, 1.0, 1.5, 2.0):
    row = {"mult": mult}
    for name, dates in (("tune", tuning_range), ("hold", holdout_range)):
        m = simulate_trades(panel, 3, mult * thr, cost_per_trade=cost, entry_date_range=dates).metrics
        row.update({f"{name}_n": m["n_trades"], f"{name}_total": round(m["total_pnl"], 2),
                    f"{name}_mean": round(m["mean_pnl"], 3)})
    rows.append(row)
grid = pd.DataFrame(rows)
print(grid.to_string(index=False))
best_mult = float(grid.loc[grid["tune_total"].idxmax(), "mult"])
print("chosen on tuning dates:", best_mult)
print("best on holdout dates: ", float(grid.loc[grid["hold_total"].idxmax(), "mult"]))
```

```text
 mult  tune_n  tune_total  tune_mean  hold_n  hold_total  hold_mean
  0.0      72       68.18      0.947      21       23.59      1.123
  0.5      44       78.78      1.791      13       15.02      1.155
  1.0      30       68.02      2.267       5        7.11      1.423
  1.5      15       42.93      2.862       2        6.38      3.188
  2.0       8       32.70      4.087       1        4.99      4.995
chosen on tuning dates: 0.5
best on holdout dates:  0.0
```

On the tuning dates the highest total profit is at half a standard deviation. That is the choice, and its holdout figure is 15.02 from 13 trades. The holdout column would have picked a different row. Reporting 23.59 as the out-of-sample result would be reporting a number selected on the holdout, which is no longer out-of-sample. The same care applies to `default_trade_params`: it computes the standard deviation on the tuning slice only, so its threshold does not see the holdout. The table also shows how thin the holdout is. With 24 holdout months, a threshold of one standard deviation leaves 5 trades and two standard deviations leaves 1. A mean over 5 trades is not evidence of much, and the next section puts a number on that.

![Left: total net P&L against the threshold multiple for tuning and holdout dates, with the trade count at each point. The tuning line peaks at 78.78 with 44 trades at 0.5 and the holdout line falls from 23.59 at 0 to 4.99 at 2. Right: cumulative net P&L by exit date for the two ledgers at 0.5, the tuning ledger rising to 78.78 by early 2022 and the holdout ledger to 15.02 by late 2023.](../images/ch100_threshold_grid_and_pnl.png)

Figure: the `grid` frame above, and the ledgers of the two runs at the chosen multiple of 0.5 (the `chosen` results of the next section). The dashed line is the row picked on the tuning dates; the holdout line peaks elsewhere.

## The null to beat

A positive total does not show that the signal chose well. A market that trended would reward any long position, and a generous exit rule can make most trades look good. `random_entry_baseline(result, n_sims=1000, seed=0)` answers a narrower question: with the same number of trades, the same exits, stop and cost, how often does picking targets and directions at random do as well? Each simulation draws as many targets as the ledger has trades, without replacement, from all the candidates of the run (not only those beyond the threshold), gives each a random direction, applies the result's own `params`, and records the total net profit.

```python
chosen = {
    name: simulate_trades(panel, 3, best_mult * thr, cost_per_trade=cost, entry_date_range=dates)
    for name, dates in (("tuning", tuning_range), ("holdout", holdout_range))
}
for name, res in chosen.items():
    base = random_entry_baseline(res, n_sims=1000, seed=0)
    print(name, res.metrics["n_trades"], res.n_candidates, {k: round(v, 4) for k, v in base.items()})
for kwargs in ({"seed": 1}, {"n_sims": 5000}):
    base = random_entry_baseline(chosen["holdout"], **kwargs)
    print(kwargs, round(base["baseline_mean"], 3), round(base["percentile"], 4), round(base["p_value"], 4))
```

```text
tuning 44 72 {'actual_total_pnl': 78.7844, 'baseline_mean': -28.4836, 'baseline_std': 19.5826, 'percentile': 1.0, 'p_value': 0.001, 'n_sims': 1000}
holdout 13 21 {'actual_total_pnl': 15.0189, 'baseline_mean': -7.4145, 'baseline_std': 9.6931, 'percentile': 0.992, 'p_value': 0.009, 'n_sims': 1000}
{'seed': 1} -7.529 0.987 0.014
{'n_sims': 5000} -7.836 0.9942 0.006
```

`actual_total_pnl` is the sum of `net_pnl` in the ledger. `baseline_mean` and `baseline_std` describe the random totals. `percentile` is the share of random totals strictly below the actual total, with ties counted half. `p_value` is `(number of random totals >= actual + 1) / (n_sims + 1)`. The baseline mean is negative because a random direction earns nothing on average and still pays the cost on every trade. On the holdout the actual total of 15.02 sits above 99.2% of the random totals, with a p-value of 0.009. On the tuning dates no random draw reached the actual total, but that figure belongs to the slice the threshold was chosen on, so read it as a description and not as a test. Compare runs on `percentile` and `p_value` and leave the raw difference aside. The p-value cannot go below `1 / (n_sims + 1)`, so 0.001 from 1,000 draws means "none of the draws". It does not measure a probability of one in a thousand. The last two lines show that the seed and the number of draws move the answer a little. `seed=0` is the default, so repeated calls agree. The seed goes to `np.random.default_rng`, so `seed=None` takes fresh entropy on each call. The baseline is a permutation-style check within one panel. It does not correct for the overlap between neighbouring cohorts that Chapter 101 handles with a block bootstrap, or for the number of thresholds you tried.

## How this relates to `entry_exit_pairs`

`entry_exit_pairs(panel, horizon)` (Chapter 101) returns one row per cohort with the divergence at entry and the forward's move from entry to the last horizon-zero observation. The simulator starts from the same cohorts. Switch off its extras, with a zero threshold, no early exit, no stop and no cost, and each trade's gross profit is the sign of the divergence times that move.

```python
from py_signals.tidymodels import convergence_hit_rate, entry_exit_pairs
pairs = entry_exit_pairs(panel, 3)
plain = simulate_trades(panel, 3, 0.0, exit_fraction=float("inf"), stop_multiple=float("inf"))
both = plain.ledger.merge(pairs, on=["group", "target_period"])
print(len(pairs), len(plain.ledger), plain.ledger["exit_reason"].unique().tolist())
print(bool(np.allclose(both["entry_divergence"], both["divergence"])),
      bool(np.allclose(both["gross_pnl"], np.sign(both["divergence"]) * both["move"])))
print(round(plain.metrics["hit_rate"], 4), round(float(convergence_hit_rate(panel, 3)["value"].iloc[0]), 4))
```

```text
93 93 ['settlement']
True True
0.6882 0.6882
```

The 93 pairs are the 93 trades, and the simulator's hit rate equals `convergence_hit_rate`. The equality holds on this panel because the horizon-zero forward equals the settlement value. On a panel where they differ, the simulator closes at `settlement_value` while the pairs use the last horizon-zero forward. So `signal_ic` and `convergence_hit_rate` score the pairs, and `simulate_trades` adds a threshold, a path-dependent exit, a stop, costs and a ledger on top of them.

## Costs, slippage and stops

Costs and slippage are supported, in a simple form. `cost_per_trade` is one flat amount per round trip in price units. `slippage_frac` is a fraction of the entry `abs(divergence)`, charged at the entry and at a stop or convergence exit. There is no bid-ask series, no cost that scales with size, no financing and no roll cost.

```python
for c, slip in ((0.0, 0.0), (cost, 0.0), (cost, 0.1), (cost, 0.25)):
    res = simulate_trades(panel, 3, thr, cost_per_trade=c, slippage_frac=slip)
    print(round(c, 3), slip, res.metrics["n_trades"], round(res.metrics["total_pnl"], 3), round(res.metrics["hit_rate"], 3))
tight = simulate_trades(panel, 3, thr, stop_multiple=0.25)
print(tight.ledger["exit_reason"].value_counts().sort_index().to_dict(), round(tight.metrics["total_pnl"], 3))
```

```text
0.0 0.0 35 91.526 0.8
0.468 0.0 35 75.137 0.8
0.468 0.1 35 44.383 0.743
0.468 0.25 35 -1.748 0.6
{'convergence': 14, 'settlement': 16, 'stop': 5} 81.865
```

Neither setting changes which trades are taken, because the entry rule reads the divergence only. The flat cost takes 0.468 from each of the 35 trades. Slippage of a quarter of the entry divergence removes the whole profit. A result that survives only at zero slippage is fragile, and this table is the quickest way to see it. The last line tightens the stop to a quarter of the entry divergence. Five trades now exit at a stop. With the default `stop_multiple=2.0` no trade on this panel was ever stopped, and monthly marks make stops coarse: a stop is tested once a month at the mark, never between marks, and it fills at that mark's forward, however far past the stop level it is.

## `TradeAction` is a different object

`TradeAction` is exported next to the simulator but belongs to `assess_signal` (Chapters 95 and 96). It is an enum with three members, and it is the simplified form of an assessment's nine-value `Recommendation`.

```python
from py_signals.assessment import assess_signal
print([(a.name, a.value) for a in TradeAction])
in_ledger = set(simulate_trades(panel, 3, thr).ledger["target_period"])
for target, as_of in (("2016-10", "2016-07-31"), ("2023-03", "2022-12-31")):
    rec = assess_signal(panel, target, as_of=as_of).recommendation
    print(target, rec.name, rec.trade_action, rec.direction.name, "in ledger:", target in in_ledger)
```

```text
[('TRADE', 'trade'), ('NO_TRADE', 'no_trade'), ('WAIT', 'wait')]
2016-10 NO_TRADE TradeAction.NO_TRADE NEUTRAL in ledger: True
2023-03 LONG TradeAction.TRADE LONG in ledger: True
```

The simulator does not consult `assess_signal`. Its entry rule is the threshold on the divergence and nothing else. The October 2016 cohort is in the ledger while the assessor, seeing only the data up to July 2016, returns `NO_TRADE`. The two are separate judgements of the same row, and `TradeAction` is a label on an assessment that the simulator never acts on.

## Deprecated keyword aliases

The first argument of the three panel-taking functions is `panel`, and it accepts a `DivergencePanel` or its `to_dataframe()` frame. Older code passed a frame by keyword as `panel_df=` (`simulate_trades`, `default_trade_params`) or `df=` (`split_as_of_dates`). Those names still work and warn. The block below passes each old name through a dictionary (`**old_name`), which is the same call as writing `panel_df=frame`.

```python
old_name = {"panel_df": frame}        # the keyword older code used
calls = (
    lambda: simulate_trades(**old_name, entry_horizon=3, entry_threshold=thr),
    lambda: default_trade_params(**old_name),
    lambda: split_as_of_dates(**{"df": frame}),
    lambda: simulate_trades(panel, **old_name, entry_horizon=3, entry_threshold=thr),
    lambda: split_as_of_dates(**old_name),
    lambda: simulate_trades(panel, 3, **dp),
)
for call in calls:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            call()
            print(caught[0].category.__name__, "|", caught[0].message)
        except TypeError as err:
            print("TypeError |", err)
```

```text
DeprecationWarning | simulate_trades(panel_df=...) is deprecated; pass panel= instead
DeprecationWarning | default_trade_params(panel_df=...) is deprecated; pass panel= instead
DeprecationWarning | split_as_of_dates(df=...) is deprecated; pass panel= instead
TypeError | simulate_trades() got both 'panel' and the deprecated 'panel_df'; pass only panel=
TypeError | split_as_of_dates() got an unexpected keyword argument 'panel_df'
TypeError | simulate_trades() got an unexpected keyword argument 'tuning_fraction'. Did you mean 'exit_fraction'?
```

Each function knows one old name only. `split_as_of_dates` never took `panel_df=`, so that spelling is an ordinary unexpected-keyword error. The last line shows that the dictionary from `default_trade_params` cannot be splatted into `simulate_trades`: it also carries `tuning_fraction`, `tuning_cutoff` and `assumptions`. Pass the values you want by name.

## Errors for a bad panel

Every exception the package defines inherits from `TidySignalsError`. Two branches matter here. `AlignmentError` is raised by `align()` when the panel cannot be built, and it carries a `details` dictionary. The simulator raises `ConfigurationError`, which also subclasses `ValueError`.

```python
shifted = ForwardCurve.from_dataframe(
    fwd_df.assign(observation_date=fwd_df["observation_date"] + pd.Timedelta(days=1)),
    value_col="forward_value", **keys)
bad_calls = {
    "no overlap": lambda: align(fundamentals, shifted),
    "horizon 0": lambda: simulate_trades(panel, 0, 1.0),
    "a list": lambda: simulate_trades([1, 2], 3, 1.0),
    "no forward": lambda: simulate_trades(frame.drop(columns="forward_value"), 3, 1.0),
    "no settlement": lambda: simulate_trades(frame.drop(columns="settlement_value"), 3, 1.0),
}
for label, call in bad_calls.items():
    try:
        call()
    except TidySignalsError as err:
        print(label, "|", type(err).__name__, isinstance(err, ValueError), "|", err)
        if isinstance(err, AlignmentError):
            print("   details:", sorted(err.details))
```

```text
no overlap | AlignmentError False | No matching rows found after alignment. Check that observation_date and target_period values overlap.
   details: ['fund_date_range', 'fund_periods', 'fwd_date_range', 'fwd_periods', 'how']
horizon 0 | ConfigurationError True | entry_horizon must be >= 1
a list | ConfigurationError True | panel must be a DivergencePanel or a DataFrame, got list
no forward | ConfigurationError True | panel is missing required columns: ['forward_value']
no settlement | ConfigurationError True | panel needs 'settlement_value' (non-null at relative_horizon 0)
```

Catching `TidySignalsError` covers both branches, as the loop shows. The third column says whether the error is also a `ValueError`. Two cases raise nothing from the package and need your attention instead.

```python
no_settle = align(fundamentals, forwards, compute_divergence="simple")
empty = simulate_trades(no_settle, 3, 1.0)
print(empty.metrics["n_trades"], empty.n_candidates, empty.skipped_incomplete)
print(random_entry_baseline(empty))
earlier = frame.assign(observation_date=frame["observation_date"] - pd.Timedelta(days=7))
two_per_month = pd.concat([frame, earlier], ignore_index=True)
try:
    simulate_trades(two_per_month, 3, 1.0)
except Exception as err:
    print(type(err).__name__, "|", err)
monthly = (two_per_month.sort_values("observation_date")
           .groupby(["target_period", "relative_horizon"], as_index=False).last())
print(simulate_trades(monthly, 3, thr).metrics["n_trades"])
```

```text
0 0 96
{'actual_total_pnl': 0.0, 'baseline_mean': nan, 'baseline_std': nan, 'percentile': nan, 'p_value': nan, 'n_sims': 0}
TypeError | cannot convert the series to <class 'float'>
35
```

A panel aligned without settlements still has a `settlement_value` column, filled with NaN. The simulator therefore runs, skips all 96 targets as incomplete and returns an empty ledger, and the baseline of an empty ledger is NaN with `n_sims` 0. Check `skipped_incomplete` before reading anything else.

> **Warning:** A panel with more than one row per target month and horizon, which includes every daily or weekly panel in Chapters 94 to 98, fails inside the simulator with a bare `TypeError` about `float()` and a `Series`. This is the behaviour observed at the time of writing, and the message was not designed for this case. Reduce the frame to one row per group, target month and horizon first, as the last three lines do by keeping the latest observation of each.

## Common mistakes

| Mistake | What happens | Do this instead |
|---|---|---|
| Passing a daily or weekly panel | `TypeError: cannot convert the series to <class 'float'>` | Keep one row per group, target month and horizon before calling |
| `simulate_trades(panel, 3, **default_trade_params(panel))` | `TypeError: ... unexpected keyword argument 'tuning_fraction'` | Pass `entry_threshold=` and `cost_per_trade=` by name |
| Aligning without `settlements=` | No error; 0 trades and every target in `skipped_incomplete` | Pass `settlements=` to `align()` and check `skipped_incomplete` |
| Choosing the threshold on the holdout or on all dates | The reported profit is selected on the data it is reported for (0.0 would be picked here, not 0.5) | Search with `entry_date_range` set to the tuning dates, then score once on the holdout |
| Reading `p_value` 0.001 as one in a thousand | It is the floor `1 / (n_sims + 1)`: no draw reached the actual total | Report it as "below 1 in `n_sims`" or raise `n_sims` |
| `simulate_trades(panel_df=frame, ...)` or `split_as_of_dates(df=frame)` | `DeprecationWarning` | Pass `panel=` or the first positional argument |

## Summary

`simulate_trades` turns a monthly divergence panel into a ledger: one position per target month, entered when the divergence at `entry_horizon` exceeds `entry_threshold`, closed at a stop, at a convergence level or at settlement, with a flat cost and optional slippage. `default_trade_params` supplies a threshold of one standard deviation of the divergence and a cost of 5% of the settlement standard deviation, both computed on the tuning slice, and labels every default as an assumption. `split_as_of_dates` gives the cutoff between tuning and holdout dates, and `entry_date_range` applies it. `random_entry_baseline` compares the ledger's total with random targets and directions under the same rules. With the extras switched off, the trades are the pairs of `entry_exit_pairs` and the hit rate is `convergence_hit_rate`. On the synthetic panel, the threshold chosen on the tuning dates gave 13 holdout trades and a total above 99% of random draws, and the same panel lost its whole profit at slippage of a quarter of the entry divergence. Both statements describe a signal under stated rules. Neither is a portfolio backtest.

## Exercises

1. Rebuild the panel with `make_market(view_k=0.0)`, so the fair value carries no view. Run the tuning and holdout simulation with the default threshold and report `percentile` and `p_value` from `random_entry_baseline` for both slices. What do you expect, and what do you get?
2. Repeat the threshold grid with `entry_horizon=1`, `2` and `4`, recomputing `default_trade_params` for each horizon. Choose the horizon and the multiple on the tuning dates only, then report the single holdout result.
3. Stack two copies of `frame` with a `group` column (`"A"` and `"B"`, shift the forward of `"B"` by 1.0) and run `simulate_trades`. How do `n_candidates` and the ledger change, and what does `trades_per_asof_month` now mean?
4. Find the smallest `slippage_frac`, to two decimals, at which the holdout total with the chosen threshold turns negative. Then find the `exit_fraction` in `(0.25, 0.5, 0.75, 1.0)` that is least sensitive to that slippage on the tuning dates.

## Further reading

Chapter 106 scores the simulator on a market with informative fair values and on a no-skill market, on a tuning slice and a holdout slice. In that lab, setting `skill=0` is not always a null: with noisy forward quotes the IC is positive without any skill, so a no-view market can show a positive IC. I did not check whether that holds for this chapter's generator in Exercise 1.
