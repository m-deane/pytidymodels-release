# Chapter 102: Cross-Sectional Ranks, Rank IC and Strategy-Return Metrics

You have a panel of names observed on many dates, and a score for each name on each date. The question is whether the order of the scores predicts the order of next period's returns, and then whether a strategy built on that order earns more than luck would hand you. The library gives you three tools for that: a recipe step that ranks a feature within each date, a metric that measures how well the order predicts, and a set of return-series metrics that judge the strategy.

If you act on the result, the short version is this. `step_cs_rank` replaces a feature with its percentile rank inside each date, so a fold you bake matches the same rows of the ranked panel. `rank_ic` averages a per-date Spearman correlation. `sharpe`, `sortino` and `calmar` summarise a return series, and the deflated Sharpe ratio and the probability of backtest overfitting (PBO) discount that summary for how many strategies you tried before you picked this one.

If you build the models, the rest of the chapter runs every name on a seeded panel and shows the real output. It also records where behaviour differs from what you might guess from the names.

## Learning Objectives

- Rank a feature within each date with `step_cs_rank`, and say which values come out and what happens to ties and missing values
- Check that a baked date-blocked fold equals the matching slice of the ranked panel, and say when it does not
- Compute `rank_ic` per date with `group=` and `min_obs=`, and read what a pooled value hides
- Compute `sharpe`, `sortino` and `calmar` on a return series, and know which of them wants returns and which wants an equity curve
- Read `deflated_sharpe_from_returns` against `n_trials`, and `compute_pbo` on a set of candidate strategies
- Look up a metric's direction with `get_metric_direction`, and know which names it does not cover

## The scenario

Everything here is **synthetic**. A seeded generator builds a panel of 30 names over 60 business days, so every number can be rerun, and none of it describes a real market.

Each row has a `date`, a `name`, a momentum score `mom`, a volatility figure `vol` and a forward return `fwd_ret`. The forward return depends on where a name's `mom` sits among that day's names, plus noise. The raw `mom` is deliberately awkward: even-numbered names have five times the spread of odd-numbered ones, so the raw values of one date are not comparable across names the way ranks are.

```python
import warnings
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_yardstick import rank_ic

warnings.filterwarnings("ignore")

rng = np.random.default_rng(92)
n_dates, n_names = 60, 30
dates = pd.bdate_range("2024-01-01", periods=n_dates)
df = pd.DataFrame([(d, f"N{i:02d}") for d in dates for i in range(n_names)], columns=["date", "name"])
wide = np.where(df["name"].str[1:].astype(int) % 2 == 0, 5.0, 1.0)      # even-numbered names have 5x the spread
df["mom"] = rng.normal(0, 1, len(df)) * wide
df["vol"] = rng.lognormal(0, 0.5, len(df))
z = df["mom"].groupby(df["date"]).transform(lambda s: (s - s.mean()) / s.std())
df["fwd_ret"] = 0.01 * z + rng.normal(0, 0.05, len(df))                 # the signal is the within-date order of mom
print(df.shape, "| dates:", n_dates, "| names per date:", n_names)
print(df.head(3).round(3).to_string())
```

```text
(1800, 5) | dates: 60 | names per date: 30
        date name     mom    vol  fwd_ret
0 2024-01-01  N00 -12.216  0.918   -0.033
1 2024-01-01  N01  -1.011  1.065    0.013
2 2024-01-01  N02  -6.746  0.777   -0.033
```

## Ranking within each date

`step_cs_rank` is a method on the recipe, `rec.step_cs_rank(columns, date_column="date")`. Its source is `py_recipes/steps/cs_rank.py`, and the method itself is in `py_recipes/front_door/normalization.py`. The step is a dataclass, `StepCsRank`, and its prepared form is `PreparedStepCsRank`.

The rule, from the source, is `df.groupby(date)[cols].rank(pct=True)`. Each finite value becomes its rank divided by the number of finite values in that date, so the smallest possible value is 1/n and the largest is 1. Ties share the average of the ranks they would have used. The block rebuilds the same seeded panel, then ranks `mom`.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(92)
n_dates, n_names = 60, 30
dates = pd.bdate_range("2024-01-01", periods=n_dates)
df = pd.DataFrame([(d, f"N{i:02d}") for d in dates for i in range(n_names)], columns=["date", "name"])
wide = np.where(df["name"].str[1:].astype(int) % 2 == 0, 5.0, 1.0)
df["mom"] = rng.normal(0, 1, len(df)) * wide
df["vol"] = rng.lognormal(0, 0.5, len(df))
z = df["mom"].groupby(df["date"]).transform(lambda s: (s - s.mean()) / s.std())
df["fwd_ret"] = 0.01 * z + rng.normal(0, 0.05, len(df))
rec = recipe(df, "fwd_ret ~ .").step_cs_rank(["mom"])
prepped = rec.prep(df)
ranked = prepped.bake(df)
print("mom after step_cs_rank: min", round(ranked["mom"].min(), 4), "| max", ranked["mom"].max(),
      "| mean", round(ranked["mom"].mean(), 4))
print("smallest rank in the first date:", round(ranked.loc[ranked["date"] == dates[0], "mom"].min(), 4), "(1/30 =", round(1 / 30, 4), ")")
print("vol and fwd_ret untouched:", ranked[["vol", "fwd_ret"]].equals(df[["vol", "fwd_ret"]]))
print("columns:", list(ranked.columns))
```

```text
mom after step_cs_rank: min 0.0333 | max 1.0 | mean 0.5167
smallest rank in the first date: 0.0333 (1/30 = 0.0333 )
vol and fwd_ret untouched: True
columns: ['date', 'name', 'mom', 'vol', 'fwd_ret']
```

With 30 names the smallest rank is 1/30 = 0.0333 and the largest is 1.0. The mean is 31/60 = 0.5167, which is the mean of 1/30 through 30/30. The other columns are untouched, and the column order is the same, because the step ranks in place and adds nothing.

Two defaults matter. With `columns=None` the step takes numeric predictors and leaves the outcome alone. The source calls `resolve_step_columns` with `allow_univariate_fallback=False`, so a panel whose only numeric column is the outcome ranks nothing and warns instead of ranking the target. A non-numeric column raises. The source also removes the date column from the ranked columns with a warning if you name it.

I ran the three cases against the panel above. Asking for the string column `name` raised `ValueError: step_cs_rank only ranks numeric columns; non-numeric column(s) ['name'] were selected.` Naming `["date", "mom"]` warned that the grouping column was removed from the ranked columns. Baking a frame with 5 missing dates warned that those rows are not a cross-section, and the 5 rows came back with `mom` set to NaN.

## What `prep` stores, and what a fold sees

`prep` records the column names and nothing else. It stores no training distribution, so there is nothing to leak from training rows into assessment rows. Every call to `bake` recomputes the ranks from the rows in the frame it receives.

That gives a clean fold rule. A row's rank reads only other rows with the same date, so baking a block of whole dates gives the same numbers as ranking the full panel and slicing out the block. The next block checks it on dates 40 to 49, and then breaks it on purpose.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(92)
n_dates, n_names = 60, 30
dates = pd.bdate_range("2024-01-01", periods=n_dates)
df = pd.DataFrame([(d, f"N{i:02d}") for d in dates for i in range(n_names)], columns=["date", "name"])
wide = np.where(df["name"].str[1:].astype(int) % 2 == 0, 5.0, 1.0)
df["mom"] = rng.normal(0, 1, len(df)) * wide
df["vol"] = rng.lognormal(0, 0.5, len(df))
z = df["mom"].groupby(df["date"]).transform(lambda s: (s - s.mean()) / s.std())
df["fwd_ret"] = 0.01 * z + rng.normal(0, 0.05, len(df))
rec = recipe(df, "fwd_ret ~ .").step_cs_rank(["mom"])
prepped = rec.prep(df)
ranked = prepped.bake(df)
fold_dates = dates[40:50]
fold = df[df["date"].isin(fold_dates)]
baked_fold = prepped.bake(fold)
sliced = ranked[ranked["date"].isin(fold_dates)]
print("fold rows:", len(fold), "| baked fold equals slice of ranked panel:", bool(np.allclose(baked_fold["mom"], sliced["mom"])))

partial = fold.groupby("date").head(10)                                  # only 10 of the 30 names per date
bp = prepped.bake(partial)
gap = (bp["mom"] - ranked.loc[partial.index, "mom"]).abs().max()
print("partial cross-section: largest gap from the full-panel rank:", round(float(gap), 3))

out_of_order = df.sample(frac=1, random_state=0)
print("shuffled rows give the same ranks:", bool(np.allclose(prepped.bake(out_of_order).sort_index()["mom"], ranked["mom"])))
```

```text
fold rows: 300 | baked fold equals slice of ranked panel: True
partial cross-section: largest gap from the full-panel rank: 0.3
shuffled rows give the same ranks: True
```

The baked fold of 300 rows equals the slice of the ranked panel. Shuffling the row order changes nothing, because the rank depends on the date key and the values.

The condition is that every name for a date is in the frame. When I kept only 10 of the 30 names per date, `bake` ranked those 10, and the largest gap from the full-panel rank was 0.3. The step does not look up the missing names from `prep`, and it does not warn. Pass the full cross-section for each date you want ranked.

This is different from `step_percentile`. That step learns breakpoints on the training frame and applies them to later rows, so a value is ranked against the past. `step_cs_rank` ranks a value against its own date.

## Rank IC

`rank_ic(truth, estimate, group=None, min_obs=2)` returns a one-row frame with columns `metric` and `value`. Without `group` it is one Spearman correlation over all the rows pooled. With `group` it computes the Spearman correlation inside each group and averages them. Groups smaller than `min_obs` are left out, and so are groups whose correlation is undefined. Higher is better.

The usual cross-sectional use is `group=date`, with the feature as `estimate` and the forward return as `truth`. The source docstring says `min_obs=6` reproduces the Strategy Lab filter that skips a date unless more than five names overlap. The default of 2 is the loosest the function allows, and `min_obs` below 2 raises.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_yardstick import rank_ic

rng = np.random.default_rng(92)
n_dates, n_names = 60, 30
dates = pd.bdate_range("2024-01-01", periods=n_dates)
df = pd.DataFrame([(d, f"N{i:02d}") for d in dates for i in range(n_names)], columns=["date", "name"])
wide = np.where(df["name"].str[1:].astype(int) % 2 == 0, 5.0, 1.0)
df["mom"] = rng.normal(0, 1, len(df)) * wide
df["vol"] = rng.lognormal(0, 0.5, len(df))
z = df["mom"].groupby(df["date"]).transform(lambda s: (s - s.mean()) / s.std())
df["fwd_ret"] = 0.01 * z + rng.normal(0, 0.05, len(df))
ranked = recipe(df, "fwd_ret ~ .").step_cs_rank(["mom"]).prep(df).bake(df)
ic = rank_ic(ranked["fwd_ret"], ranked["mom"], group=ranked["date"], min_obs=6)
ic_raw = rank_ic(df["fwd_ret"], df["mom"], group=df["date"], min_obs=6)
print(ic.round(4).to_string(index=False))
print("same value on the raw column:", round(float(ic_raw["value"][0]), 6) == round(float(ic["value"][0]), 6))
pooled_raw = rank_ic(df["fwd_ret"], df["mom"])["value"][0]
pooled_rank = rank_ic(ranked["fwd_ret"], ranked["mom"])["value"][0]
print("pooled, raw mom:", round(float(pooled_raw), 4), "| pooled, ranked mom:", round(float(pooled_rank), 4))
per_date = pd.Series({d: rank_ic(g["fwd_ret"], g["mom"], min_obs=6)["value"][0] for d, g in df.groupby("date")})
print(per_date.describe().round(3).to_string())
print("share of dates with positive IC:", round(float((per_date > 0).mean()), 3))
print("min_obs=31 (no date has 31 names):", rank_ic(df["fwd_ret"], df["mom"], group=df["date"], min_obs=31)["value"][0])
```

```text
 metric  value
rank_ic 0.1661
same value on the raw column: True
pooled, raw mom: 0.169 | pooled, ranked mom: 0.1748
count    60.000
mean      0.166
std       0.168
min      -0.360
25%       0.080
50%       0.176
75%       0.299
max       0.475
share of dates with positive IC: 0.833
min_obs=31 (no date has 31 names): nan
```

The mean rank IC is 0.1661. Spearman uses ranks, so it gives the same value on the ranked column and on the raw one, and the block confirms it. The ranking step does not change a per-date IC. What it changes is the pooled number: pooling 1800 rows gives 0.169 on raw `mom` and 0.1748 on the ranked column, because a pooled correlation mixes dates and the raw spreads differ.

The per-date values are the useful part. The mean of 0.166 hides a standard deviation of 0.168, a range from -0.36 to 0.475, and 83.3% of dates with a positive IC. A signal with this IC is right on most days and wrong on some. The last line shows `min_obs=31` returning NaN, because no date has 31 names.

![Histogram of mom before and after step_cs_rank, and a bar chart of rank_ic on each of the 60 dates with the mean as a dashed line](../images/ch92_cs_rank_and_ic.png)

The left panel is the raw `mom`, which mixes the two spreads. The middle panel is the ranked column, flat between 1/30 and 1. The right panel is the 60 per-date ICs.

Save the figure with the block below, which uses `matplotlib` with the Agg backend.

```python
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_yardstick import rank_ic

rng = np.random.default_rng(92)
n_dates, n_names = 60, 30
dates = pd.bdate_range("2024-01-01", periods=n_dates)
df = pd.DataFrame([(d, f"N{i:02d}") for d in dates for i in range(n_names)], columns=["date", "name"])
wide = np.where(df["name"].str[1:].astype(int) % 2 == 0, 5.0, 1.0)
df["mom"] = rng.normal(0, 1, len(df)) * wide
df["vol"] = rng.lognormal(0, 0.5, len(df))
z = df["mom"].groupby(df["date"]).transform(lambda s: (s - s.mean()) / s.std())
df["fwd_ret"] = 0.01 * z + rng.normal(0, 0.05, len(df))
ranked = recipe(df, "fwd_ret ~ .").step_cs_rank(["mom"]).prep(df).bake(df)
per_date = pd.Series(
    {d: rank_ic(g["fwd_ret"], g["mom"], min_obs=6)["value"][0] for d, g in df.groupby("date")}
)
IMG = tempfile.mkdtemp() + os.sep
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
ax[0].hist(df["mom"], bins=40, color="#7a8a99"); ax[0].set_title("mom before step_cs_rank"); ax[0].set_xlabel("raw value")
ax[1].hist(ranked["mom"], bins=30, color="#1b7f5c"); ax[1].set_title("mom after step_cs_rank"); ax[1].set_xlabel("within-date percentile rank")
ax[2].bar(range(len(per_date)), per_date.values, color=np.where(per_date.values > 0, "#1b7f5c", "#b5483a"))
ax[2].axhline(per_date.mean(), color="black", lw=1, ls="--"); ax[2].set_title("rank_ic on each date (dashed: mean)")
ax[2].set_xlabel("date index"); ax[2].set_ylabel("Spearman IC")
fig.tight_layout(); fig.savefig(IMG + "ch92_cs_rank_and_ic.png", dpi=150); plt.close(fig)
print("saved ch92_cs_rank_and_ic.png")
```

```text
saved ch92_cs_rank_and_ic.png
```

## Return-series metrics

`sharpe`, `sortino`, `calmar`, `deflated_sharpe_from_returns` and `compute_pbo` are importable from `py_yardstick`. `max_drawdown` is not. It, and the helper functions `cagr` and `drawdown_series`, live in `py_yardstick.strategy_metrics`, which is where the others are defined. Their source header says the function bodies match QS-Omega Strategy Lab, so a Strategy Lab caller gets the same floats.

These are not truth and estimate metrics. They take a series of daily returns, or for `calmar` and `max_drawdown`, an equity curve (the account level over time). Do not put them in a `metric_set`. For a Spearman objective in `metric_set` or `tune_*`, use `rank_ic`.

The next block draws 500 daily returns with mean 0.0006 and standard deviation 0.01, then scores them.

```python
import numpy as np
import pandas as pd
from py_yardstick import sharpe, sortino, calmar, deflated_sharpe_from_returns, compute_pbo, get_metric_direction
from py_yardstick.strategy_metrics import max_drawdown, cagr, drawdown_series

rng = np.random.default_rng(92)
idx = pd.bdate_range("2023-01-02", periods=500)
r = pd.Series(rng.normal(0.0006, 0.01, 500), index=idx)                 # 500 daily returns
equity = (1 + r).cumprod()                                              # the level series calmar wants
print("sharpe  :", round(sharpe(r), 3))
print("sortino :", round(sortino(r), 3))
print("calmar  :", round(calmar(equity), 3), "= cagr", round(cagr(equity), 4), "/ |max_drawdown|", round(abs(max_drawdown(equity)), 4))
print("sharpe with rf=0.02 a year:", round(sharpe(r, rf=0.02), 3))
print("by hand:", round(r.mean() / r.std(ddof=1) * np.sqrt(252), 3))
print("calmar given returns instead of equity:", calmar(r))
```

```text
sharpe  : 0.699
sortino : 1.125
calmar  : 0.891 = cagr 0.1147 / |max_drawdown| 0.1287
sharpe with rf=0.02 a year: 0.57
by hand: 0.699
calmar given returns instead of equity: nan
```

Sharpe is 0.699. The source computes the mean excess return over the sample standard deviation (`ddof=1`) and multiplies by the square root of 252, which the by-hand line reproduces. `rf` is an annual rate and is divided by 252 before it is subtracted, so a 2% rate drops Sharpe to 0.57.

Sortino is 1.125. It divides by the standard deviation of the negative excess returns alone, so it is larger than Sharpe whenever the downside is quieter than the whole. Calmar is 0.891, the annual growth rate of 0.1147 over the largest peak-to-trough fall of 0.1287.

Calmar takes the equity curve. Handed the return series, it returned `nan`: the growth rate uses the first and last values of whatever it receives as account levels, and returns are not levels. A silent `nan` is the failure to watch for.

![Equity curve of 500 simulated days and the drawdown below its running peak, with a maximum drawdown of -0.129](../images/ch92_equity_drawdown.png)

## Deflating the Sharpe ratio

A Sharpe of 0.699 looks different once you know you tried 100 strategies and kept the best. `deflated_sharpe_from_returns(returns, n_trials)` returns the probability that the observed Sharpe beats what the best of `n_trials` random strategies would show. It uses the per-period Sharpe with the population standard deviation, the sample skew, and the kurtosis. It returns NaN for fewer than 10 observations or a zero standard deviation.

```python
import numpy as np
import pandas as pd
from py_yardstick import deflated_sharpe_from_returns

rng = np.random.default_rng(92)
idx = pd.bdate_range("2023-01-02", periods=500)
r = pd.Series(rng.normal(0.0006, 0.01, 500), index=idx)
trials = [1, 2, 5, 10, 20, 50, 100]
dsr = {k: deflated_sharpe_from_returns(r, k) for k in trials}
print(pd.Series(dsr, name="dsr").round(4).rename_axis("n_trials").to_string())
print("fewer than 10 observations:", deflated_sharpe_from_returns(r.iloc[:9], 5))
```

```text
n_trials
1      0.8372
2      0.5958
5      0.3000
10     0.1779
20     0.1048
50     0.0515
100    0.0299
fewer than 10 observations: nan
```

With one trial the probability is 0.8372, and it falls to 0.3 at five trials, 0.1779 at ten and 0.0299 at a hundred. The same 500 returns that looked decent as the only strategy are close to uninformative as the best of a hundred.

![Deflated Sharpe against the number of trials on a log axis, falling from 0.84 at one trial to 0.03 at 100](../images/ch92_dsr_vs_trials.png)

One trap sits under the lower-level `deflated_sharpe_ratio`. Its Sharpe argument is a per-period figure, so annualising it first breaks the call. Passing the annualised 0.699 for a series whose per-period Sharpe is 0.0441 returned 1.0 in a trial run, a z-score inflated by mixing scales. `deflated_sharpe_from_returns` computes the per-period figure for you, which is why it is the safer entry point. I did not tabulate the lower-level call beyond that check.

## TuneResults and the trials ledger

`deflated_sharpe_from_returns(returns, n_trials)` needs the number of strategies you actually tried. A tuning run is that number when each grid row is one configuration. `TuneResults` stores the grid on `results.grid`. The grid builders write a `.config` column, `config_001` and so on, one id per row.

`results.grid[".config"].nunique()` is the trial count to pass as `n_trials`. It equals `len(results.grid)` when each row is one config. A repeated config id would make `nunique` smaller than the row count, and the smaller number is the one that belongs in `n_trials`, because that is how many distinct trials the grid records.

This repository does not write a trials ledger. Nothing here saves a file of every strategy that was attempted and then dropped. The mapping above is the whole note. Read the count off the `TuneResults` you already hold. It is not a port of a separate ledger.

The block builds a three-row grid and passes that count through. It does not fit a model.

```python
import pandas as pd
from py_tune import TuneResults
from py_yardstick import deflated_sharpe_from_returns

grid = pd.DataFrame(
    {
        ".config": ["config_001", "config_002", "config_003"],
        "trees": [50, 100, 150],
    }
)
results = TuneResults(grid=grid)
n_trials = int(results.grid[".config"].nunique())
assert n_trials == len(results.grid)
returns = pd.Series(
    [0.01, -0.02, 0.015, 0.0, -0.01, 0.02, 0.005, -0.004, 0.012, -0.008, 0.006]
)
print(n_trials, deflated_sharpe_from_returns(returns, n_trials))
```

## Probability of backtest overfitting

`compute_pbo(returns_by_strategy, n_folds=6)` takes a dictionary from strategy name to a daily return series. It lines the series up, splits the rows into `n_folds` blocks, and tries every way of choosing half the blocks as in-sample, which is 20 splits for 6 folds. For each split it picks the strategy with the best in-sample Sharpe and records where that strategy ranks out of sample. PBO is the share of splits where the in-sample winner lands below the out-of-sample median.

So PBO moves in steps of 1/20 = 0.05 with the default folds. Lower is better. It returns NaN for fewer than two strategies or fewer than `n_folds * 20` common rows.

The block below builds 10 noise strategies, adds one with a real daily mean of 0.0015, and repeats over 100 seeds because one draw tells you little.

```python
import numpy as np
import pandas as pd
from py_yardstick import compute_pbo, sharpe

rng = np.random.default_rng(92)
idx = pd.bdate_range("2023-01-02", periods=500)
r = pd.Series(rng.normal(0.0006, 0.01, 500), index=idx)

def make(seed, edge=0.0):
    g = np.random.default_rng(seed)
    book = {f"noise{i}": pd.Series(g.normal(0, 0.01, 500), index=idx) for i in range(10)}
    if edge:
        book["edge"] = pd.Series(g.normal(edge, 0.01, 500), index=idx)
    return book

noise_book, edge_book = make(7), make(7, edge=0.0015)
print("PBO, 10 noise strategies          :", compute_pbo(noise_book))
print("PBO, same 10 plus one with edge   :", compute_pbo(edge_book))
print("best sharpe in the noise book     :", round(max(sharpe(s) for s in noise_book.values()), 3))
print("sharpe of the edge strategy       :", round(sharpe(edge_book["edge"]), 3))
print("one strategy only                 :", compute_pbo({"a": r}))
print("100 rows only                     :", compute_pbo({k: v.iloc[:100] for k, v in edge_book.items()}))

pbo_noise = np.array([compute_pbo(make(1000 + s)) for s in range(100)])
pbo_edge = np.array([compute_pbo(make(1000 + s, edge=0.0015)) for s in range(100)])
print("100 seeds, noise only : mean", pbo_noise.mean().round(3), "| min", pbo_noise.min().round(3), "| max", pbo_noise.max().round(3))
print("100 seeds, with edge  : mean", pbo_edge.mean().round(3), "| min", pbo_edge.min().round(3), "| max", pbo_edge.max().round(3))
print("edge book PBO below noise book PBO in", int((pbo_edge < pbo_noise).sum()), "of 100 seeds (tied in", int((pbo_edge == pbo_noise).sum()), ")")
```

```text
PBO, 10 noise strategies          : 0.35
PBO, same 10 plus one with edge   : 0.05
best sharpe in the noise book     : 0.947
sharpe of the edge strategy       : 2.347
one strategy only                 : nan
100 rows only                     : nan
100 seeds, noise only : mean 0.494 | min 0.0 | max 0.95
100 seeds, with edge  : mean 0.156 | min 0.0 | max 0.85
edge book PBO below noise book PBO in 90 of 100 seeds (tied in 4 )
```

On seed 7 the 10-noise book scores 0.35 and the book with an edge scores 0.05. The best noise Sharpe is 0.947 against 2.347 for the edge strategy. A single seed is a draw, though, and the honest figure is the 100-seed one. Pure noise averages 0.494, close to the coin flip you would expect when the in-sample winner is chosen by luck, with a range from 0.0 to 0.95. Adding the edge strategy lowers the mean to 0.156. The edge book scored below the noise book in 90 of 100 seeds and tied in 4, so it was not better in every seed. One edge-book seed still reached 0.85.

![Histogram of PBO over 100 seeds: noise-only books centred near 0.5, books with one real edge mostly below 0.3](../images/ch92_pbo_distribution.png)

Two limits are worth saying out loud. PBO is only as good as the candidate set you hand it, so it measures overfitting among those strategies and no others. With 20 splits per call it is coarse, and the spread above shows why you should not read a single value to the second decimal.

## Metric directions

`get_metric_direction(name)` returns `"maximize"`, `"minimize"` or `None`. It looks the name up, case-insensitively, in a registry that importing `py_yardstick` fills for the names above. `py_tune` and `WorkflowSet.rank_results` use these directions to decide which end of a column is best.

```python
from py_yardstick import get_metric_direction

for name in ["sharpe", "sortino", "calmar", "deflated_sharpe", "dsr", "pbo", "rank_ic", "rmse", "max_drawdown"]:
    print(f"{name:16s}", get_metric_direction(name))
```

```text
sharpe           maximize
sortino          maximize
calmar           maximize
deflated_sharpe  maximize
dsr              maximize
pbo              minimize
rank_ic          maximize
rmse             None
max_drawdown     None
```

The strategy names are registered: `sharpe`, `sortino`, `calmar`, `deflated_sharpe` and `dsr` maximise, and `pbo` minimises. So does `rank_ic`, which registers itself. But `rmse` returned `None`, and so did `max_drawdown`. `None` here means the registry has no entry. It does not say the metric has no direction. The source has a separate `resolve_metric_direction` that falls back to attributes on the metric functions and then to a built-in table, and finally to `"minimize"` with a warning. I read that function, and I did not run it here. If you rely on a direction for a name you added yourself, call `register_metric_direction(name, direction)`.

Also note that `max_drawdown` returns a negative number, so a smaller fall is a larger value, and the name you would register for it needs the direction `"maximize"` if you rank on the raw value.

## What this chapter could not check

- **`rank_ic` on tied scores inside a date.** The docstring says ties use average ranks. I did not build tied scores to test it.
- **`step_cs_rank` on a panel with missing feature values.** The source says NaN stays NaN and is left out of `n`. I tested missing dates, and not missing feature values.
- **Correctness of the deflated Sharpe against a published value.** I ran the function and read its source, which cites Bailey and Lopez de Prado (2014). I did not compare it to a reference implementation.

> **Note:** Chapter 103 simulates trades from a signal panel with `simulate_trades()` and compares them with `random_entry_baseline()`.

## Summary

- `step_cs_rank` replaces a feature with its within-date percentile rank, in (0, 1]. With 30 names the minimum was 0.0333 and the maximum 1.0.
- `prep` stores only column names. A baked fold of whole dates equalled the slice of the ranked panel, and a fold holding 10 of 30 names per date gave ranks up to 0.3 away from it.
- `rank_ic(group=date, min_obs=6)` averaged to 0.1661 across 60 dates, with 83.3% of dates positive. A per-date Spearman is unchanged by ranking the feature first.
- `sharpe` was 0.699, `sortino` 1.125 and `calmar` 0.891 on a 500-day series. `calmar` and `max_drawdown` take an equity curve, and `calmar` returned `nan` when given returns.
- The deflated Sharpe of the same returns fell from 0.8372 at one trial to 0.0299 at 100.
- `results.grid[".config"].nunique()` is the `n_trials` count on a tuning grid, and it equals `len(results.grid)` when each row is one config. This repository does not write a trials ledger.
- `compute_pbo` averaged 0.494 for 10 noise strategies and 0.156 with one real edge added, over 100 seeds, in steps of 0.05.
- `get_metric_direction` covers the strategy names and `rank_ic`, and returns `None` for `rmse` and `max_drawdown`.
