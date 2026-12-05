# Chapter 98: Bayesian Convergence Probability and Panel Operations

Chapter 110 searched the inputs of a fitted model. This chapter works one level lower, on the panel itself. A `DivergencePanel` holds one row per observation date, target period and horizon, and every transformation method on it returns a new panel rather than changing the one it was called on. The first half shows how to slice that container, transform it and summarise it by horizon, and how to build cohorts, where a cohort is one settlement month tracked back through the horizons.

The second half asks a question the panel can answer in probabilistic terms. Across the cohorts that have settled, how often did divergence converge by a given horizon, and how precisely is that rate known? The answer is a Beta posterior, updated as cohorts settle.

All data in this chapter are synthetic. They are built in code with `numpy.random.default_rng`, so every run gives the same numbers. Nothing is read from a file. The values illustrate the API and do not describe any market.

## Learning Objectives

- Chain `as_of`, `at_horizon` and `filter_dates` with the z-score and percentile transforms, and confirm that each call returns a new panel
- Choose between `z_score` and `percentile_rank`, and know which early rows they leave empty
- Build cohorts and read the complete ones and their mean convergence path
- Score convergence as a Beta-Binomial trial with `posterior_convergence_probability`, and read the mean, credible interval and tail probability from the returned `BetaPosterior`
- Recognise the M+0 settlement row a cohort needs, and what happens when it is missing
- See how the posterior tightens as cohorts settle, and how a regime change pulls a pooled estimate away from either regime

## Building a synthetic panel

The helper `build_panel` writes weekly observation dates (Fridays) and, for each one, six forward target months. The fundamental forecast is a seasonal term plus a constant `bias` plus noise. The forward price is the same seasonal term plus smaller noise. `align()` joins the two and computes `divergence` as fundamental minus forward, so the mean divergence is close to `bias`.

`add_settlements` adds a delivery-month row (`relative_horizon == 0`) carrying a `settlement_value` to each target period old enough to have settled. A cohort counts as complete only when it has such a row, so without it no cohort is complete and the cohort functions in Section 1 have nothing to work on.

```python
import warnings
from collections import Counter
from datetime import timedelta

import numpy as np
import pandas as pd

from py_signals import DivergencePanel, ForwardCurve, VintagedForecast, align
from py_signals.analysis.bayesian import (
    BetaPosterior,
    collect_convergence_trials,
    posterior_convergence_probability,
)
from py_signals.exceptions import InsufficientDataError

warnings.filterwarnings("ignore")


def build_panel(start, end, base_price=45.0, bias=2.0, noise_scale=2.0, seed=42):
    """Synthetic weekly panel: six forward months per Friday, divergence = fundamental - forward."""
    rng = np.random.default_rng(seed)
    obs_dates = pd.date_range(start, end, freq="W-FRI")
    target_periods = pd.date_range(
        pd.Timestamp(start) + pd.DateOffset(months=1),
        pd.Timestamp(end) + pd.DateOffset(months=6),
        freq="MS",
    )
    fund_rows, fwd_rows = [], []
    for obs in obs_dates:
        for target in target_periods:
            ahead = (target.year - obs.year) * 12 + (target.month - obs.month)
            if 1 <= ahead <= 6:
                seasonal = 3.0 * np.sin(2 * np.pi * target.month / 12)
                fundamental = base_price + seasonal + bias + rng.normal(0, noise_scale)
                forward = base_price + seasonal + rng.normal(0, 0.5)
                tp = target.strftime("%Y-%m")
                fund_rows.append({
                    "observation_date": obs,
                    "target_period": tp,
                    "value": fundamental,
                    "data_vintage": obs - timedelta(days=7),
                    "model_vintage": obs - timedelta(days=7),
                    "forecast_timestamp": obs,
                })
                fwd_rows.append({"observation_date": obs, "target_period": tp, "price": forward})
    vf = VintagedForecast.from_dataframe(
        pd.DataFrame(fund_rows),
        observation_date="observation_date",
        data_vintage="data_vintage",
        target_period="target_period",
        value_col="value",
    )
    fc = ForwardCurve.from_dataframe(
        pd.DataFrame(fwd_rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="price",
    )
    return align(vf, fc)


def add_settlements(panel, seed=7):
    """Add a delivery-month (M+0) row with a settlement value for every target period old enough to have settled."""
    df = panel.to_dataframe()
    rng = np.random.default_rng(seed)
    cutoff = df["observation_date"].max() - pd.DateOffset(months=2)
    mean_fwd = df.groupby("target_period")["forward_value"].mean()
    settled = mean_fwd + rng.normal(0, 0.5, len(mean_fwd))
    rows = []
    for tp, value in settled.items():
        start = pd.Timestamp(tp + "-01")
        if start >= cutoff:
            continue
        rows.append({
            "observation_date": start,
            "target_period": tp,
            "fundamental_value": value,
            "data_vintage": start - timedelta(days=7),
            "model_vintage": start - timedelta(days=7),
            "forecast_timestamp": start,
            "forward_value": mean_fwd[tp],
            "relative_horizon": 0,
            "settlement_value": value,
            "divergence": value - mean_fwd[tp],
        })
    return DivergencePanel(pd.concat([df, pd.DataFrame(rows)], ignore_index=True))


panel = build_panel("2021-01-01", "2024-12-31")
df = panel.to_dataframe()
print(f"Rows: {panel.n_rows:,}  horizons: {panel.horizons}  targets: {len(panel.target_periods)}")
print(f"Range: {panel.date_range[0].date()} to {panel.date_range[1].date()}")
print(f"Mean divergence: {df['divergence'].mean():.2f}")
```

```text
Rows: 1,254  horizons: [1, 2, 3, 4, 5, 6]  targets: 53
Range: 2021-01-01 to 2024-12-27
Mean divergence: 1.93
```

## Section 1: Panel operations

### Chaining and immutability

Each filter and transform returns a new `DivergencePanel`. The original keeps its columns, so a chain can be stored in a variable and reused without side effects. The chain below restricts to the observation dates up to 1 January 2024, keeps horizon 3, and adds a z-score.

```python
early_m3 = panel.as_of("2024-01-01").at_horizon(3)
print(f"as_of 2024-01-01, horizon 3: {early_m3.n_rows} rows, "
      f"{early_m3.date_range[0].date()} to {early_m3.date_range[1].date()}")

scored = early_m3.z_score(window=52)
added = [c for c in scored.to_dataframe().columns if c not in early_m3.to_dataframe().columns]
print("z_score adds:", added)
print("original panel still has no z-score column:", "divergence_zscore" not in early_m3.to_dataframe().columns)
print("new object returned:", scored is not early_m3)
```

```text
as_of 2024-01-01, horizon 3: 157 rows, 2021-01-01 to 2023-12-29
z_score adds: ['divergence_zscore']
original panel still has no z-score column: True
new object returned: True
```

### Horizon slices and a summary by horizon

`at_horizon` takes a single integer, a list, or a `range`. The per-horizon summary below uses the underlying frame directly, because it is a plain pandas aggregation over the columns the panel exposes.

```python
summary = (
    df.groupby("relative_horizon")["divergence"]
    .agg(["count", "mean", "std", "min", "max"])
    .round(2)
)
summary.index = [f"M+{h}" for h in summary.index]
print(summary.to_string())
```

```text
     count  mean   std   min   max
M+1    209  1.89  2.00 -3.66  6.92
M+2    209  1.89  2.05 -3.16  6.67
M+3    209  1.91  1.90 -2.73  7.52
M+4    209  1.89  2.19 -3.48  8.48
M+5    209  2.03  2.15 -3.03  8.72
M+6    209  1.98  2.00 -3.31  6.50
```

### z-scores or percentile ranks

Both transforms standardise divergence against its own recent history, and they answer different questions. `z_score` measures the distance from a rolling mean in standard deviations and, by default, standardises within each calendar month (`within="month"`). It assumes approximately normal values, so its tails can exceed three. `percentile_rank` returns the position of each value within its rolling window, on a 0 to 100 scale, and it does not assume a distribution. Its default is `within=None`.

Both need history before they can produce a value. The rolling window requires at least `min(30, window // 4)` observations, which is 13 for a window of 52.

```python
z = panel.z_score(window=52).to_dataframe()["divergence_zscore"]
pct = panel.percentile_rank(window=52).to_dataframe()["divergence_percentile"]
print(f"z-score NaN rows: {z.isna().sum()} of {len(z)}")
print(f"z-score mean {z.mean():.3f}, sd {z.std():.3f}, share with |z| >= 2.5: {(z.abs() >= 2.5).mean():.3f}")
print(f"percentile NaN rows: {pct.isna().sum()} of {len(pct)}")
print(f"percentile min {pct.min():.1f}, median {pct.median():.1f}, max {pct.max():.1f}")
```

```text
z-score NaN rows: 144 of 1254
z-score mean -0.004, sd 1.002, share with |z| >= 2.5: 0.005
percentile NaN rows: 72 of 1254
percentile min 1.9, median 51.9, max 100.0
```

### Cohorts and convergence paths

`as_cohorts()` groups the rows by target period. A cohort is complete when it carries a settlement value. `filter_complete()` keeps those, and `mean_path()` averages the divergence at each horizon across the complete cohorts.

```python
settled = add_settlements(panel)
cohorts = settled.as_cohorts()
print(f"Cohorts: {cohorts.n_cohorts}, complete: {cohorts.n_complete}")
print(cohorts.filter_complete().mean_path().round(3).to_string(index=False))
```

```text
Cohorts: 53, complete: 45
 relative_horizon  mean_divergence  std_divergence  n_cohorts
                0           -0.171           0.417         45
                1            1.872           2.221         45
                2            1.866           1.964         44
                3            2.296           1.989         43
                4            1.933           2.014         42
                5            2.000           2.450         41
                6            2.511           1.953         40
```

### Combining panels

Two panels built over overlapping periods can be concatenated and de-duplicated on the observation date and target period. `keep="last"` lets the second panel win in the overlap. Before using the result, check that the divergence still equals fundamental minus forward, and that no value is missing.

```python
panel_a = build_panel("2021-01-01", "2023-06-30", bias=2.0, seed=42)
panel_b = build_panel("2023-01-01", "2024-12-31", bias=3.5, seed=77)
stacked = pd.concat([panel_a.to_dataframe(), panel_b.to_dataframe()], ignore_index=True)
merged_df = stacked.drop_duplicates(subset=["observation_date", "target_period"], keep="last")
merged = DivergencePanel(merged_df)

print(f"A: {panel_a.n_rows}, B: {panel_b.n_rows}, stacked: {len(stacked)}, merged: {merged.n_rows}")
print(f"Date range: {merged.date_range[0].date()} to {merged.date_range[1].date()}")
gap = (merged_df["fundamental_value"] - merged_df["forward_value"] - merged_df["divergence"]).abs().max()
print(f"Largest gap between divergence and fundamental - forward: {gap:.6f}")
print(f"Missing divergence values: {int(merged_df['divergence'].isna().sum())}")
```

```text
A: 786, B: 624, stacked: 1410, merged: 1254
Date range: 2021-01-01 to 2024-12-27
Largest gap between divergence and fundamental - forward: 0.000000
Missing divergence values: 0
```

### Two commodities on one scale

Raw divergence is in price units, so two commodities with different price levels cannot be compared directly. The z-score puts both on a common scale. The table below builds one low-priced and one high-priced synthetic series and compares the raw spread with the z-score spread.

```python
commodities = {
    "Energy": dict(base_price=65.0, noise_scale=3.0, bias=2.0),
    "Metals": dict(base_price=2800.0, noise_scale=80.0, bias=120.0),
}
rows = []
for name, cfg in commodities.items():
    p = build_panel("2021-01-01", "2024-12-31", seed=42, **cfg)
    raw = p.to_dataframe()["divergence"]
    z_vals = p.z_score(window=52).to_dataframe()["divergence_zscore"]
    rows.append({
        "commodity": name,
        "raw_sd": raw.std(),
        "z_sd": z_vals.std(),
        "share_abs_z_ge_2_5": (z_vals.abs() >= 2.5).mean(),
    })
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

```text
commodity  raw_sd  z_sd  share_abs_z_ge_2_5
   Energy   3.034 0.999               0.005
   Metals  80.531 0.992               0.006
```

![Three histograms. Left: raw divergence for the Energy panel, roughly minus 6 to plus 11. Middle: raw divergence for the Metals panel, roughly minus 100 to plus 370. Right: both after a 52-observation z-score, overlapping on one scale.](../images/ch55_zscore_common_scale.png)

Figure: the table in numbers. The raw histograms live on scales that differ by a factor of about 25, and after `z_score(window=52)` the two overlap.

## Section 2: Bayesian convergence probability

### The Beta-Binomial update in plain terms

Treat each complete cohort as one trial. At horizon h the cohort either converged (1) or did not (0). If the underlying convergence rate is p, the number of successes in n trials follows a Binomial distribution. A Beta prior on p combines with that count in a simple way. If the prior is Beta(a, b) and there are k successes and n minus k failures, the posterior is Beta(a + k, b + n - k).

`posterior_convergence_probability` uses a Beta(1, 1) prior by default, which is uniform on [0, 1]. Under that prior the posterior mean is (1 + k) / (2 + n). That is the raw rate k / n pulled toward one half, and the pull is strong when n is small and disappears as n grows.

The function defines convergence relative to the entry divergence. A cohort converged at horizon h when the absolute divergence at settlement (M+0) is no larger than `convergence_threshold` times the absolute divergence at horizon h. The default threshold is 0.5. The value is a fraction and carries no price unit.

The module docstring calls these functions diagnostics: they quantify and qualify the uncertainty in a convergence claim, and they do not emit positions.

To make the update concrete, here is a `BetaPosterior` built by hand from 12 successes in 20 trials, with a uniform prior.

```python
manual = BetaPosterior(alpha=1.0 + 12, beta_param=1.0 + 8, n_observations=20, horizon=3)
lo, hi = manual.credible_interval(0.90)
print(f"alpha = {manual.alpha:.0f}, beta = {manual.beta_param:.0f}")
print(f"mean = {manual.mean:.3f}, mode = {manual.mode:.3f}")
print(f"90% credible interval = [{lo:.3f}, {hi:.3f}]")
print(f"P(rate > 0.5) = {manual.probability_above(0.5):.3f}")
```

```text
alpha = 13, beta = 9
mean = 0.591, mode = 0.600
90% credible interval = [0.417, 0.755]
P(rate > 0.5) = 0.808
```

### The settlement row is required

A cohort is scored only against its own M+0 row, the settlement observation with `relative_horizon == 0`. A cohort that has entry rows but no settlement row is censored: it is excluded from the count rather than counted as a failure. Counting such a cohort as a failure would bias the rate downward at the most recent horizons, where settlement has not yet happened. The reasons are recorded per cohort by `collect_convergence_trials`. When fewer than `min_observations` (default 5) cohorts remain, the function raises `InsufficientDataError`.

The next block builds a panel in which the M+0 row is present, and then removes it to show both behaviours.

```python
def build_convergence_panel(n_targets=54, switch_at=30, seed=42):
    """
    Synthetic cohorts keyed by target month. Each cohort has an M+0 settlement row
    whose divergence is drawn from a regime-dependent range, and entry rows at
    horizons 1 to 6 whose divergence widens with horizon.
    """
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2020-01-01")
    rows = []
    for k in range(n_targets):
        target = base + pd.DateOffset(months=k)
        settle = rng.uniform(0.1, 0.9) if k < switch_at else rng.uniform(0.4, 1.4)
        for h in range(0, 7):
            obs = target - pd.DateOffset(months=h)
            entry = 0.5 + 0.2 * h + rng.normal(0, 0.05)
            rows.append({
                "observation_date": obs,
                "target_period": target.strftime("%Y-%m"),
                "fundamental_value": 50.0 + (settle if h == 0 else entry),
                "forward_value": 50.0,
                "divergence": settle if h == 0 else entry,
                "relative_horizon": h,
                "data_vintage": obs - pd.Timedelta(days=1),
                "settlement_value": 50.0 if h == 0 else float("nan"),
            })
    return pd.DataFrame(rows)


conv_df = build_convergence_panel()
conv = DivergencePanel(conv_df)
print(f"Complete cohorts: {conv.as_cohorts().n_complete}")

trials = collect_convergence_trials(conv.as_cohorts().filter_complete(), 3, 0.5)
print("Trial reasons at M+3:", dict(Counter(t.reason for t in trials)))
print(f"Converged at M+3: {sum(bool(t.success) for t in trials)} of {len(trials)}")

no_settlement = DivergencePanel(conv_df[conv_df["relative_horizon"] > 0])
try:
    posterior_convergence_probability(no_settlement, horizon=3)
except InsufficientDataError as exc:
    print(f"Without M+0 rows: InsufficientDataError, usable cohorts = {exc.actual}, required = {exc.required}")
```

```text
Complete cohorts: 54
Trial reasons at M+3: {'ok': 54}
Converged at M+3: 29 of 54
Without M+0 rows: InsufficientDataError, usable cohorts = 0, required = 5
```

### Posterior by horizon

With the settlement rows in place, the posterior can be computed at each horizon. The table reports the Beta parameters, the posterior mean, a 90% equal-tailed credible interval, and the posterior probability that the rate exceeds one half.

```python
rows = []
for h in range(1, 7):
    post = posterior_convergence_probability(conv, horizon=h)
    lo, hi = post.credible_interval(0.90)
    rows.append({
        "horizon": f"M+{h}",
        "n": post.n_observations,
        "alpha": post.alpha,
        "beta": post.beta_param,
        "mean": round(post.mean, 3),
        "ci90_low": round(lo, 3),
        "ci90_high": round(hi, 3),
        "P(rate > 0.5)": round(post.probability_above(0.5), 3),
    })
print(pd.DataFrame(rows).to_string(index=False))
```

```text
horizon  n  alpha  beta  mean  ci90_low  ci90_high  P(rate > 0.5)
    M+1 54   19.0  37.0 0.339     0.239      0.446          0.007
    M+2 54   24.0  32.0 0.429     0.322      0.538          0.140
    M+3 54   30.0  26.0 0.536     0.426      0.644          0.705
    M+4 54   33.0  23.0 0.589     0.480      0.695          0.911
    M+5 54   39.0  17.0 0.696     0.592      0.793          0.999
    M+6 54   43.0  13.0 0.768     0.671      0.854          1.000
```

![Dot chart of Beta-Binomial posterior mean convergence probability with 90 percent credible intervals at horizons M+1 to M+6, rising from about 0.34 to 0.77, with a dashed line at 0.5.](../images/ch55_posterior_by_horizon.png)

Figure: the posterior table as intervals. The M+1 interval lies below one half, the M+2 to M+4 intervals straddle it, and M+5 and M+6 lie above.

Read the table column by column. The `n` column is the number of complete cohorts scored at that horizon, which is 54 here because every cohort has an M+0 row and an entry at each horizon. The success and failure counts are `alpha - 1` and `beta - 1`. The credible interval is the range that holds 90% of the posterior mass, so a wide interval means the data have not yet pinned the rate down. The last column is the posterior probability that the convergence rate exceeds one half. It rises from 0.007 at M+1 to 1.000 at M+6, which shows that, on this synthetic panel, convergence becomes more likely as the horizon lengthens.

Check the update by hand at M+3. The posterior parameters should be the prior plus the success and failure counts, and the mean should match the formula in the previous section.

```python
post3 = posterior_convergence_probability(conv, horizon=3)
successes = int(post3.alpha - 1)
failures = int(post3.beta_param - 1)
assert successes + failures == post3.n_observations
print(f"successes = {successes}, failures = {failures}, n = {post3.n_observations}")
print(f"(1 + {successes}) / (2 + {post3.n_observations}) = {(1 + successes) / (2 + post3.n_observations):.3f}")
print(f"posterior mean from the object = {post3.mean:.3f}")
```

```text
successes = 29, failures = 25, n = 54
(1 + 29) / (2 + 54) = 0.536
posterior mean from the object = 0.536
```

### How the posterior tightens as cohorts settle

Cohorts settle one at a time, so the posterior is recomputed as the panel grows. The sequence below uses the first n target months in time order and reports the successes at M+3, the posterior mean, and the width of the 90% interval.

```python
targets = sorted(conv_df["target_period"].unique())
print(f"{'cohorts':>8} {'successes':>10} {'mean':>7} {'90% width':>10}")
for n in [5, 10, 20, 30, 54]:
    sub = DivergencePanel(conv_df[conv_df["target_period"].isin(targets[:n])])
    post = posterior_convergence_probability(sub, horizon=3)
    lo, hi = post.credible_interval(0.90)
    print(f"{n:>8} {int(post.alpha - 1):>10} {post.mean:>7.3f} {hi - lo:>10.3f}")
```

```text
 cohorts  successes    mean  90% width
       5          3   0.571      0.576
      10          8   0.750      0.391
      20         16   0.773      0.286
      30         24   0.781      0.236
      54         29   0.536      0.218
```

![Line chart of the posterior mean convergence probability at M+3 with a 90 percent credible band against the number of settled cohorts used, from 5 to 54. The band narrows, and the mean drifts down after cohort 30, marked by a dotted vertical line.](../images/ch55_posterior_tightening.png)

Figure: the same update run for every n from 5 to 54, not just the five rows printed. The band narrows as cohorts accumulate, and the mean falls after the regime switch at cohort 30.

The interval narrows as n grows, which is the expected behaviour of a conjugate update. Cohorts become usable only after settlement, so in live use the sample grows one settled month at a time. The posterior at any date should be recomputed from the cohorts that had settled by that date, rather than carried forward, because the function reads the complete panel it is given and keeps no state. The mean does not move in one direction, because the synthetic regime changes at the 31st cohort.

### A regime change

The generator switches regime after 30 target months. Before the switch, settlement divergence is drawn from a lower range, so more cohorts converge. The pooled posterior treats every cohort as one i.i.d. draw from a single rate. The comparison below splits the panel at July 2022 and scores each part at M+3.

```python
early = DivergencePanel(conv_df[conv_df["target_period"] < "2022-07"])
late = DivergencePanel(conv_df[conv_df["target_period"] >= "2022-07"])
for label, sub in [("early (pre-shift)", early), ("late (post-shift)", late), ("pooled", conv)]:
    post = posterior_convergence_probability(sub, horizon=3)
    lo, hi = post.credible_interval(0.95)
    print(f"{label:<20} n = {post.n_observations:<3} mean = {post.mean:.3f}  95% [{lo:.3f}, {hi:.3f}]")
```

```text
early (pre-shift)    n = 30  mean = 0.781  95% [0.625, 0.904]
late (post-shift)    n = 24  mean = 0.231  95% [0.094, 0.407]
pooled               n = 54  mean = 0.536  95% [0.406, 0.663]
```

![Three Beta posterior density curves for the convergence rate at M+3: a late-regime curve centred near 0.23, a pooled curve near 0.54 and an early-regime curve near 0.78.](../images/ch55_regime_posteriors.png)

Figure: the three posteriors from the regime comparison, drawn from the fitted Beta parameters. The pooled curve sits in the gap between the two regimes and overlaps neither well.

The pooled mean sits between the two regimes, and its interval describes neither of them well. The function's own docstring states this limitation: a pooled posterior understates uncertainty when cohorts differ. `hierarchical_convergence_probability` relaxes the i.i.d. assumption to exchangeability, and it takes per-cohort success and trial counts. It is outside the scope of this chapter, but it is the next tool to reach for once the regimes are known to differ.

## Summary

Panel operations in this chapter are immutable chains. A `DivergencePanel` filters and transforms into new panels, and the z-score and percentile transforms need enough history before they produce values. Cohorts group the panel by target month, and a cohort counts as complete only when it carries a settlement value.

Convergence probability is a Beta-Binomial update. Each complete cohort is one trial, scored against its M+0 row. A uniform prior gives a posterior mean of (1 + k) / (2 + n), and the credible interval narrows as cohorts settle. On the synthetic panel, the pooled posterior at M+3 was 0.536, while the two regimes sat at 0.781 and 0.231. The pooled figure hides the change, which is why the regime split and the hierarchical model matter when a panel is not stationary.

The posterior is a diagnostic. It states how sure a convergence claim is, and it does not decide what to trade.

## Exercises

1. Change the M+3 posterior to use `convergence_threshold=0.3` and then `0.7`. Report the posterior mean for each. Explain the direction of the change from the definition of convergence in this chapter.
2. Compute the share of rows with `|z| >= 2.5` for the panel from `build_panel("2021-01-01", "2024-12-31")` once with the default `within="month"` and once with `within=None`. Explain the difference in one sentence.
3. Set `switch_at=20` in `build_convergence_panel` and recompute the early and late posteriors at M+3. Report whether the posterior means move as far apart as in the chapter, and say why the early cohort count changes.
4. By hand, without code: a uniform prior is updated with 3 successes in 4 trials. Give the posterior Beta parameters, the posterior mean, and the probability of a rate above one half, using the formula in this chapter. Then check your answer with `BetaPosterior` in code.
5. In one paragraph, explain why the pooled posterior is not appropriate for a panel that switches regime partway through. Name the function the docstring recommends instead, and say what assumption it relaxes.
