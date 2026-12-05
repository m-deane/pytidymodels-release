# Chapter 100: Pictures of a signal panel

A table of divergences answers one question at a time. A figure answers the ones you didn't think to ask: whether the gap is wider in some months, whether the data are complete, whether the model started to drift. This chapter draws the standard set of figures for a signal panel, on either plotting backend, and says what each one is for.

If you act on the signal, here's the short version. Draw the coverage and vintage figures before you read any result, because a hole in the data looks like a pattern. Then draw the gap through time with the model's bad stretch shaded, and the cohort paths to see how past gaps behaved. Every figure is a description of a fair value against a market. None of them is a recommendation.

If you build the model, the rest of the chapter covers the global plot configuration, the arguments that matter on each function, the one analysis function that feeds a plot (`convergence_by_quantile`), and the habits that keep figures reproducible in scripts and tests.

## Learning Objectives

- Set and reset the global plot configuration with `get_config`, `set_config` and `reset_config`, and choose a backend per call or globally
- Draw the divergence through time with horizon bands, threshold lines and a shaded regime
- Check data coverage and vintage lag with `plot_coverage_heatmap` and `plot_vintage_audit` before reading any result
- Draw cohort paths and the convergence funnel from a `CohortCollection` and a `ConvergenceAnalysis`
- Compute `convergence_by_quantile`, read its absolute threshold, and plot it with `plot_convergence_by_quantile`
- Draw an assessment scorecard and a posterior outcome plot, and export a figure without leaving files behind

## The shared scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. They aren't market prices, and nothing in them is a finding about coal.

The scenario is thermal coal in USD per tonne. `drivers` holds 84 monthly rows. `fwd_df` holds weekly forward prices for target months M+0 to M+6. `fair_df` holds a house fair value for the same 2009 keys, and from 2023-01-01 the model is 5 USD/t too high on purpose, so the figures have something to find. `settle_df` holds the 78 monthly settlements. Chapter 99 fits a workflow on `drivers`; this chapter takes the fair values as given, as chapters 94 to 98 do.

The library behind Part X is `py_signals`, the same package chapters 94 to 98 use.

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

The panel is built the way chapter 94 builds it. One call to `align` joins the fair values, the forwards and the settlements.

```python
from py_signals import ForwardCurve, Settlements, VintagedForecast, align

fund = VintagedForecast.from_dataframe(fair_df, observation_date="observation_date",
    target_period="target_period", value_col="fair_value", data_vintage="data_vintage")
fwd = ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date",
    target_period="target_period", value_col="forward_value")
st = Settlements.from_dataframe(settle_df, settlement_period="settlement_period",
    value_col="settlement_value")
panel = align(fund, fwd, st)
df = panel.to_dataframe()
print(len(df), df.target_period.nunique(), df.observation_date.nunique())
print(df.groupby("relative_horizon").divergence.mean().round(2).to_dict())
```

```text
2009 72 287
{0: 0.91, 1: 0.68, 2: -0.38, 3: -0.67, 4: -1.84, 5: -2.21, 6: -3.13}
```

The mean gap falls from +0.91 at M+0 to -3.13 at M+6. That slope is the forward's own carry (0.8 USD/t per month in the generator), and every long-horizon figure below inherits it. Chapter 101 takes it out.

## One configuration for every plot

Every plot function reads one shared configuration object. It holds the default backend, the figure size, the matplotlib style and the font sizes. You change it once and every later call follows.

For the analyst, the practical point is the backend. `matplotlib` gives a static figure you can drop into a report. `plotly` gives an interactive one with hover text, which suits a browser.

```python
from py_signals import ConfigurationError
from py_signals.visualization import (
    PlotConfig, check_backend, get_config, reset_config, set_config,
    plot_divergence_timeseries,
)

cfg = get_config()
print(isinstance(cfg, PlotConfig), cfg.default_backend, cfg.default_figsize, cfg.style)

try:
    set_config(colour="red")
except ConfigurationError as e:
    print("ConfigurationError:", e)

try:
    check_backend("bokeh")
except ConfigurationError as e:
    print(type(e).__name__, e)

print(check_backend(None))
set_config(default_backend="plotly")
fig = plot_divergence_timeseries(panel)
print(check_backend(None), type(fig).__module__)
reset_config()
print(get_config().default_backend)
```

```text
True matplotlib (10, 6) seaborn-v0_8-whitegrid
ConfigurationError: Unknown config parameter: colour (parameter: colour)
ConfigurationError Backend must be one of matplotlib, plotly, got: bokeh (parameter: backend)
matplotlib
plotly plotly.graph_objs._figure
matplotlib
```

`set_config` accepts only the attributes of `PlotConfig` and raises `ConfigurationError` for anything else, so a misspelt option fails loudly. `check_backend(None)` returns the configured default, and `check_backend` raises for any name that isn't `matplotlib` or `plotly`. Each plot function also takes `backend=` and uses it ahead of the global setting.

> **Note:** the `check_backend` error message lists the valid names in sorted order (`matplotlib, plotly`), so its text is the same on every run.

The mutable object is one module-level instance. `get_config()` returns that instance, so editing an attribute on it works the same as `set_config`, and `reset_config()` replaces it with a fresh default.

> **Warning:** every matplotlib signals plot applies the configured style, and that changes matplotlib's global `rcParams` until you undo it. `reset_config()` restores the signals configuration and also puts `rcParams` back to the values they had before the first signals plot.

```python
import matplotlib as mpl

before = mpl.rcParams["axes.titlesize"]
fig = plot_divergence_timeseries(panel, horizons=[3])
after = mpl.rcParams["axes.titlesize"]
reset_config()
print(before, after, mpl.rcParams["axes.titlesize"])
```

```text
large 14.0 large
```

The restore covers every setting the style touched, so it also undoes `rcParams` edits you made after the first signals plot. If your own figures sit next to these in one notebook, call `reset_config()` before you change `rcParams`, or wrap your figures in `matplotlib.rc_context()`.

## The divergence through time

The first figure to draw is the gap itself, by horizon, through time. It shows whether the gap is stable, whether it widens near the end of the sample, and whether the horizons move together.

`plot_divergence_timeseries` takes `horizons=` for the lines, `threshold_lines=` for horizontal reference levels, and `regime_shading=` for a shaded stretch. The shading argument is a data frame with `start`, `end` and `label` columns. By default it also draws a vertical line for every settlement (`show_settlements=True`), which crowds a weekly panel, so the next call turns that off.

```python
regimes = pd.DataFrame({"start": [pd.Timestamp("2023-01-01")],
                        "end": [pd.Timestamp("2024-06-28")],
                        "label": ["model drift"]})

fig = plot_divergence_timeseries(panel, horizons=[1, 3, 6], regime_shading=regimes,
                                 threshold_lines=[-10, 10], show_settlements=False)
ax = fig.axes[0]
print(len(fig.axes), ax.get_title(), "|", ax.get_ylabel())
print([l.get_label() for l in ax.get_lines() if not l.get_label().startswith("_")])

pfig = plot_divergence_timeseries(panel, horizons=[1, 3, 6], regime_shading=regimes,
                                  threshold_lines=[-10, 10], show_settlements=False,
                                  backend="plotly")
print([t.name for t in pfig.data])

d3 = df[df.relative_horizon == 3]
print(d3.groupby(d3.observation_date >= "2023-01-01").divergence.mean().round(2).to_dict())
```

```text
1 Divergence Time Series | Divergence
['M+1', 'M+3', 'M+6', 'Threshold: -10']
['M+1', None, '±2σ', None, '±1σ', 'M+3', 'M+6']
{False: -1.47, True: 1.5}
```

![Line chart of the M+3 divergence from 2019 to mid-2024 with a shaded stretch for the model drift in 2023 to mid-2024, rolling plus or minus 1 and 2 standard deviation bands and red threshold lines at -10 and 10.](../images/ch77_divergence_timeseries.png)

Figure: `plot_divergence_timeseries` on the matplotlib backend, with `horizons=[3]` to keep the picture readable. The M+3 gap averages -1.47 before 2023 and +1.50 after, and the shaded stretch marks where the sign flips.

The matplotlib figure has 1 axes, 3 labelled horizon lines and a labelled threshold line. The plotly figure carries the same horizons plus extra traces for the rolling bands. Those bands are drawn for the first horizon only (`M+1` here), so a reader who expects bands around each line will be misled by the legend.

The last line of the block is the check on the picture. The M+3 gap averages -1.47 USD/t before 2023 and +1.50 after. The shaded stretch marks where the sign flips, and the flip is the 5 USD/t model bias minus the carry. The figure shows a change, and the number says how big.

`show_bands` and `band_window` control the rolling plus-and-minus 1 and 2 standard deviation bands. The default window is 252 observations, which suits daily data. A weekly panel has 287 dates, so a 252-observation window covers nearly all of it. Pass a smaller `band_window` (for example 52) when you want bands that respond sooner.

For a different cut, `plot_divergence_by_target` draws a multi-panel figure with one panel per target month, and `n_recent=` sets how many recent targets to show.

## Is the panel complete

Draw this pair before you read anything else. A hole in the data, or a vintage that's older than you think, produces patterns that look like signal.

`plot_coverage_heatmap` counts observations for each date and horizon, so an empty cell is a missing stretch. `plot_vintage_audit` compares the observation date with the date of the newest input. It draws 3 panels: observation date against data vintage, the distribution of the lag between them, and how fresh the data are through time.

```python
from py_signals.visualization import plot_coverage_heatmap, plot_vintage_audit

fig = plot_coverage_heatmap(panel)
print(fig.axes[0].get_title(), "|", fig.axes[0].get_xlabel(), "|", fig.axes[0].get_ylabel())

fig = plot_vintage_audit(panel)
print([a.get_title() for a in fig.axes])

lag = (df.observation_date - df.data_vintage).dt.days
print(sorted(lag.unique().tolist()), (lag < 0).sum())
```

```text
Data Coverage by Horizon and Date | Date | Horizon
['Observation vs Data Vintage', 'Vintage Lag Distribution', 'Data Freshness Over Time', '']
[3] 0
```

Compare the figure with the numbers. The lag between observation and vintage is a constant 3 days in this scenario, and no row has a negative lag. So the lag histogram has one value and the freshness line has nothing to show. A real panel with a lag that grows or jumps would show it here first. `show_violations=True` highlights rows whose vintage is later than the observation date, and the constructors refuse those anyway (chapter 95).

For the analyst, the reading rule is short. Gaps in the coverage heatmap mean missing weeks at some horizons. A vintage lag that changes over time means older and newer fair values are not comparable.

## Distributions and seasons

Four more functions describe the gap without a time axis. Each takes the panel and returns one figure.

| Function | Question it answers |
|---|---|
| `plot_divergence_distribution` | What do the gaps look like as a whole? `by_horizon=True` splits by horizon; `current_value=` marks today's gap on the histogram |
| `plot_divergence_boxplot` | How does the spread change with horizon? (`by="relative_horizon"` by default) |
| `plot_seasonal_divergence` | Is the gap larger in some months of the year? (`freq="month"` by default) |
| `plot_divergence_heatmap` | Where in date and horizon space is the gap positive or negative? `date_freq="M"` rolls weeks up to months |

```python
from py_signals.visualization import (
    plot_divergence_boxplot, plot_divergence_distribution,
    plot_divergence_heatmap, plot_seasonal_divergence,
)

figs = {
    "distribution": plot_divergence_distribution(panel, by_horizon=True, horizons=[1, 3, 6]),
    "boxplot": plot_divergence_boxplot(panel),
    "seasonal": plot_seasonal_divergence(panel),
    "heatmap": plot_divergence_heatmap(panel, date_freq="M"),
}
for name, f in figs.items():
    print(name, len(f.axes), "|", f.axes[0].get_title())

sd = df.groupby("relative_horizon").divergence.std().round(2)
print(sd.to_dict())
```

```text
distribution 3 | M+1
boxplot 1 | Divergence Distribution by Relative Horizon
seasonal 1 | Divergence Seasonality by Month
heatmap 2 | Divergence Heatmap (divergence by relative_horizon)
{0: 3.79, 1: 5.14, 2: 6.22, 3: 8.24, 4: 9.84, 5: 12.38, 6: 13.97}
```

The standard deviation by horizon rises from 3.8 at M+0 to 14.0 at M+6, and the box plot shows the same widening. The generator makes the fair-value noise grow with horizon (3.0 + 1.5 per month), so the picture is a check that the code does what it should. In a real panel, a box that stays narrow while you expect it to widen deserves a question about the data.

Treat the seasonal plot with care in a 5-year sample. Each calendar month has only 5 or 6 years behind it, and the generator has no seasonality at all, so any pattern you see there is noise. Chapter 140 makes the same point about one window being one draw.

## Cohorts and the funnel

A cohort is one target month followed across its horizons, from M+6 down to settlement (chapter 94). Two figures draw cohorts.

`plot_cohort_paths` overlays the paths of the most recent complete cohorts, green where the gap closed and red where it didn't, with the mean path on top. `plot_funnel` takes a `ConvergenceAnalysis` and draws a fan chart: the gap against horizon, from M+6 down to settlement, with percentile bands. It needs cohorts that reach a low horizon, and this panel has M+0 rows, so it draws. Chapter 96 covers what happens when no cohort is complete.

`analyze_convergence` wants the `CohortCollection`, and a panel raises `TypeError`.

```python
from py_signals.analysis import analyze_convergence
from py_signals.visualization import plot_cohort_paths, plot_funnel

cohorts = panel.as_cohorts()
conv = analyze_convergence(cohorts)
print(len(cohorts), conv.n_cohorts, df.groupby("target_period").settlement_value.first().notna().sum())

fig = plot_cohort_paths(cohorts, n_recent=8)
print(fig.axes[0].get_title())

fig = plot_funnel(conv, cohorts=cohorts)
print(fig.axes[0].get_title())

try:
    analyze_convergence(panel)
except TypeError as e:
    print("TypeError:", e)
```

```text
72 66 66
Cohort Convergence Paths
Convergence Funnel (n=66 cohorts)
TypeError: Expected CohortCollection, got DivergencePanel
```

![Convergence funnel chart for 66 cohorts: mean and median lines with 25-75th and 5-95th percentile bands from M+6 to M+1, the bands narrowing toward settlement.](../images/ch77_funnel.png)

Figure: `plot_funnel` on the matplotlib backend. The percentile bands narrow toward settlement, while the mean rises from about -4 at M+6 to about 0 at M+1.

The collection holds 72 cohorts. The analysis uses 66, which is the number of target months that have a settlement. `plot_cohort_paths` has `highlight=` for naming targets, `color_by="outcome"` with `outcome_threshold=0.5`, and `show_mean=True`. `plot_funnel` has `percentile_bands=`, `current_cohort=` to draw one cohort's path through the bands, and `show_density=`. The title carries the cohort count so a thin funnel is visible.

The funnel is what turns a single gap into a question: given the gap at M+3 today, where do past gaps at M+3 sit in the distribution, and where did they end? It describes history. It doesn't promise a repeat.

## Convergence by divergence size

Do large gaps close more than small ones? `convergence_by_quantile` answers with a table. It lives in `py_signals.analysis`, and `plot_convergence_by_quantile` draws it.

The method, for the modeller. For each entry horizon `h` in `horizons` (default 2, 3 and 4), it takes the rows at that horizon, ranks them by the absolute gap, and cuts them into `n_quantiles` equal-count bins with `pd.qcut`. For each target month in a bin it takes the entry gap `|d_entry|` (the first row of that target in the bin) and a settlement proxy `|d_settle|`, the absolute gap at the lowest horizon the target has. Then:

```none
mean_convergence      = mean(|d_entry| - |d_settle|)
mean_compression_rate = mean((|d_entry| - |d_settle|) / |d_entry|)
convergence_rate      = share of targets with |d_settle| < convergence_threshold
```

The threshold is an absolute level in price units. A target converges when its settlement-proxy gap is under `convergence_threshold` USD/t, and the default is 0.5. `analyze_convergence` uses the same meaning, and its `absolute_threshold` argument is the clearer name. The Bayesian functions of chapter 98 use a relative fraction under a similar name, so check which module you're in.

```python
from py_signals.analysis import convergence_by_quantile
from py_signals.visualization import plot_convergence_by_quantile

q = convergence_by_quantile(panel, horizons=[3])
print(q.round(3).to_string(index=False))

q3 = convergence_by_quantile(panel, horizons=[3], convergence_threshold=3.0)
print(q3[["quantile_label", "convergence_rate", "n_cohorts"]].round(3).to_string(index=False))
print(q.n_cohorts.sum(), df.target_period.nunique())
```

```text
 quantile  horizon quantile_label  mean_entry_divergence  mean_convergence  convergence_rate  n_cohorts  mean_compression_rate
        1        3       Q1 (Low)                  1.773            -1.550             0.059         17                 -4.328
        2        3             Q2                  4.620             1.263             0.000         16                  0.215
        3        3             Q3                  7.821             4.114             0.125         16                  0.498
        4        3      Q4 (High)                 13.283            10.609             0.176         17                  0.796
quantile_label  convergence_rate  n_cohorts
      Q1 (Low)             0.588         17
            Q2             0.562         16
            Q3             0.500         16
     Q4 (High)             0.706         17
66 72
```

Read the first table from the top. The entry gap rises from 1.8 to 13.3 USD/t across the quartiles, and `mean_convergence` rises from -1.55 to +10.61. The smallest gaps widened on average, because a gap of 1.8 can only grow, and the largest closed by about 11. That's a mechanical property of binning on the absolute entry gap, and it's why the Q1 compression rate of -4.33 isn't a finding: it's a ratio over small entry values.

With the default 0.5 USD/t cut, between 0% and 18% of targets end inside the threshold in a quartile, because the settlement-proxy gap carries fair-value noise of several dollars. With 3.0 the rates run from 0.50 to 0.71 and don't rise steadily with the size of the gap: the lowest is in Q3. With 16 or 17 targets per quartile, a rate has a standard error near 0.12, so those differences are small against the noise.

The last line is a counting check. `n_cohorts` sums to 66 across the 4 rows, and the panel has 72 target months. The 66 are the targets that have an M+3 row. On weekly data a target has about 4 rows at M+3, and the function keeps the earliest one, so each target is in exactly one quantile. The 6 targets without an M+3 row are not counted. Subset the panel to the first observation of each month, as chapter 99 does, and the entry columns and counts stay the same while `mean_convergence` moves a little, because the settlement proxy is then the first M+0 date instead of the last.

```python
fig = plot_convergence_by_quantile(q3, metric="convergence_rate")
ax = fig.axes[0]
print(ax.get_title(), "|", ax.get_xlabel())

try:
    plot_convergence_by_quantile(q3, metric="bad")
except ValueError as e:
    print("ValueError:", str(e)[:60])

wide = convergence_by_quantile(panel, horizons=[2, 3, 4], convergence_threshold=3.0)
pfig = plot_convergence_by_quantile(wide, backend="plotly")
print([t.name for t in pfig.data])
```

```text
Convergence by Quantile — Convergence Rate (fraction below threshold) | Divergence Quantile
ValueError: metric must be one of ['mean_convergence', 'convergence_rate
['M+2', 'M+3', 'M+4']
```

![Bar chart of convergence rate by divergence quantile at M+3 with a 3.0 USD per tonne threshold: Q1 0.59, Q2 0.56, Q3 0.50 and Q4 0.71.](../images/ch77_convergence_by_quantile.png)

Figure: `plot_convergence_by_quantile` for the `q3` table above. The rate is not monotone in the size of the entry gap.

The plot draws grouped bars, one group per quantile and one bar per horizon, coloured by horizon. `metric=` takes `mean_convergence` (the default), `convergence_rate`, `mean_compression_rate` or `mean_entry_divergence`, and anything else raises `ValueError`.

## Assessment and posterior figures

Two figures draw results from other chapters. Neither does new analysis.

`plot_assessment_scorecard` draws the `AssessmentResult` of `assess_signal` (chapter 94) as a grid of cells: the recommendation, the confidence, the convergence probability with its credible interval, the expected return, the risk and reward, and the historical percentile. `plot_convergence_outcomes` draws the Beta posterior from `posterior_convergence_probability` (chapter 98): the posterior density on the left and the observed outcomes on the right.

```python
from py_signals import assess_signal
from py_signals.analysis import posterior_convergence_probability
from py_signals.visualization import plot_assessment_scorecard, plot_convergence_outcomes

result = assess_signal(panel, "2024-09", reference_price=110.0)
print(result)
fig = plot_assessment_scorecard(result)
print(len(fig.axes), fig._suptitle.get_text())

post = posterior_convergence_probability(panel, horizon=3)
print(post)
print(tuple(round(x, 2) for x in post.credible_interval()))
fig = plot_convergence_outcomes(post)
print([a.get_title() for a in fig.axes])
```

```text
AssessmentResult(2024-09 M+3 long/low conv_prob=0.51)
2 Signal Scorecard: 2024-09
BetaPosterior(horizon=M+3, n=63, mean=0.508, alpha=33.0, beta=32.0)
(0.39, 0.63)
['Posterior Distribution', 'Observed Outcomes (n=63)']
```

> **Note:** the label `long` on the scorecard is the library's classification of the gap's sign: the fair value sits above the forward. It describes the model against the market. It isn't advice to buy anything, and the result carries a `low` confidence next to it.

![Two panels. Left: the Beta posterior for convergence probability at M+3 with a 95 percent interval of about 0.39 to 0.63 and mean 0.508, against a flat uniform prior. Right: bars of observed outcomes, 32 converged and 31 not converged.](../images/ch77_convergence_outcomes.png)

Figure: `plot_convergence_outcomes` for the M+3 posterior. The posterior is narrow around 0.51 and the observed outcomes split 32 to 31.

`plot_convergence_outcomes` has `credible_interval=0.95` and `show_prior=True`. A posterior with a mean of 0.51 from 63 trials has a 95% interval of roughly 0.39 to 0.63, and the figure draws that spread.

Three more functions finish the set, each worth a call on your own panel. `plot_horizon_comparison` draws convergence metrics by entry horizon in 3 panels (compression rate, directional consistency and number of cohorts). `plot_divergence_return_scatter` plots the entry gap against the later convergence return, with a regression line and a confidence band. `plot_panel_summary` composes 7 panels (coverage, gap through time, distribution by horizon, funnel, cohort paths, gap against return) into one page.

```python
import warnings
from py_signals.visualization import plot_horizon_comparison, plot_panel_summary

fig = plot_horizon_comparison(panel)
print([a.get_ylabel() for a in fig.axes])

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fig = plot_panel_summary(panel)
print(len(fig.axes), [a.get_title() for a in fig.axes if a.get_title()])
print([str(w.message)[:34] for w in caught])
```

```text
['Compression Rate', 'Directional Consistency', 'Number of Cohorts']
7 ['Coverage Heatmap', 'Divergence Over Time', 'Distribution by Horizon', 'Convergence Funnel', 'Cohort Spaghetti', 'Divergence vs Return']
['This figure includes Axes that are']
```

`plot_panel_summary` on matplotlib emits one `UserWarning` about axes that `tight_layout` can't handle. The figure is fine, and the plotly version doesn't warn. The explanation plots `plot_waterfall` and `plot_feature_importance` draw a SHAP explanation of a fair value and need the `shap` extra, which this book's environment doesn't install, so they get no worked example here.

## Exporting a figure

Figures are ordinary matplotlib and plotly objects, so export is the library's own: `savefig` for matplotlib and `write_html` for plotly. In a script or a test, write into a temporary directory so nothing is left behind, and never call `.show()`.

```python
import os
import tempfile

mfig = plot_assessment_scorecard(result)
pfig = plot_assessment_scorecard(result, backend="plotly")
print(type(mfig).__module__.split(".")[0], type(pfig).__module__.split(".")[0])

with tempfile.TemporaryDirectory() as tmp:
    png = os.path.join(tmp, "scorecard.png")
    html = os.path.join(tmp, "scorecard.html")
    mfig.savefig(png, dpi=80)
    pfig.write_html(html, include_plotlyjs="cdn")
    print(os.path.getsize(png) > 0, os.path.getsize(html) > 0)
print(os.path.exists(png))
```

```text
matplotlib plotly
True True
False
```

> **Tip:** build figures without `.show()` in scripts and tests, assert on `fig.axes`, titles and labels as this chapter does, and close matplotlib figures you no longer need with `plt.close(fig)` when a loop makes many.

> **Coming from R?** the closest relatives are `autoplot()` methods in tidymodels packages. Those return `ggplot` objects you modify with `+`. The figures here return a matplotlib `Figure` or a plotly `Figure`, which you modify with each library's own API.

> **py-tidymodels Extra:** Chapter 82 covers interactive visualisations and dashboards built on `py_visualize`. The signals plots are independent of it, so you can use them without that package.

## What a picture can't show

- **A model's quality.** A tidy funnel can come from a bad model that is stable. The yardstick-style metrics in chapter 99 and the significance checks in chapter 101 say more.
- **Cause.** A shaded drift stretch says the gap changed. It doesn't say why the model drifted, and nothing here is a claim that stocks or demand move the price (chapter 119).
- **More than one window.** A figure of one sample is one draw. A pattern that appears in one stretch of data and not in another is a question about stability (chapter 140).
- **A decision.** Colours, classifications and bands describe a fair value against a market. Whether to act is a separate judgement with costs the figure doesn't include.

## Summary

- `get_config`, `set_config` and `reset_config` manage one shared `PlotConfig`; `set_config` rejects unknown names with `ConfigurationError`, and each plot takes `backend=` to override the default.
- Matplotlib signals plots change global `rcParams`, and `reset_config()` restores them to their values before the first signals plot.
- Draw `plot_coverage_heatmap` and `plot_vintage_audit` before any result, then `plot_divergence_timeseries` with `regime_shading` and `threshold_lines` for the gap through time.
- `plot_cohort_paths` and `plot_funnel` draw cohorts; `analyze_convergence` wants the `CohortCollection`.
- `convergence_by_quantile` bins by absolute entry gap with an absolute-unit threshold, and on sub-monthly data a target counts once, at its earliest observation of the entry horizon.
- Export with `savefig` or `write_html` inside a temporary directory, and never leave `.show()` in a script.

## Exercises

1. Draw `plot_divergence_timeseries` with `show_bands=True` and `band_window=52`, once for each backend. Which horizon do the plotly bands belong to, and how do you know from `pfig.data`?
2. Build `regimes` from a drift window you find yourself. Compute the M+3 mean gap inside and outside the window and check that it matches what the shading suggests.
3. Run `convergence_by_quantile` with `n_quantiles=5` and `horizons=[2, 4]`. Why does Q1 have a negative `mean_convergence` at both horizons?
4. Subset the panel to the first observation of each month (see chapter 99) and rerun `convergence_by_quantile(horizons=[3])`. Which columns of the result stay the same and which move, and why?
5. Call `set_config(default_backend="plotly")`, then draw the cohort paths and the funnel without `backend=`. What type comes back, and what do you have to reset before the next matplotlib figure?

## Further reading

Chapter 107 uses a small set of these plots in an exploratory order on the dashboard sample tables, and Chapter 108 shows the four plots the dashboard draws.
