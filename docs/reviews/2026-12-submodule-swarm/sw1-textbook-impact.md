# SW1 textbook impact: py_signals

A panel with one series is unchanged. A panel whose `group` column has two or more labels is now scored inside each series, or refused when the function can only return one pooled number.

## What changed

No public name was added, removed, or deprecated.

`DivergencePanel.z_score(window=252, within="month")`, `percentile_rank(window=252, within=None)`, `seasonal_z_score(window=252, freq="month")`, `deseasonalize(freq="month", value_col="divergence", out_col=None)` and `seasonal_metrics(freq="month", value_col="divergence")` keep today's result when `group` is absent or has one label. With two or more labels, the window or the calendar mean is computed inside each series. `seasonal_metrics` then includes a `group` column.

`half_life_by_target(panel, *, value_col="divergence", method="ar1", dt=1.0, min_obs=5, ci=True, ci_method="basic", alpha=0.05, n_resamples=1000, block_length=None, rng=None, as_frame=True, as_of=None)` does the same. With `as_frame=True` and more than one group, the frame gains a leading `group` column. With `as_frame=False`, the dict is keyed by `(group, target_period)`.

`signal_rank_autocorrelation(panel, lags=None, *, as_of=None)` and `signal_divergence_autocorrelation(panel, lags=6, horizon=None, *, as_of=None)` put `group` in front of the existing columns when the panel stacks series.

`test_cointegration`, `test_stability`, `walk_forward_test`, `convergence_by_quantile` and `detect_regime_breaks` raise `ConfigurationError` on a stacked panel. The message names the groups and the function. `as_cohorts` already did this.

`DivergenceExplainer.explain` accepts `TreeExplainer.expected_value` as a scalar or a one-element array. The rolling features it builds (`divergence_ma5`, `divergence_std5`) stay inside each series.

## Chapters, quickstarts and API pages

`textbook/textbook/chapters/78-signals-carry-half-life-and-inference.md`, the sentence "half_life_by_target fits one AR(1) per target month, ordered by observation date." That is still what you get from a panel with no `group` column. On a stacked panel the fit is one AR(1) per `(group, target_period)`, and the frame has a `group` column. The worked call on that page (`half_life_by_target(panel, rng=1)`) does not pass a group, so its printed columns stay valid.

`textbook/textbook/chapters/54-commodity-signals-grains-metals-and-spreads.md` calls `cu_panel.z_score(window=24)` on one copper series. That call is unchanged.

`textbook/textbook/chapters/77-signals-plots-and-plot-config.md` builds `convergence_by_quantile` on one panel and draws it with `plot_convergence_by_quantile`. A stacked panel now raises before the table is built. The chapter's single-series table is unchanged.

`textbook/textbook/quickstart/SIGNALS_GUIDE.md` was not re-read line by line. It should pick up the same sentence as chapter 78 if it shows `half_life_by_target` as one row per target month with no mention of `group`.

## New sections worth writing

Title: One row per series when the panel is stacked.

Two hubs that share a target month are two series. `half_life_by_target` on the stacked panel returns both, and the hub you already measured on its own is unchanged. Functions that can only return one number, such as `test_cointegration`, refuse the stacked panel and name the hubs.

Ran on 3 Dec 2026, `dt` left at 1, `ci=False`, 24 business days, AR(1) coefficient 0.3:

```
target_period  n  half_life
      2024-06 24   0.459834
```

Same Brent path stacked with a WTI path:

```
group target_period  n  half_life
brent       2024-06 24   0.459834
  wti       2024-06 24   0.201509
```

`test_cointegration` on that stacked panel raises `ConfigurationError`: `Panel has 2 groups ['brent', 'wti']; filter to one series before test_cointegration(). Stacked groups would mix series.`

## Figures that would help

A two-row table is enough: same target month, two groups, two half-lives, with the single-series half-life repeated so the reader can see it survived the stack. A z-score panel of series A alone next to series A taken out of a stack would show the same idea for `z_score`. I did not draw that figure. The test `test_z_score_of_series_a_ignores_series_b` is the check.
