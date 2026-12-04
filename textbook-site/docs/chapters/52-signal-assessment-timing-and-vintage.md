# Chapter 52: Assessing Signals: Timing and Vintage

Chapter 51 built a panel and a first assessment, and it returned `NO_TRADE`. That result is only useful if the inputs were available on the day they are used. This chapter asks three questions of a signal. The first is about information: did the assessment use only what was known at the as-of date? The second is about statistics: does the divergence carry any information about how the gap closes? The third is about timing: which horizon, if any, is worth entering?

The same synthetic market from chapter 51 is used throughout, built in code from a seeded generator. Two panels are compared. In one, the fundamental model sees the latent view that drives the spot price. In the other it does not. The comparison is the point of the chapter: a check that cannot separate the two panels is not much of a check.

## Learning Objectives

- Explain look-ahead bias and the three vintage layers that guard against it
- Show how `VintagedForecast` rejects a model release that postdates its observation, and correct the input
- Check that an assessment at a given `as_of` does not change when later data change
- Read `validate_signal` and its individual tests, and explain why a test can be inconclusive, and read the stability test's statistic
- Read `optimal_timing` and recognise a horizon effect that comes from the forward curve rather than the fair value

## The synthetic market

The first block imports the package and defines the generator. It is the market from chapter 51, with one argument added. `view_k` sets how much of the latent view the fundamental model can see. The default is 3.0, and 0.0 removes the view from the fair values. The block defines the function and does not print anything.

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
from py_signals.analysis import optimal_timing, test_stability, validate_signal, walk_forward_test
from py_signals.assessment import assess_signal
from py_signals.exceptions import VintageIntegrityError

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
```

## Look-ahead bias

Look-ahead bias is the use, in a test or a decision, of information that did not yet exist when the decision was taken. It ranks among the most common reasons a backtest looks better than the strategy it describes. The usual causes are a model retrained after the date it is used, a data series revised or published later, and a settlement that is known only at delivery.

The library guards against it with three vintage layers. `data_vintage` records when the underlying data became available. `model_vintage` records when the model that produced the forecast was fitted. `forecast_timestamp` records when the forecast itself was generated. Each layer must be on or before the observation date. `VintagedForecast` checks every layer present when it is built, and `align` checks `data_vintage` again after the merge. If the vintage columns are filled in correctly, a `DivergencePanel` built this way cannot attach a fundamental value to an observation that its recorded vintage postdates. The checks only see the columns that are supplied, so a missing `model_vintage` column is not checked at all.

## A model release that arrives too late

The next block adds a `model_vintage` column to the fair values. The model is released on the fifth day of each calendar quarter. A forecast made on the third day of a quarter therefore cannot have come from that release, because the release is two days in the future. The first attempt uses the release date as the model vintage for every row. The second uses the latest release on or before the observation date.

```python
fair_df, fwd_df, settle_df = make_market(view_k=3.0)


def quarter_release(d):
    """Model release on the fifth day of the calendar quarter containing d."""
    q_start = pd.Timestamp(year=d.year, month=3 * ((d.month - 1) // 3) + 1, day=1)
    return q_start + pd.Timedelta(days=5)


def last_release_on_or_before(d):
    """Latest quarterly model release that was available on date d."""
    release = quarter_release(d)
    if release > d:
        release = quarter_release(d - pd.DateOffset(months=3))
    return release


fair_naive = fair_df.copy()
fair_naive["model_vintage"] = fair_naive["observation_date"].map(quarter_release)
try:
    VintagedForecast.from_dataframe(
        fair_naive,
        observation_date="observation_date",
        target_period="target_period",
        value_col="fair_value",
        data_vintage="data_vintage",
        model_vintage="model_vintage",
    )
    print("built without error")
except VintageIntegrityError as err:
    print(type(err).__name__)
    for line in str(err).splitlines()[:4]:
        print(line)
    print("violations:", len(err.violations))

fair_fixed = fair_df.copy()
fair_fixed["model_vintage"] = fair_fixed["observation_date"].map(last_release_on_or_before)
fundamentals = VintagedForecast.from_dataframe(
    fair_fixed,
    observation_date="observation_date",
    target_period="target_period",
    value_col="fair_value",
    data_vintage="data_vintage",
    model_vintage="model_vintage",
)
print("corrected rows:", fundamentals.n_rows)
print("as_of 2023-06-30 rows:", fundamentals.as_of("2023-06-30").n_rows)
```

The naive build fails. The error names the rule, reports the count of violations, and lists the first offending rows with their lag in days. The second build uses the last release that was available on each date, and it passes. The `as_of` filter then keeps only observations dated on or before the cut-off, which is the same discipline applied at the level of rows.

```text
VintageIntegrityError
Look-ahead bias detected in VintagedForecast (model_vintage): 329 violation(s). First offenders:
 index observation_date    vintage  lag_days
     0       2021-01-04 2021-01-06         2
     1       2021-01-04 2021-01-06         2
violations: 329
corrected rows: 6370
as_of 2023-06-30 rows: 4550
```

Two details matter here. The first is that the build refuses outright; no silent warning is issued. The second is that `VintagedForecast(..., validate=False)` skips the checks, and emits a warning unless `allow_look_ahead=True` is passed. Passing that flag acknowledges that the result may contain look-ahead, so it belongs in code that is deliberately testing the behaviour.

## Point-in-time check

A simple test of a point-in-time assessment is to change everything dated after the as-of date and see whether the assessment moves. If it does, the assessment is using information from its future. The next block builds two panels. In the second, every fair value after 30 June 2023 is raised by 5, every forward price after that date is lowered by 3, and every settlement after that month is raised by 7. Both panels are then assessed as at 30 June 2023.

```python
def build_panel(fair, fwd, settle):
    """Vintage-check the three tables and align them into a DivergencePanel."""
    f = VintagedForecast.from_dataframe(
        fair,
        observation_date="observation_date",
        target_period="target_period",
        value_col="fair_value",
        data_vintage="data_vintage",
    )
    w = ForwardCurve.from_dataframe(
        fwd,
        observation_date="observation_date",
        target_period="target_period",
        value_col="forward_value",
    )
    s = Settlements.from_dataframe(
        settle,
        settlement_period="settlement_period",
        value_col="settlement_value",
    )
    return align(f, w, settlements=s, compute_divergence="simple")


panel = build_panel(fair_df, fwd_df, settle_df)

# Overwrite every value dated after the cut, then rebuild the panel.
cut = pd.Timestamp("2023-06-30")
fair_future = fair_df.copy()
fair_future.loc[fair_future["observation_date"] > cut, "fair_value"] += 5.0
fwd_future = fwd_df.copy()
fwd_future.loc[fwd_future["observation_date"] > cut, "forward_value"] -= 3.0
settle_future = settle_df.copy()
settle_future.loc[settle_future["settlement_period"] > "2023-06", "settlement_value"] += 7.0
panel_future = build_panel(fair_future, fwd_future, settle_future)

fields = ["recommendation", "convergence_probability", "current_divergence"]
for target in ["2023-09", "2023-12"]:
    print(f"target {target}")
    a = assess_signal(panel, target, as_of="2023-06-30")
    b = assess_signal(panel_future, target, as_of="2023-06-30")
    for name in fields:
        x, y = getattr(a, name), getattr(b, name)
        x = getattr(x, "value", x)
        y = getattr(y, "value", y)
        x = round(x, 6) if isinstance(x, float) else x
        y = round(y, 6) if isinstance(y, float) else y
        print(f"  {name:24s} same={x == y}  original={x}  future_changed={y}")
    print(f"  expected_return, default reference_price: "
          f"same={a.expected_return == b.expected_return}  "
          f"original={a.expected_return:.6f}  future_changed={b.expected_return:.6f}")
    a50 = assess_signal(panel, target, as_of="2023-06-30", reference_price=50.0)
    b50 = assess_signal(panel_future, target, as_of="2023-06-30", reference_price=50.0)
    print(f"  expected_return, reference_price=50.0:    "
          f"same={a50.expected_return == b50.expected_return}  "
          f"original={a50.expected_return:.6f}  future_changed={b50.expected_return:.6f}")
```

```text
target 2023-09
  recommendation           same=True  original=no_trade  future_changed=no_trade
  convergence_probability  same=True  original=0.344828  future_changed=0.344828
  current_divergence       same=True  original=-1.103423  future_changed=-1.103423
  expected_return, default reference_price: same=True  original=0.004924  future_changed=0.004924
  expected_return, reference_price=50.0:    same=True  original=0.006088  future_changed=0.006088
target 2023-12
  recommendation           same=True  original=no_trade  future_changed=no_trade
  convergence_probability  same=True  original=0.269231  future_changed=0.269231
  current_divergence       same=True  original=-1.814728  future_changed=-1.814728
  expected_return, default reference_price: same=True  original=0.004742  future_changed=0.004742
  expected_return, reference_price=50.0:    same=True  original=0.005863  future_changed=0.005863
```

![Line chart of divergence for delivery 2023-09 against observation date. A solid blue line for the original panel and a dashed orange line for the panel with later rows altered coincide until the dotted vertical line at 30 June 2023, then separate.](../images/ch52_point_in_time_check.png)

Figure: the point-in-time check drawn for one delivery month. The two panels agree on every date up to the cut-off and differ afterwards, by the shift of +8 that the alteration builds in (fair value +5, forward -3). An assessment as at 30 June reads only the part to the left of the dotted line.

Every field is identical in the two panels, for both targets. The recommendation, the convergence probability, the current divergence and the expected return do not move when the future rows change. The expected return is also identical with the default reference price and with `reference_price=50.0`, although its level differs between the two (0.004924 against 0.006088 for September 2023), because the default is the median forward price over the rows observable on 30 June 2023 and 50.0 is a different number. The default is point-in-time: it uses only rows dated on or before the as-of date, so changing later rows cannot change it.

This check covers two targets and three kinds of change to later data. It does not prove that no other dependence on later data exists, and it checks one as-of date. It does show that the history, the convergence statistics and the default reference price all stay fixed when everything after the cut is altered. The test is worth repeating for any scoring rule that is added or changed, because a rule that reads a whole-panel statistic would fail it.

The `expected_return` field is documented in the source as an illustrative heuristic, and not a calibrated forecast of return. Passing `reference_price` explicitly remains useful. It makes the scale visible in the code, and it keeps the scale fixed when the same signal is compared across several as-of dates, where the point-in-time default moves from date to date by design.

## Assessing a signal: validation

`validate_signal` runs a battery of statistical tests on the whole panel. The tests are in the `py_signals.analysis` module. The battery covers four questions. Cointegration asks whether the fair value and the forward price move together over the long run, so that their gap is stationary. The `predictive_power` test asks whether the size of the entry divergence is related to the size of the convergence beyond the baseline a random gap would show. Stability asks whether the level of the divergence has a structural break. The walk-forward test asks whether the sign of the predicted convergence is right out of sample, and compares the hit rate with the base rate.

The next block runs the battery on both panels.

```python
panels = {k: build_panel(*make_market(view_k=k)) for k in (0.0, 3.0)}

for k, p in panels.items():
    result = validate_signal(p)
    print(f"view_k={k}: verdict={result.overall_verdict.value}, "
          f"passed={len(result.passed_tests)}/{len(result.test_results)}")
    for t in result.test_results:
        print(f"  {t.test_name:16s} {t.conclusion.value:12s} p={t.p_value:.4f}")
```

```text
view_k=0.0: verdict=marginal, passed=3/4
  cointegration    pass         p=0.0000
  predictive_power fail         p=0.7712
  stability        pass         p=0.8332
  walk_forward     pass         p=0.0005
view_k=3.0: verdict=marginal, passed=1/4
  cointegration    pass         p=0.0053
  predictive_power fail         p=0.4905
  stability        fail         p=0.0000
  walk_forward     fail         p=0.7546
```

Four results need reading with care. Cointegration passes on both panels. In this market both series share the spot price, so the gap between them stays put whether or not the fundamental model has a view. A pass on cointegration says the gap is stationary. It does not say the gap predicts anything. The `predictive_power` test fails on both panels. The walk-forward test passes on the panel without a view (p = 0.0005) and fails on the panel with one (p = 0.7546), which is again the reverse of what a reader might hope for. The timing section below shows that this panel's forward premium produces convergence with no view at all, and that's a likely reason a gap-sign forecast scores well on it. The verdict is `marginal` for both, so the overall verdict does not separate the two panels. The stability test does differ between them: it passes on the panel without a view (p = 0.8332) and fails on the panel with one (p below 0.0001). That is the reverse of what a reader might hope for, and a later section explains why.

## Walk-forward and the training window

The walk-forward test trains on a rolling window of observation dates and then scores the next block of dates. The default training window is 756 dates. On this panel, with 910 observation dates, a window of that length leaves room for only two 63-day test blocks. The next block changes the training window to 400 dates, which leaves eight test blocks.

```python
for k, p in panels.items():
    for window in (756, 400):
        wf = walk_forward_test(p, train_window=window, test_window=63)
        print(f"view_k={k} train_window={window}: {wf.conclusion.value}, "
              f"p={wf.p_value:.4f}, hit_rate={wf.details.get('hit_rate', float('nan')):.3f}, "
              f"base_rate={wf.details.get('base_rate_positive', float('nan')):.3f}")
```

```text
view_k=0.0 train_window=756: pass, p=0.0005, hit_rate=0.800, base_rate=0.650
view_k=0.0 train_window=400: fail, p=0.4773, hit_rate=0.719, base_rate=0.718
view_k=3.0 train_window=756: fail, p=0.7546, hit_rate=0.650, base_rate=0.250
view_k=3.0 train_window=400: fail, p=0.8606, hit_rate=0.514, base_rate=0.603
```

![Grouped bars for two panels, view_k 0 and view_k 3, showing walk-forward hit rate against base rate for training windows of 756 and 400 dates, with the p-value printed above each pair.](../images/ch52_walk_forward_windows.png)

Figure: hit rate against base rate for each panel and window, from the same four calls as the printout. The verdict changes with the window, so it does not describe a stable property of the signal.

With the default window the test passes for the panel without a view (p = 0.0005) and fails for the panel with one (p = 0.7546). With the shorter window it fails for both (p = 0.4773 and p = 0.8606). The 400-date window was picked after seeing the default result, so that comparison is exploratory. A reader who wants to rely on either should fix the window before looking at the output. Exercise 1 asks for that.

The lesson is that a walk-forward verdict is a function of its window. A conclusion that changes when the window moves from 756 to 400 dates is not yet a conclusion.

A window can also be too short for the test to run at all. Each training window must hold at least `min_train_cohorts` cohorts, 20 by default, to fit the regression of convergence on entry divergence. A window that holds fewer is skipped. The next block uses 252 dates on the panel with a view and records any warning the call emits.

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    short = walk_forward_test(panels[3.0], train_window=252, test_window=63)

print("warnings:", len(caught), caught[0].category.__name__)
print(caught[0].message)
print(short.conclusion.value, f"p={short.p_value:.1f}")
for key in ("error", "windows_skipped_few_cohorts", "min_train_cohorts", "max_train_cohorts_seen"):
    print(f"  {key}: {short.details[key]}")
```

```text
warnings: 1 UserWarning
walk_forward_test skipped 10 window(s) whose training span held fewer than min_train_cohorts=20 cohorts (largest training window had 19). Use a longer train_window or lower min_train_cohorts.
inconclusive p=1.0
  error: Insufficient test observations: 0
  windows_skipped_few_cohorts: 10
  min_train_cohorts: 20
  max_train_cohorts_seen: 19
```

The call emits a `UserWarning` that names the number of skipped windows and the largest training window it saw. Every window was skipped, so no test block was scored, and the result is `inconclusive` with the three extra keys in `details` recording why. The largest window held 19 cohorts, one short of the default of 20. Read `inconclusive` here as "not run". A longer `train_window`, or a lower `min_train_cohorts` chosen in advance, would let it run. Lowering the threshold after seeing the warning is the same kind of after-the-fact choice that the previous paragraph cautions against, so fix both values before looking at the verdict.

## Stability

The stability test aggregates the divergence to one mean value per observation date, fits a straight line against time, and applies a CUSUM test to the residuals. The null hypothesis is that the series has no structural break, so a low p-value means instability and a pass means the null was not rejected. It tests the level of the divergence over time. It is a screen for regime shifts, and it is not a test of whether the link between entry divergence and convergence is stable. The next block calls it on both panels.

```python
for k, p in panels.items():
    stab = test_stability(p)
    print(f"view_k={k}: {stab.conclusion.value}, statistic={stab.statistic:.3f}, p={stab.p_value:.2e}")
print("5% critical value:", stab.details["critical_5pct"], "| observations:", stab.details["n_observations"])
```

```text
view_k=0.0: pass, statistic=0.622, p=8.33e-01
view_k=3.0: fail, statistic=3.469, p=7.08e-11
5% critical value: 1.36 | observations: 910
```

![Two line charts of mean divergence per observation date from 2021 to mid-2024 with a straight-line fit. The panel with no view is nearly flat near -1. The panel with a view wanders between about -19 and +11.](../images/ch52_stability_level.png)

Figure: the series the stability test works on. Without a view the mean divergence sits on a flat line, while with a view it wanders around a downward trend, which is what the large CUSUM statistic registers.

The statistic is 0.622 on the panel without a view and 3.469 on the panel with one. The 5% critical value is 1.36, so the first is well inside the no-break region and the second is more than twice the critical value, and beyond the 1% value of 1.63. The p-values are 0.8332 and 7.08e-11.

The result follows from the market design. With `view_k=3.0` the fair value contains three times a slowly moving view, so the mean divergence wanders with that view and a straight line does not describe it. With `view_k=0.0` the mean divergence is the forward premium plus noise, which has no such drift. A fail on the panel with the view therefore reflects the component that carries the information. It does not mean the signal is worse. A reader who wanted a stable divergence level would prefer the panel without a view, and a reader who wanted information in the divergence would prefer the other, so the test cannot rank the panels. It says only that the level of the divergence moves over the sample.

## Timing diagnostics

Validation asks whether a signal exists. Timing asks at which horizon it should be acted on. `optimal_timing` scores each entry horizon by the convergence it produced in the history. It reports an expected return to convergence, a convergence ratio, a hit rate and the number of observations. The objective is set by its `objective` argument. The next block runs the default objective on both panels.

```python
for k, p in panels.items():
    timing = optimal_timing(p, objective="convergence_ratio", min_observations=5)
    print(f"view_k={k}: best entry M+{timing.best_horizon}")
    cols = ["horizon_label", "expected_return", "convergence_ratio", "hit_rate", "n_observations"]
    print(timing.to_dataframe()[cols].round(3).to_string(index=False))
```

```text
view_k=0.0: best entry M+6
horizon_label  expected_return  convergence_ratio  hit_rate  n_observations
          M+6            1.386              2.276     1.000              42
          M+5            0.913              1.328     0.929              42
          M+4            0.639              0.977     0.833              42
          M+3            0.349              0.579     0.762              42
          M+2            0.171              0.294     0.643              42
view_k=3.0: best entry M+6
horizon_label  expected_return  convergence_ratio  hit_rate  n_observations
          M+6            0.455              0.082     0.548              42
          M+5            0.267              0.048     0.500              42
          M+4            0.171              0.034     0.452              42
          M+2            0.061              0.013     0.405              42
          M+3           -0.163             -0.033     0.524              42
```

On both panels the best horizon is M+6, the entry furthest from delivery. The convergence ratio is very different. It is 2.276 without a view and 0.082 with one, and the hit rate is 1.000 without a view and 0.548 with one. The best horizon is therefore not the whole story. The size of the ratio tells you whether there is anything to time.

The high ratio without a view needs explaining, because it is an artefact of how the market was built. The next block shows the mean divergence at each horizon for the panel without a view.

```python
df0 = panels[0.0].to_dataframe()
print(df0.groupby("relative_horizon")["divergence"].mean().round(3).to_string())
```

```text
relative_horizon
0   -0.003
1   -0.309
2   -0.579
3   -0.902
4   -1.221
5   -1.460
6   -1.819
```

![Two panels. Left: mean divergence against relative horizon for the panel with no view and the panel with a view, both falling toward 0 at delivery. Right: optimal_timing hit rate by entry horizon, near 1.0 at M+6 without a view and near 0.5 with one.](../images/ch52_horizon_premium_and_timing.png)

Figure: the premium and the timing result side by side. Left, the mean divergence at each horizon. Right, the hit rate that `optimal_timing` reports. The panel with no view scores far above a coin toss only because the forward premium shrinks to zero by delivery.

The divergence falls by about 0.3 for each month of horizon, from almost zero at delivery to -1.819 six months out. That fall is the forward premium of 0.3 per month in the market design, and it disappears by delivery. The fair value in this panel has no view at all. Any entry far from delivery therefore appears to converge, and the timing table reports a hit rate of 1.000 because the premium is in the forward curve. Real forward curves can carry a term of the same kind, such as carry or roll. A timing result should be read against that term before it is credited to a signal.

## What the checks establish

The information check in this chapter establishes that the vintage rules work and that the assessment, including its default reference price, uses only information dated on or before the as-of date. The validation battery gives the same overall verdict, `marginal`, on both panels. The individual tests differ: stability passes on the panel without a view and fails on the panel with one, because the level of the divergence drifts with the view. The walk-forward test passes on the panel without a view at the default window and fails there at 400 dates, so its verdict depends on the window, and at a short window it does not run, which the warning and the `details` fields report. The timing diagnostics rank horizons on both panels, and on the panel without a view the ranking comes from the forward premium. None of these results makes the synthetic signal tradeable. They do show what a convincing result would need: a window fixed in advance, a walk-forward test that actually runs, a stability result read with its scope in mind, and a timing result read against the carry in the forward curve.

## Summary

Look-ahead bias is information used before it exists. `VintagedForecast` refuses a model release that postdates its observation, and `align` re-checks the data vintage. A point-in-time check changes the future and confirms the as-of assessment does not move; the assessment passes it, including the expected return under the default reference price. `validate_signal` gave `marginal` on both panels. Cointegration passed on both because the two series share a trend, stability passed only on the panel without a view because the view makes the divergence level drift, and the walk-forward verdict on the panel without a view flips from pass to fail when the window moves from 756 to 400 dates. A walk-forward window that is too short is skipped with a `UserWarning` and `details` that report the count. `optimal_timing` ranks M+6 first on both panels, and on the panel without a view that ranking reflects the forward premium rather than a signal.

## Exercises

1. Choose two training windows for the walk-forward test before you run it, for example 500 and 600 dates. Run both on both panels and report whether the verdict changes. Explain why choosing a window after seeing the results is a form of multiple testing.
2. Edit the forward premium in `make_market` from 0.3 to 0.0, and rerun the timing block for the panel without a view. Predict the best horizon and its hit rate before you run it, then check. Explain what the result says about the source of the convergence in the earlier run.
3. Add a `forecast_timestamp` column to the fair values, set one day after each observation date, and build a `VintagedForecast` from it. Predict the exception type before you run the code, then check. Say which layer the check is protecting.
4. Explain why cointegration passes on both panels in the validation block. Describe what a test would have to measure to tell the two panels apart, and say whether the walk-forward test already does that.
5. Write a rule for choosing `reference_price` in a backtest that compares one signal across many as-of dates, given that the default is the median forward price over the rows observable on each date. Say whether you would pass a fixed value or use the default, and why. State one case where the scale would be poor and explain why the expected return would still be usable for ranking within a single date.
6. Call `walk_forward_test` on the panel with a view for `train_window` values of 252, 300, 350 and 400 with `test_window=63`. Record which calls warn, the `max_train_cohorts_seen` for each, and the first window at which the test runs. Explain why lowering `min_train_cohorts` after seeing the warning would weaken the result.
