# Chapter 96: Commodity Signals: Refinery Margins and Natural Gas

Chapters 34 and 110 treated a forecast as something to cost or to search over. Commodity signals ask a different question. A fundamental model produces a fair value for a future delivery period, such as the crack spread for July delivery. The forward market quotes a price for the same period. The gap between the two is the *divergence*. The working question is whether that gap closes as settlement approaches, and whether it closes often enough to act on.

This chapter applies the signal pipeline from the `py_signals` package to two synthetic panels. The first is a refinery crack spread, the margin a refinery earns from the difference between the value of its refined products and the cost of its crude input. The second is a Henry Hub style natural gas price. Chapter 97 applies the same pipeline to corn, copper and a power spread, so this chapter does not repeat every step in the same detail.

The data in both chapters are **synthetic**. They are generated in code from a seeded random number generator, and they exist to show the method. They are not market observations, they are not real prices, and no result in this chapter is a finding about any real market.

## Learning Objectives

- Build a vintage-aware divergence panel from a fundamental forecast, a forward curve and a set of settlements
- Filter a panel by date, horizon, delivery period and as-of cut, and confirm that the original is unchanged
- Explain why a cohort counts as complete only when it has an M+0 row, and write cohort code that does not fail when no cohort is complete
- Read the convergence, timing, validation and report outputs, and state what a `NO_SIGNAL` verdict does and does not mean
- Run the same pipeline on a weekly panel and compare the results

## The synthetic refinery panel

The generator follows the layout of notebook 13. Delivery months run from January 2022 to June 2025. For each delivery month there is one observation at each horizon, from six months before delivery down to the delivery month itself. The fundamental fair value is an 18 dollar per barrel level with a sine-wave seasonal term that peaks in summer, plus noise. The forward price is the fair value minus an initial divergence, scaled so that the divergence shrinks as the horizon shortens, plus noise that grows with distance from delivery. The realised settlement is the fair value plus a small residual.

Each observation carries two vintage dates. The underlying supply and demand data are taken as available 14 days before the observation date, and the model is taken as run 7 days before it. The vintage layers are how the package stops future information leaking into the past, and they are checked when the containers are built.

There is one deliberate change from notebook 13. The notebook generates horizons M+1 to M+6 only. As the next section explains, that choice leaves no cohort complete. This chapter adds an M+0 observation for each delivery month, so each delivery month has seven horizons.

```python
import warnings

import numpy as np
import pandas as pd

from py_signals import VintagedForecast, ForwardCurve, Settlements, align
from py_signals.analysis import analyze_convergence, expected_convergence, optimal_timing, validate_signal
from py_signals.assessment import assess_signal, create_signal_report, assess_signal_evolution

# validate_signal() calls statsmodels adfuller, which warns about its return type in this release.
warnings.filterwarnings("ignore", category=FutureWarning, module="py_signals")

def build_panel(df, settlements_df, fair_col, forward_col):
    fundamentals = VintagedForecast.from_dataframe(
        df,
        observation_date="obs_date",
        target_period="delivery_month",
        value_col=fair_col,
        data_vintage="data_vintage",
        model_vintage="model_run_date",
    )
    forwards = ForwardCurve.from_dataframe(
        df,
        observation_date="obs_date",
        target_period="delivery_month",
        value_col=forward_col,
    )
    settlements = Settlements.from_dataframe(
        settlements_df,
        settlement_period="delivery_month",
        value_col="settlement_price",
    )
    return align(fundamentals, forwards, settlements, compute_divergence="simple")

def refinery_data(seed=42):
    rng = np.random.default_rng(seed)
    rows, settled = [], []
    for delivery in pd.period_range("2022-01", "2025-06", freq="M"):
        settle_end = delivery.to_timestamp(how="end")
        seasonal = 3.0 * np.sin(2 * np.pi * (delivery.month - 4) / 12)
        for months_ahead in range(6, -1, -1):
            obs = (settle_end - pd.DateOffset(months=months_ahead)).replace(day=1)
            fair = 18.0 + seasonal + rng.normal(0, 1.5)
            convergence = 1.0 - 0.12 * (6 - months_ahead)
            divergence_init = rng.normal(0, 4.0)
            forward = fair - divergence_init * convergence + rng.normal(0, 0.8 * max(months_ahead, 0.5))
            rows.append({
                "obs_date": obs,
                "delivery_month": str(delivery),
                "model_fair_value": round(fair, 2),
                "forward_crack_spread": round(forward, 2),
                "data_vintage": obs - pd.Timedelta(days=14),
                "model_run_date": obs - pd.Timedelta(days=7),
            })
        fair_settle = 18.0 + seasonal + rng.normal(0, 1.5)
        settled.append({"delivery_month": str(delivery),
                        "settlement_price": round(fair_settle + rng.normal(0, 0.8), 2)})
    df = pd.DataFrame(rows)
    for col in ["obs_date", "data_vintage", "model_run_date"]:
        df[col] = pd.to_datetime(df[col])
    return df, pd.DataFrame(settled)

df, df_settle = refinery_data()
panel = build_panel(df, df_settle, "model_fair_value", "forward_crack_spread")
print(f"Observation rows: {len(df)}, delivery months: {df['delivery_month'].nunique()}")
print(f"Panel rows: {panel.n_rows}, horizons: {sorted(panel.horizons)}")
print(panel.to_dataframe().columns.tolist())
```

```text
Observation rows: 294, delivery months: 42
Panel rows: 294, horizons: [0, 1, 2, 3, 4, 5, 6]
['observation_date', 'target_period', 'fundamental_value', 'data_vintage', 'model_vintage', 'forward_value', 'relative_horizon', 'settlement_value', 'divergence']
```

The panel has 294 rows, which is 42 delivery months times seven horizons. The `panel.to_dataframe()` columns show the joined result: the fundamental value, the forward value, the relative horizon in months, the settlement value where it is known, and the divergence.

## Three vintage layers and `align()`

`VintagedForecast`, `ForwardCurve` and `Settlements` are the three containers. Each one checks its own inputs when it is built. `align()` then joins them on the observation date and the target period, attaches the settlement, and computes the divergence. With `compute_divergence="simple"` the divergence is the fundamental value minus the forward value, so a positive number means the model sits above the market.

The vintage checks are the first line of defence. The table below confirms the lag between each vintage date and its observation date. A negative lag would mean that data arrived after the observation it describes, which the containers refuse to accept.

```python
lags = pd.DataFrame({
    "data_lag_days": (df["obs_date"] - df["data_vintage"]).dt.days,
    "model_lag_days": (df["obs_date"] - df["model_run_date"]).dt.days,
})
print(lags.describe().round(1).to_string())
print("violations:", int((lags < 0).sum().sum()))
```

```text
       data_lag_days  model_lag_days
count          294.0           294.0
mean            14.0             7.0
std              0.0             0.0
min             14.0             7.0
25%             14.0             7.0
50%             14.0             7.0
75%             14.0             7.0
max             14.0             7.0
violations: 0
```

The synthetic lags are fixed by construction, so the standard deviation is zero. Real vintage lags vary, and a real panel should show that spread. The point of the check is not the numbers here but the habit of looking at them.

## Point-in-time filters

A `DivergencePanel` is immutable. Each filter returns a new panel, and the original is left alone. This matters when the same panel is sliced several ways, because a slice cannot silently change the data behind another slice.

`filter_dates()` narrows the observation dates. `at_target()` keeps one delivery period. `as_of()` returns the panel as it stood at a given date, which is the view a trader would have had on that day.

```python
near = panel.filter_dates(start="2023-01-01", end="2023-12-31")
summer = panel.at_target("2023-07")
snapshot = panel.as_of("2023-06-01")
print(f"full: {panel.n_rows} rows, 2023 only: {near.n_rows} rows")
print(f"at_target('2023-07'): {summer.n_rows} rows, horizons {sorted(summer.horizons)}")
print(f"as_of('2023-06-01'): {snapshot.n_rows} rows, latest observation {snapshot.date_range[1].date()}")
print(f"original panel unchanged: {panel.n_rows} rows")
```

```text
full: 294 rows, 2023 only: 84 rows
at_target('2023-07'): 7 rows, horizons [0, 1, 2, 3, 4, 5, 6]
as_of('2023-06-01'): 140 rows, latest observation 2023-05-01
original panel unchanged: 294 rows
```

The `as_of()` cut is the point-in-time discipline in one call. Nothing dated after the cut is visible in the snapshot. Chapter 110 relied on the same idea when it refused to refit a model on future rows.

## Cohorts and the settlement gate

A *cohort* is one delivery period followed through time. The July 2023 cohort, for example, holds every observation whose target is July 2023, arranged from six months out to delivery.

A cohort is **complete** when it has reached settlement. That is a narrower test than it sounds. The alignment step attaches a settlement value only to rows at relative horizon zero or later, so a cohort is complete only if it has an M+0 row carrying a settlement value. A settlements table that already lists a period does not make its cohort complete.

```python
cohorts = panel.as_cohorts()
complete = cohorts.filter_complete()
incomplete = cohorts.filter_incomplete()
deep = cohorts.by_horizon_count(min_horizons=5)
print(f"cohorts: {cohorts.n_cohorts}, complete: {complete.n_cohorts}, incomplete: {incomplete.n_cohorts}, with >= 5 horizons: {deep.n_cohorts}")
path = complete.mean_path()
print(path.dtypes.to_dict())
print(path.round(3).to_string(index=False))
```

```text
cohorts: 42, complete: 42, incomplete: 0, with >= 5 horizons: 42
{'relative_horizon': dtype('int64'), 'mean_divergence': dtype('float64'), 'std_divergence': dtype('float64'), 'n_cohorts': dtype('int64')}
 relative_horizon  mean_divergence  std_divergence  n_cohorts
                0            0.162           1.198         42
                1           -0.186           1.986         42
                2            0.029           2.658         42
                3            0.290           3.141         42
                4           -0.483           4.158         42
                5           -0.480           4.871         42
                6            0.787           6.563         42
```

`mean_path()` averages the divergence at each horizon across complete cohorts. Its columns are integer and float, which is what a plotting library expects.

The mean path is a good place to see why the filter matters. The next block plots it with a band of one standard deviation.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(path["relative_horizon"], path["mean_divergence"], "o-", label="Mean divergence")
ax.fill_between(
    path["relative_horizon"],
    path["mean_divergence"] - path["std_divergence"],
    path["mean_divergence"] + path["std_divergence"],
    alpha=0.2,
    label="Plus or minus one standard deviation",
)
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.invert_xaxis()
ax.set_xlabel("Relative horizon (months to delivery)")
ax.set_ylabel("Mean divergence ($/bbl)")
ax.set_title("Mean convergence path, synthetic refinery panel")
ax.legend()
plt.close(fig)
print("plot built from the non-empty mean_path")
```

```text
plot built from the non-empty mean_path
```

![Line chart of mean divergence in dollars per barrel against relative horizon from 6 to 0 with a shaded band of plus or minus one standard deviation that narrows toward delivery.](../images/ch53_mean_convergence_path.png)

Figure: the mean path from the block above, drawn from the non-empty `mean_path()` frame. The mean hovers near zero at every horizon, and the band, one standard deviation, narrows from about 6.6 at M+6 to about 1.2 at M+0.

Now look at one cohort in detail. The July 2023 cohort settled at 19.67 dollars per barrel. Its compression rate is the fraction of its initial divergence that closed by settlement.

```python
summer_cohort = cohorts["2023-07"]
print(f"target {summer_cohort.target_period}, complete: {summer_cohort.is_complete}")
print(f"realised settlement: {summer_cohort.realized_settlement:.2f}")
print(f"compression rate: {summer_cohort.compression_rate():.3f}")
for h in summer_cohort.horizons:
    print(f"  M+{h}: {summer_cohort.divergence_at_horizon(h):+.2f}")
```

```text
target 2023-07, complete: True
realised settlement: 19.67
compression rate: 0.290
  M+0: -2.43
  M+1: -2.04
  M+2: +5.80
  M+3: -1.41
  M+4: -0.64
  M+5: -5.66
  M+6: -4.44
```

![Bar chart of the July 2023 cohort divergence in dollars per barrel at horizons M+6 to M+0. All bars are negative except M+2.](../images/ch53_july2023_cohort.png)

Figure: the July 2023 cohort printed above. Six of the seven entries are below zero, and the single positive bar at M+2 shows how one path can change sign between months.

### The plotting failure in notebook 13

Notebook 13 has one failing cell, the one that plots the mean path. It raises `TypeError: ufunc 'isfinite' not supported for the input types`. The filter calls in the same cell are not at fault. The cause is the settlement gate described above. Without an M+0 row, no cohort is complete, so `filter_complete()` returns an empty collection. `mean_path()` then returns an empty frame built from column names alone, so its columns have object dtype rather than numbers. `fill_between` tries to test those columns for finite values and fails.

The working form is the one above. Add the M+0 observation, so cohorts complete and the mean path has numeric columns. Check `n_complete` before plotting if you cannot be sure the data reach settlement. The notebook itself has not been changed, and this chapter's data differ from it on exactly this point.

## Convergence by horizon

`analyze_convergence()` takes the cohort collection and returns a `ConvergenceAnalysis`. Its `summary()` reports the share of cohorts whose divergence has converged by settlement. `compare_horizons()` gives a table by entry horizon.

```python
conv = analyze_convergence(cohorts)
print(conv.summary())
print(conv.compare_horizons().round(3).to_string(index=False))
```

```text
Convergence Analysis: n=42 completed cohorts
============================================================

Settlement pct_converged: 24%  (same rate on every horizon row)

Horizon | Mean Div | Compression | Direction   | Pct Converged
        | ($/bbl)  | Rate ($/mo) | Consistency | by Settlement
--------+----------+-------------+-------------+--------------
M+6     | +0.79    | --          | --          | 24%
M+5     | -0.48    | 1.99        | 74%         | 24%
M+4     | -0.48    | 0.12        | 45%         | 24%
M+3     | +0.29    | 0.86        | 67%         | 24%
M+2     | +0.03    | 0.43        | 52%         | 24%
M+1     | -0.19    | 0.46        | 60%         | 24%
 horizon  compression_rate  directional_consistency  n_cohorts  mean_divergence  std_divergence
       6               NaN                      NaN         42            0.787           6.563
       5             1.986                    0.738         42           -0.480           4.871
       4             0.122                    0.452         42           -0.483           4.158
       3             0.863                    0.667         42            0.290           3.141
       2             0.432                    0.524         42            0.029           2.658
       1             0.456                    0.595         42           -0.186           1.986
```

Read the table with care. Only 24 per cent of cohorts had converged by settlement, and that single figure appears on every row. The compression rate in the table is labelled in dollars per month, which is a different unit from the fraction returned by `compression_rate()` on a single cohort. The directional consistency column is the share of steps on which the divergence moved towards zero. At M+5 that share is 74 per cent, but at M+4 it is 45 per cent, below a coin toss. The pattern is not monotonic, and a single horizon should not be read on its own.

## Timing and expected convergence

`optimal_timing()` asks which entry horizon has the best convergence record. Its default objective is `"convergence_ratio"`, a mean-to-spread ratio of convergence. The other valid objectives are `"return"` and `"hit_rate"`. Notebook 13 passes `"sharpe"`, which the current release treats as a deprecated alias for `"convergence_ratio"`, so this chapter uses the current names.

`expected_convergence()` answers a narrower question: if a position is entered at a given horizon, what convergence should be expected, with a confidence interval?

```python
for objective in ["convergence_ratio", "return", "hit_rate"]:
    timing = optimal_timing(panel, objective=objective)
    metrics = timing.horizon_metrics[timing.best_horizon]
    print(f"{objective:<18} best M+{timing.best_horizon}  hit rate {metrics.hit_rate:.3f}  days {metrics.expected_convergence_days:.0f}")
for h in [3, 4, 5, 6]:
    est = expected_convergence(panel, entry_horizon=h)
    print(f"M+{h}: point {est.point_estimate:.2f}  90% CI [{est.ci_lower:.2f}, {est.ci_upper:.2f}]  success {est.historical_success_rate:.3f}  n={est.n_observations}")
```

```text
convergence_ratio  best M+6  hit rate 0.881  days 105
return             best M+6  hit rate 0.881  days 105
hit_rate           best M+6  hit rate 0.881  days 105
M+3: point 0.89  90% CI [0.30, 1.48]  success 0.571  n=42
M+4: point 1.75  90% CI [1.08, 2.42]  success 0.738  n=42
M+5: point 1.87  90% CI [0.91, 2.84]  success 0.619  n=42
M+6: point 3.86  90% CI [2.85, 4.87]  success 0.881  n=42
```

![Two panels. Left: point estimates with 90 percent intervals of expected convergence at entry horizons M+3 to M+6, rising from about 0.9 to 3.9 dollars per barrel. Right: bars of historical success rate for the same horizons with a dashed line at 0.5.](../images/ch53_expected_convergence.png)

Figure: the four `expected_convergence` estimates and their success rates. The intervals are wide and each rests on 42 cohorts, so the rise with horizon says how far the premium has to shrink. It does not say how much a trade will earn.

On this panel the three objectives agree, and they all choose M+6. That agreement is a property of this sample and not a general result. The expected convergence rises with entry horizon, but the intervals are wide and each estimate rests on 42 cohorts. The M+6 point estimate of 3.86 dollars per barrel is a historical summary of this synthetic data. It forecasts nothing about what a trade will earn.

## Validation and the signal report

`validate_signal()` runs four tests: cointegration between the fundamental and forward series, the power of the divergence to anticipate the next move, stability of that power over time, and walk-forward performance. Each test returns a conclusion, and the four combine into an overall verdict and a confidence level.

`create_signal_report()` runs the assessment, the validation, the convergence analysis and the timing analysis in one call, and returns a summary.

```python
validation = validate_signal(panel)
print("\n".join(validation.summary().splitlines()[:10]))
print(validation.overall_verdict, validation.confidence)
print("passed:", validation.passed_tests, "failed:", validation.failed_tests)
```

```text
Signal Validation Results
============================================================
Overall Verdict: INVALID
Confidence: low

Individual Tests:
  cointegration             | INCONCLUSIVE | stat=+0.000 | p=1.0000
  predictive_power          | FAIL         | stat=+0.197 | p=0.5784
  stability                 | INCONCLUSIVE | stat=+0.000 | p=1.0000
  walk_forward              | INCONCLUSIVE | stat=+0.000 | p=1.0000
OverallVerdict.INVALID ValidationConfidence.LOW
passed: [] failed: ['predictive_power']
```

The `predictive_power` test fails, and the other three are inconclusive, each for a reason recorded in the test's `details`. Cointegration reports that both series are already stationary, so it needs an I(1) series that this panel does not offer. Stability and walk-forward report insufficient data: the panel has 48 observation dates, and the stability test needs at least 252 and the walk-forward test needs at least 819 (the default training window of 756 plus a test window of 63). The verdict is `INVALID`, which is the right answer for this panel. Nothing in the generator links the divergence at one horizon to the move at the next, so there is no signal to find, and the test is right to say so. A useful pipeline is one that can say no.

```python
report = create_signal_report(panel)
print(report.overall_verdict)
print(report.summary())
```

```text
NO_SIGNAL
============================================================
SIGNAL ASSESSMENT REPORT
============================================================
Overall Verdict: NO_SIGNAL
Recommendation: no_trade
Confidence: low

Panel Summary:
  n_observations: 294
  n_targets: 42
  date_range: 2021-07-01 to 2025-06-01
  has_divergence: True

Key Findings:
  - Panel contains 294 observations across 42 target periods
  - Signal recommendation: NO TRADE (confidence: low)
  - Statistical validation: 0/4 tests passed (invalid)
  - Mean compression rate: 0.772 across 42 cohorts
  - Directional consistency: 59.5%
  - Optimal entry horizon: M+6 (Sharpe: 0.99, hit rate: 88.1%)
============================================================
```

The report's key findings are worth reading against the validation. The mean compression rate looks healthy at 0.772, and the best entry horizon has an 88.1 per cent hit rate. Both figures describe the cohorts that happened to converge. The validation says the divergence does not predict the next move, and the recommendation follows the validation. A high hit rate with a failed `predictive_power` test is a pattern to distrust.

## A live assessment

`assess_signal()` makes a point-in-time call for one target. It takes the latest observation date in the panel and the delivery period nearest to it.

```python
latest = panel.to_dataframe()["observation_date"].max()
rows = panel.to_dataframe()
live = rows[rows["observation_date"] == latest].sort_values("relative_horizon")
target = str(live.iloc[0]["target_period"])
assessment = assess_signal(panel, target, as_of=latest)
print(target, assessment.recommendation.value, assessment.direction.value,
      assessment.strength.value, assessment.confidence.value)
print(f"current divergence {assessment.current_divergence:.2f}, z {assessment.historical_context.z_score:.2f}")
evolution = assess_signal_evolution(panel, target_period="2024-06")
print(evolution[["observation_date", "recommendation", "strength", "current_divergence"]].tail(3).to_string(index=False))
```

```text
2025-06 no_trade short weak low
current divergence -1.08, z -1.08
             observation_date recommendation strength  current_divergence
2024-04-01 23:59:59.999999999       no_trade     none                0.70
2024-05-01 23:59:59.999999999       no_trade     none               -0.48
2024-06-01 23:59:59.999999999       no_trade     none                0.29
```

The live call is `no_trade`, with a weak short direction and low confidence. The recommendation is the one the validation supports. `assess_signal_evolution()` shows the same call through time for a fixed delivery period, so a trader can see whether a signal is strengthening or flickering before acting on it.

## Natural gas: weekly observations

The natural gas panel has a different structure. Observations are weekly, on Mondays, rather than monthly. The forward curve is in contango, with a premium of 0.25 in summer months, and in backwardation, with a discount of 0.20, in the winter months. The fundamental value follows a seasonal pattern with a slow downward trend. Each cohort therefore holds several observations per horizon.

The function below builds that panel and reuses `build_panel()`, so the vintage checks and the settlement gate are the same as before.

```python
def natural_gas_data(seed=123):
    rng = np.random.default_rng(seed)
    rows, settled = [], []
    weeks = pd.date_range("2021-01-04", "2024-06-28", freq="W-MON")
    for delivery in pd.period_range("2021-07", "2024-12", freq="M"):
        settle_end = delivery.to_timestamp(how="end")
        month = delivery.month
        seasonal = 2.0 * np.sin(2 * np.pi * (month - 4) / 12)
        trend = -0.15 * ((delivery.year - 2021) + month / 12)
        base = 4.0 + seasonal + trend
        settled.append({"delivery_month": str(delivery),
                        "settlement_price": round(max(base + rng.normal(0, 0.4), 1.0), 2)})
        winter = month in [11, 12, 1, 2]
        for obs in weeks:
            months_ahead = (delivery.year - obs.year) * 12 + (delivery.month - obs.month)
            if months_ahead < 0 or months_ahead > 6:
                continue
            fair = base + rng.normal(0, 0.3 + 0.1 * months_ahead)
            contango = -0.20 if winter else 0.25
            convergence = 1.0 - 0.12 * (6 - months_ahead)
            divergence_init = rng.normal(0, 1.2)
            forward = fair - divergence_init * convergence + contango + rng.normal(0, 0.2 * months_ahead)
            rows.append({
                "obs_date": obs,
                "delivery_month": str(delivery),
                "model_fair_value": round(max(fair, 1.0), 2),
                "forward_price": round(max(forward, 0.8), 2),
                "data_vintage": obs - pd.Timedelta(days=1),
                "model_run_date": obs - pd.Timedelta(days=1),
            })
    df = pd.DataFrame(rows)
    for col in ["obs_date", "data_vintage", "model_run_date"]:
        df[col] = pd.to_datetime(df[col])
    return df, pd.DataFrame(settled)

gas_df, gas_settle = natural_gas_data()
gas_panel = build_panel(gas_df, gas_settle, "model_fair_value", "forward_price")
gas_cohorts = gas_panel.as_cohorts()
print(f"gas rows: {len(gas_df)}, panel rows: {gas_panel.n_rows}")
print(f"complete cohorts: {gas_cohorts.n_complete} of {gas_cohorts.n_cohorts}")
print(analyze_convergence(gas_cohorts).compare_horizons().round(3).to_string(index=False))
```

```text
gas rows: 1184, panel rows: 1184
complete cohorts: 36 of 42
 horizon  compression_rate  directional_consistency  n_cohorts  mean_divergence  std_divergence
       6               NaN                      NaN         36           -0.351           1.620
       5             0.281                    0.583         36           -0.168           1.308
       4             0.288                    0.639         36           -0.016           0.926
       3            -0.156                    0.306         36           -0.259           1.034
       2             0.404                    0.722         36           -0.052           0.596
       1             0.104                    0.611         36           -0.068           0.464
```

![Top: mean fundamental value and forward price at M+3 by delivery calendar month for the natural gas panel, both peaking in July. Bottom: bars of mean divergence by delivery month, positive in January, February and November and negative in March to October.](../images/ch53_gas_seasonal_curve.png)

Figure: natural gas at M+3 by delivery month. Fair value and forward share the seasonal shape, and the forward sits above it in most months, which is the contango and backwardation pattern built into the generator.

Six of the 42 delivery months are incomplete. The weekly data stop on 28 June 2024, so the cohorts for July to December 2024 never reach an M+0 observation inside the data. The gate does its job: those cohorts are not counted as complete, and the convergence table is built from 36 cohorts.

The compression figures are mixed. At M+4 the directional consistency is 64 per cent, but at M+3 it falls to 31 per cent, and the compression rate is negative. Weekly data give more steps per cohort, so the consistency figures carry more weight, and they still do not show a stable pattern across horizons.

```python
gas_report = create_signal_report(gas_panel)
print(gas_report.overall_verdict)
print([line for line in gas_report.summary().splitlines() if line.startswith("Recommendation")])
gas_validation = validate_signal(gas_panel)
print(gas_validation.overall_verdict, gas_validation.confidence, gas_validation.failed_tests)
replay = gas_panel.as_of("2023-01-02")
print(f"replay at 2023-01-02: {replay.n_rows} rows, latest observation {replay.date_range[1].date()}")
```

```text
NO_SIGNAL
['Recommendation: no_trade']
OverallVerdict.INVALID ValidationConfidence.LOW ['predictive_power']
replay at 2023-01-02: 645 rows, latest observation 2023-01-02
```

The gas panel gets the same verdict as the refinery panel: `NO_SIGNAL`, and the `predictive_power` test failing. The replay shows what the panel looked like on 2 January 2023, using only the rows dated on or before that day. Replaying a historical date is the cheapest check that a live decision rule would have behaved sensibly at the time, and it is the check that a backtest which uses future data would fail.

## Summary

This chapter ran the signal pipeline on two synthetic commodity panels. The containers check the vintage dates when they are built, and `align()` joins them into a divergence panel. Filters return new panels, and `as_of()` gives a point-in-time view. A cohort is complete only when it carries an M+0 settlement row. Notebook 13 leaves that row out, which makes its cohort plotting fail on an empty `mean_path()`. Adding the row is the working form.

On both panels, the validation returned `INVALID` and the report returned `NO_SIGNAL`. That is the correct answer for data generated without any built-in link between the divergence and the next move. The useful habit is to read the failed test before the attractive summary statistics, which in this chapter were a 0.772 mean compression rate and an 88.1 per cent hit rate at M+6.

## Exercises

1. Remove the M+0 rows from the refinery generator by changing the `range(6, -1, -1)` loop to `range(6, 0, -1)`. Run `filter_complete()` and `mean_path()` and report `n_complete` and the dtypes of the mean path. Explain why the plot block cannot run on that output.
2. Change the refinery seed from 42 to 7 and then to 99. Report the overall verdict from `validate_signal()` for each seed. Does any seed produce `VALID` or `MARGINAL`?
3. Using the gas panel, call `expected_convergence()` at entry horizons 3 to 6 and compare the point estimates with the refinery values in this chapter. Explain, using the fact that the gas panel has 36 cohorts, why the intervals should be read with care.
4. Use `as_of()` to replay the refinery panel on 2023-01-02, 2023-07-01 and 2024-01-01. For each cut, print the number of rows and the latest observation date. Explain why the row counts grow between cuts.
5. Explain in a short paragraph why `create_signal_report()` can show a mean compression rate of 0.772 and a best hit rate of 88.1 per cent while `validate_signal()` returns `INVALID`. Refer to the difference between a descriptive summary and a test of forecasting power.
