# Chapter 97: Commodity Signals: Corn, Copper and the PSV-TTF Spread

Chapter 96 ran the signal pipeline on a refinery crack spread and on natural gas. This chapter runs the same pipeline on three other synthetic panels, and each one stresses a different part of the method. The corn panel has weekly observations, a growing-season volatility pattern and a fraction of cohorts whose divergence widens instead of closing. The copper panel has a price level in the thousands of dollars, so its divergence is measured in dollars per tonne and its scale differs from everything else in the chapter. The PSV-TTF spread is a difference between two gas hubs, which can be close to zero and can be negative, and it carries a crisis-shaped episode in its data.

The data are **synthetic**. Each panel is generated in code from a seeded random number generator, and each generator follows the layout of the matching notebook (notebooks 15, 16 and 17). The data illustrate the method. They are not market prices, the crisis shape is a stylised curve and not a record of any real episode, and no result here is a finding about a real market.

Each code block in this chapter can be run on its own. The helper `build_panel()` is defined again here, so the chapter does not depend on chapter 96.

## Learning Objectives

- Build a divergence panel from weekly and monthly synthetic panels that have different structures
- Explain why the compression rate and the expected convergence depend on the price level and scale of a commodity
- Use a z-score to read a divergence against its own recent history
- Interpret a spread panel, where the divergence can cross zero, and choose the divergence method that suits it
- Compare several panels in one table, and replay a panel at a historical date with `as_of()`

## Shared setup

The first block imports the package, defines the panel builder, and suppresses one library warning about the statsmodels return type. The builder joins the three containers and computes a simple divergence, which is the fundamental value minus the forward value. The simple method is the right choice for every panel in this chapter. The alternative `"percentage"` and `"log"` methods are ill-defined when the forward value can cross zero, and the PSV-TTF spread can do exactly that.

```python
import warnings

import numpy as np
import pandas as pd

from py_signals import VintagedForecast, ForwardCurve, Settlements, align
from py_signals.analysis import analyze_convergence, expected_convergence, optimal_timing, validate_signal
from py_signals.assessment import assess_signal, create_signal_report, assess_signal_evolution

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
```

## Corn: weekly observations and convergence failures

The corn generator has three features worth noticing. Observations are weekly within each month, so each horizon contributes up to four rows per delivery month. The noise scale is higher in the growing season, April to July, to mimic a weather premium, and it is lower in the off-season. And in about 15 per cent of observations the divergence widens instead of closing. That last feature is there to show what a convergence failure looks like in a panel.

The generator builds the panel, prints the cohort counts and the convergence table, and runs the two headline checks.

```python
def corn_data(seed=456):
    rng = np.random.default_rng(seed)
    rows, settled = [], []
    trend = {2020: -0.3, 2021: 0.0, 2022: 0.8, 2023: 0.5, 2024: 0.2}
    for delivery in pd.period_range("2020-12", "2024-09", freq="M"):
        settle_end = delivery.to_timestamp(how="end")
        month = delivery.month
        seasonal = 1.2 * np.cos(2 * np.pi * (month - 6.5) / 12)
        base = 5.20 + seasonal + trend.get(delivery.year, 0.0)
        for months_ahead in range(6, -1, -1):
            first = (settle_end - pd.DateOffset(months=months_ahead)).replace(day=1)
            for week in range(4):
                obs = first + pd.Timedelta(days=7 * week)
                if obs > settle_end:
                    continue
                fair = base + rng.normal(0, 0.15)
                if obs.month in [4, 5, 6, 7]:
                    vol_mult = 1.8
                elif obs.month in [8, 9]:
                    vol_mult = 1.3
                else:
                    vol_mult = 1.0
                noise_scale = 0.25 * months_ahead * vol_mult
                convergence = 1.0 - 0.08 * (6 - months_ahead)
                divergence_init = rng.normal(0, 0.6)
                if rng.random() < 0.15:
                    convergence = 1.0 + 0.05 * (6 - months_ahead)
                forward = fair - divergence_init * convergence + rng.normal(0, noise_scale)
                rows.append({
                    "obs_date": obs,
                    "delivery_month": str(delivery),
                    "model_fair_value": round(max(fair, 2.5), 4),
                    "forward_price": round(max(forward, 2.5), 4),
                    "data_vintage": obs - pd.Timedelta(days=2),
                    "model_run_date": obs - pd.Timedelta(days=1),
                })
        settle_fair = base + rng.normal(0, 0.25)
        settled.append({"delivery_month": str(delivery),
                        "settlement_price": round(max(settle_fair + rng.normal(0, 0.4), 2.5), 4)})
    df = pd.DataFrame(rows)
    for col in ["obs_date", "data_vintage", "model_run_date"]:
        df[col] = pd.to_datetime(df[col])
    return df, pd.DataFrame(settled)

corn_df, corn_settle = corn_data()
corn_panel = build_panel(corn_df, corn_settle, "model_fair_value", "forward_price")
corn_cohorts = corn_panel.as_cohorts()
print(f"corn rows: {len(corn_df)}, complete cohorts: {corn_cohorts.n_complete} of {corn_cohorts.n_cohorts}")
print(analyze_convergence(corn_cohorts).compare_horizons().round(3).to_string(index=False))
print(validate_signal(corn_panel).overall_verdict, create_signal_report(corn_panel).overall_verdict)
```

```text
corn rows: 1288, complete cohorts: 46 of 46
 horizon  compression_rate  directional_consistency  n_cohorts  mean_divergence  std_divergence
       6               NaN                      NaN         46           -0.169           1.782
       5             0.372                    0.543         46           -0.030           1.352
       4             0.091                    0.522         46           -0.015           1.197
       3             0.061                    0.522         46           -0.157           1.133
       2             0.072                    0.500         46           -0.123           0.933
       1             0.390                    0.739         46            0.029           0.490
OverallVerdict.INVALID NO_SIGNAL
```

![Two bar charts for corn. Left: standard deviation of divergence by horizon falling from about 1.8 at M+6 to about 0.5 at M+1. Right: directional consistency by horizon, close to the 0.5 coin-toss line except M+1 at about 0.74.](../images/ch54_corn_convergence.png)

Figure: the corn convergence table. The spread of the gap shrinks steadily toward delivery, but the share of steps that move toward zero stays near a coin toss until the last month.

All 46 corn cohorts are complete, because the weekly observations run through the settlement month of every delivery period. The compression rates are small: 0.061 at M+3 and 0.091 at M+4, and the directional consistency sits close to 50 per cent at most horizons. The table is consistent with the generator, which closes the divergence only partly and adds a 15 per cent chance of widening at each observation.

The verdict is `INVALID`, with the `predictive_power` test failing, and the report says `NO_SIGNAL`. Those are the same two outcomes as chapter 96. Two different commodities with different structures both produce no signal here, which is the expected result for panels with no built-in link. The useful thing to check is whether the pipeline reports that without fuss.

## Copper: scale, z-scores and expected convergence

The copper generator has a much higher price level, with fair values near 7,500 to 11,000 dollars per tonne. A macro cycle with a two-year period and a slow uptrend sets the level, and a seasonal term of 80 dollars is added on top. In about 15 per cent of observations there is a supply disruption that pushes the forward down by between 50 and 200 dollars. The panel is clipped to 5,500 and 11,000 so that prices stay in a realistic band.

Copper shows two practical points. First, the divergence is measured in dollars per tonne and has a standard deviation near 289, so any threshold should be set in those units. Second, a rolling z-score lets a divergence be read against its own recent history, which is the way to compare a copper gap in 2020 with one in 2024. The block below builds the z-score for the M+4 horizon.

```python
def copper_data(seed=789):
    rng = np.random.default_rng(seed)
    origin = pd.Timestamp("2019-01-01")

    def macro(t):
        years = (t - origin).days / 365.25
        return 7500 + 800 * np.sin(2 * np.pi * years / 2.0 + 0.5) + 400 * years

    rows, settled = [], []
    for delivery in pd.period_range("2019-07", "2025-03", freq="M"):
        settle_end = delivery.to_timestamp(how="end")
        month = delivery.month
        for months_ahead in range(6, -1, -1):
            obs = (settle_end - pd.DateOffset(months=months_ahead)).replace(day=1)
            if obs < origin or obs > pd.Timestamp("2024-09-30"):
                continue
            fair = macro(obs) + 80 * np.sin(2 * np.pi * (month - 2) / 12) + rng.normal(0, 120)
            carry = months_ahead * 18
            disruption = -rng.uniform(50, 200) if rng.random() < 0.15 else 0.0
            convergence = 1.0 - 0.12 * (6 - months_ahead)
            divergence_init = rng.normal(0, 250)
            forward = fair + carry + disruption - divergence_init * convergence + rng.normal(0, 60 * months_ahead)
            rows.append({
                "obs_date": obs,
                "delivery_month": str(delivery),
                "model_fair_value": round(float(np.clip(fair, 5500, 11000)), 2),
                "forward_price": round(float(np.clip(forward, 5500, 11000)), 2),
                "data_vintage": obs - pd.Timedelta(days=1),
                "model_run_date": obs - pd.Timedelta(days=1),
            })
        settle_fair = np.clip(macro(settle_end) + 80 * np.sin(2 * np.pi * (month - 2) / 12) + rng.normal(0, 120), 5500, 11000)
        settled.append({"delivery_month": str(delivery),
                        "settlement_price": round(settle_fair + rng.normal(0, 60), 2)})
    df = pd.DataFrame(rows)
    for col in ["obs_date", "data_vintage", "model_run_date"]:
        df[col] = pd.to_datetime(df[col])
    return df, pd.DataFrame(settled)

cu_df, cu_settle = copper_data()
cu_panel = build_panel(cu_df, cu_settle, "model_fair_value", "forward_price")
cu_cohorts = cu_panel.as_cohorts()
print(f"copper rows: {len(cu_df)}, complete cohorts: {cu_cohorts.n_complete} of {cu_cohorts.n_cohorts}")
print([line for line in analyze_convergence(cu_cohorts).summary().splitlines() if "pct_converged" in line])
print(cu_panel.to_dataframe()["divergence"].describe().round(1).to_string())
```

```text
copper rows: 462, complete cohorts: 63 of 69
['Settlement pct_converged: 0%  (same rate on every horizon row)']
count     462.0
mean      -57.5
std       289.1
min     -1108.6
25%      -196.4
50%       -48.0
75%       103.5
max       908.5
```

Only 63 of the 69 copper cohorts are complete. The observation window ends in September 2024, so the six delivery months from October 2024 onwards have no M+0 row inside the data, and the gate treats them as incomplete.

The `pct_converged` line reads 0 per cent for every horizon. That figure is what the convergence summary reports on this panel, and it does not measure how well the divergence behaves in dollars. Treat it as a prompt to check the convergence threshold before drawing a conclusion. The next block turns to the z-score.

```python
cu_z = cu_panel.z_score(window=24).to_dataframe()
m4 = cu_z[cu_z["relative_horizon"] == 4].sort_values("observation_date")
print(f"M+4 rows with a z-score: {m4['divergence_zscore'].notna().sum()}")
print(m4[["observation_date", "divergence", "divergence_zscore"]].dropna().tail(3).round(2).to_string(index=False))
print(f"expected convergence at M+4: {expected_convergence(cu_panel, entry_horizon=4).point_estimate:.1f} $/t")
```

```text
M+4 rows with a z-score: 55
             observation_date  divergence  divergence_zscore
2024-07-01 23:59:59.999999999      466.75               1.74
2024-08-01 23:59:59.999999999      189.50               0.93
2024-09-01 23:59:59.999999999     -132.51              -0.37
expected convergence at M+4: 176.1 $/t
```

![Two stacked line charts for copper at M+4. Top: raw divergence in dollars per tonne against observation date, between about -900 and +500. Bottom: its 24-observation rolling z-score, mostly inside plus or minus 2 with dashed lines at plus and minus 2.](../images/ch54_copper_zscore.png)

Figure: copper at M+4 in raw dollars and as a z-score. The z-score starts only once 24 observations exist, and it puts the divergence on a scale where a threshold of 2 means the same thing in any year.

The z-score is undefined until the 24-observation window is filled, which is why 55 M+4 rows carry a value. The printed rows are the last three with a value. The divergence of 466.75 dollars per tonne in July 2024 is 1.74 standard deviations above its recent mean. That is a moderately high reading, and the z-score is the right way to say so. The `expected_convergence()` estimate of 176.1 dollars per tonne at M+4 is in the same units as the divergence, so compare it with the divergence in dollars. A percentage is the wrong unit.

## PSV-TTF: a spread that crosses zero

The PSV-TTF panel is a location spread. It is the price of gas at the Italian PSV hub minus the price at the Dutch TTF hub, in euros per megawatt hour. The spread can be near zero and can be negative, so a percentage or log divergence is not defined for it. Notebook 17 therefore uses `compute_divergence="simple"`, and this chapter does the same.

The generator has a base level, a seasonal term, and a Gaussian crisis overlay centred on October 2022. The fair value responds to the crisis slowly and with a smaller amplitude, and the forward price carries a market premium above the fair value during the episode. The settlement reflects the full size of the episode. The shape is stylised and is there to show how a model that lags an event looks in the data. It is not a record of the actual price path in 2022.

The next block builds the panel, prints the convergence table for the spread, and shows the average divergence by calendar year. The year split makes the crisis visible in the data.

```python
def psv_ttf_data(seed=2024):
    rng = np.random.default_rng(seed)
    origin = pd.Timestamp("2020-01-01")
    crisis_centre = (pd.Timestamp("2022-10-01") - origin).days / 365.25
    rows, settled = [], []
    for delivery in pd.period_range("2020-07", "2025-06", freq="M"):
        settle_end = delivery.to_timestamp(how="end")
        month = delivery.month
        seasonal = 1.2 * np.sin(2 * np.pi * (month - 4) / 12)
        for months_ahead in range(6, -1, -1):
            obs = (settle_end - pd.DateOffset(months=months_ahead)).replace(day=1)
            if obs < origin or obs > pd.Timestamp("2024-12-31"):
                continue
            distance = (obs - origin).days / 365.25 - crisis_centre
            crisis_bump = 4.5 * np.exp(-0.5 * (distance / 0.35) ** 2)
            model_response = 2.5 * np.exp(-0.5 * (distance / 0.5) ** 2)
            fair = max(0.2, 1.5 + seasonal + model_response + rng.normal(0, 0.15))
            market_premium = crisis_bump - model_response
            winter_premium = 0.3 * max(0.0, np.sin(2 * np.pi * (month - 4) / 12))
            convergence = 1.0 - 0.10 * (6 - months_ahead)
            divergence_init = rng.normal(0, 0.6)
            forward = fair + market_premium + winter_premium + divergence_init * convergence + rng.normal(0, 0.08 * months_ahead)
            rows.append({
                "obs_date": obs,
                "delivery_month": str(delivery),
                "model_fair_value": round(fair, 4),
                "forward_spread": round(max(0.1, forward), 4),
                "data_vintage": obs - pd.Timedelta(days=1),
                "model_run_date": obs - pd.Timedelta(days=1),
            })
        distance_s = (settle_end - origin).days / 365.25 - crisis_centre
        actual_crisis = 3.8 * np.exp(-0.5 * (distance_s / 0.4) ** 2)
        settle_value = 1.5 + seasonal + actual_crisis + rng.normal(0, 0.12)
        settled.append({"delivery_month": str(delivery),
                        "settlement_price": round(max(0.2, settle_value), 4)})
    df = pd.DataFrame(rows)
    for col in ["obs_date", "data_vintage", "model_run_date"]:
        df[col] = pd.to_datetime(df[col])
    return df, pd.DataFrame(settled)

psv_df, psv_settle = psv_ttf_data()
psv_panel = build_panel(psv_df, psv_settle, "model_fair_value", "forward_spread")
psv_cohorts = psv_panel.as_cohorts()
print(f"psv rows: {len(psv_df)}, complete cohorts: {psv_cohorts.n_complete} of {psv_cohorts.n_cohorts}")
print(analyze_convergence(psv_cohorts).compare_horizons().round(3).to_string(index=False))
psv_rows = psv_panel.to_dataframe()
psv_rows["year"] = psv_rows["observation_date"].dt.year
print(psv_rows.groupby("year")["divergence"].agg(["mean", "std"]).round(3).to_string())
```

```text
psv rows: 399, complete cohorts: 54 of 60
 horizon  compression_rate  directional_consistency  n_cohorts  mean_divergence  std_divergence
       6               NaN                      NaN         54           -0.437           0.944
       5             0.195                    0.556         54            0.053           0.786
       4             0.041                    0.519         54           -0.189           0.680
       3            -0.121                    0.370         54           -0.357           0.788
       2             0.083                    0.593         54           -0.379           0.678
       1             0.084                    0.593         54           -0.358           0.713
       mean    std
year              
2020 -0.194  0.542
2021  0.022  0.544
2022 -0.913  0.940
2023 -0.177  0.760
2024 -0.089  0.499
```

![Top: monthly mean fundamental value and forward spread for PSV-TTF in euros per megawatt hour from 2020 to 2024, with the forward rising to about 5.4 in 2022 while the fundamental peaks near 4. Bottom: mean divergence, strongly negative through 2022.](../images/ch54_psvttf_crisis.png)

Figure: the 2022 episode in the PSV-TTF panel. The forward spread rises further than the fair value, and the mean divergence falls to about -2 before returning to near zero.

The yearly table shows the episode. Mean divergence in 2022 is -0.913 euros per megawatt hour, against values between roughly -0.2 and 0.0 in the other years, and its standard deviation is the largest of any year. The crisis is in the data, and the panel is sensitive to it. The table also shows that the spread is a different kind of object from the other three panels. Its divergence is small in absolute terms and changes sign, so the z-score and percentile tools from the previous section are the natural way to read it.

Six of the 60 PSV-TTF cohorts are incomplete, the ones whose M+0 observations fall after the data window closes in December 2024.

## Comparing panels in one table

The three panels can be compared on the same measures. The block below loops over them, collects the cohort counts, the best entry horizon from `optimal_timing()`, the validation verdict and the report verdict. It is a convenient way to see the common pattern, and the differences between rows matter as much as the rows themselves.

```python
verdicts = []
for name, panel_obj in [("corn", corn_panel), ("copper", cu_panel), ("psv_ttf", psv_panel)]:
    cohorts_obj = panel_obj.as_cohorts()
    timing = optimal_timing(panel_obj)
    validation_obj = validate_signal(panel_obj)
    verdicts.append({
        "panel": name,
        "complete": f"{cohorts_obj.n_complete}/{cohorts_obj.n_cohorts}",
        "best_horizon": f"M+{timing.best_horizon}",
        "validation": validation_obj.overall_verdict.value,
        "failed_tests": ",".join(validation_obj.failed_tests) or "none",
        "report": create_signal_report(panel_obj).overall_verdict,
    })
print(pd.DataFrame(verdicts).to_string(index=False))
```

```text
  panel complete best_horizon validation                   failed_tests      report
   corn    46/46          M+6    invalid               predictive_power   NO_SIGNAL
 copper    63/69          M+6    invalid cointegration,predictive_power   NO_SIGNAL
psv_ttf    54/60          M+6   marginal                           none WEAK_SIGNAL
```

Every panel's timing analysis picks M+6, the longest horizon. That is the same pattern as chapter 96, and it is a reminder that the timing measure rewards the horizon with the largest divergence to close, not necessarily the one with the most reliable signal. The validation results differ. Corn and copper fail the `predictive_power` test, and copper also fails cointegration. The PSV-TTF spread is `MARGINAL`, with no failed tests, and its report reads `WEAK_SIGNAL`. A `MARGINAL` validation is still not a tradeable signal, and the report is the more cautious of the two readings.

A table like this is a useful review step when several commodities share a desk. It puts the same checks next to each other, so a panel that passes one test and fails another stands out. It also keeps the cohort counts in view. A panel with 46 complete cohorts and one with 63 do not carry the same weight, and the table makes that difference visible rather than leaving it in a footnote.

## Live assessment and point-in-time replay

The last block makes a live call for the PSV-TTF panel, using the same method as chapter 96, and then replays the panel at a historical date. The replay is the test that matters for a backtest, because it shows what the panel contained on that day and nothing after it.

```python
psv_latest = psv_panel.to_dataframe()["observation_date"].max()
psv_live = psv_panel.to_dataframe()
psv_live = psv_live[psv_live["observation_date"] == psv_latest].sort_values("relative_horizon")
psv_target = str(psv_live.iloc[0]["target_period"])
psv_assessment = assess_signal(psv_panel, psv_target, as_of=psv_latest)
print(psv_target, psv_assessment.recommendation.value, psv_assessment.direction.value,
      psv_assessment.strength.value, psv_assessment.confidence.value)
evolution = assess_signal_evolution(psv_panel, target_period="2023-01")
print(evolution[["observation_date", "recommendation", "strength"]].tail(3).to_string(index=False))
replay = psv_panel.as_of("2022-09-01")
print(f"replay at 2022-09-01: {replay.n_rows} rows, latest observation {replay.date_range[1].date()}")
```

```text
2024-12 no_trade short none low
             observation_date recommendation strength
2022-11-01 23:59:59.999999999       no_trade moderate
2022-12-01 23:59:59.999999999       no_trade moderate
2023-01-01 23:59:59.999999999       no_trade     none
replay at 2022-09-01: 203 rows, latest observation 2022-08-01
```

The live call for the most recent observation is `no_trade`, with no strength and low confidence. The evolution for the January 2023 delivery period shows `no_trade` throughout the last three observations, and the strength moves from moderate in late 2022 to none in January 2023. The replay at 1 September 2022 contains 203 rows, and its latest observation is dated 1 August 2022. Nothing from September 2022 onwards is visible in that view, which is the property a backtest needs.

## Summary

This chapter applied the pipeline to a corn panel with weekly data and convergence failures, a copper panel measured in dollars per tonne, and a PSV-TTF spread that can cross zero and carries a stylised crisis episode. Each stresses a different part of the method. The corn and copper panels both fail the `predictive_power` test, and the PSV-TTF spread passes it with a `MARGINAL` verdict and a `WEAK_SIGNAL` report. None of the three panels gives a tradeable signal, and the live call for the spread is `no_trade`.

Scale matters in practice. The compression rate and the expected convergence are in the units of the price, so copper needs thresholds in dollars per tonne and a z-score to read a gap against its own history. A spread needs the simple divergence, because the percentage and log forms are not defined when the spread crosses zero. The cohort gate applies in every case, and an incomplete cohort is excluded rather than counted.

When you read a new panel, a sensible order is the one this chapter follows. Check the cohort counts first, because a small complete set limits every later statistic. Then read the validation tests, and only then the convergence and timing tables. The summary statistics are the most attractive part of the output and the least able to show that a pattern is absent.

## Exercises

1. Set the corn generator's convergence-failure probability from 0.15 to 0.0 and rebuild the panel. Report the convergence table and the validation verdict. Explain which of the two changes you expect to see most clearly, and check your expectation.
2. For the copper panel, compute the z-score at horizons 2, 4 and 6 with `z_score(window=24)`. Report how many rows at each horizon have a value, and explain why the counts differ.
3. Rebuild the PSV-TTF panel with the crisis overlay removed (set `crisis_bump` and `model_response` to zero, and `actual_crisis` to zero). Compare the yearly mean divergence table with the one in this chapter. Explain what the change tells you about the 2022 values.
4. Use `as_of()` to replay the corn panel on 2022-06-01 and 2023-06-01. For each cut, print the row count and the latest observation date, and explain why the second cut has more rows.
5. Explain in a short paragraph why a percentage divergence should not be used for the PSV-TTF spread, referring to the sign of the spread and to the warning that `build_panel()` avoids by using the simple method.
