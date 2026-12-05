# Signals quick start

*Recipes for `py_signals`, the package in this repository. The standalone mirror imports the same names from `py_tidysignals`. Every recipe builds its own synthetic frame with `numpy.random.default_rng`.*

The package answers one question: how far is a fundamental fair value from the forward curve, and does that gap close as the settlement month approaches? The recipes below follow the usual order: build the two inputs, align them into a `DivergencePanel`, add settlements, then analyse.

## Setup and synthetic inputs

The first block imports the public names and defines a helper that builds weekly fundamental forecasts and forward prices. Later recipes reuse it. The divergence is the fundamental value minus the forward price, so its mean is close to `bias`.

```python
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

from py_signals import (
    DivergencePanel,
    ForwardCurve,
    VintagedForecast,
    align,
)
from py_signals.analysis.bayesian import posterior_convergence_probability

warnings.filterwarnings("ignore")


def make_inputs(start="2022-01-01", end="2023-12-31", bias=2.0, seed=42):
    """Return (fundamental_df, forward_df) with weekly Friday observations and six forward months each."""
    rng = np.random.default_rng(seed)
    obs_dates = pd.date_range(start, end, freq="W-FRI")
    targets = pd.date_range(
        pd.Timestamp(start) + pd.DateOffset(months=1),
        pd.Timestamp(end) + pd.DateOffset(months=6),
        freq="MS",
    )
    fund_rows, fwd_rows = [], []
    for obs in obs_dates:
        for target in targets:
            ahead = (target.year - obs.year) * 12 + (target.month - obs.month)
            if 1 <= ahead <= 6:
                seasonal = 3.0 * np.sin(2 * np.pi * target.month / 12)
                tp = target.strftime("%Y-%m")
                fund_rows.append({
                    "observation_date": obs,
                    "target_period": tp,
                    "value": 45.0 + seasonal + bias + rng.normal(0, 2.0),
                    "data_vintage": obs - timedelta(days=7),
                    "model_vintage": obs - timedelta(days=7),
                    "forecast_timestamp": obs,
                })
                fwd_rows.append({
                    "observation_date": obs,
                    "target_period": tp,
                    "price": 45.0 + seasonal + rng.normal(0, 0.5),
                })
    return pd.DataFrame(fund_rows), pd.DataFrame(fwd_rows)


fund_df, fwd_df = make_inputs()
print(f"Fundamental rows: {len(fund_df)}, forward rows: {len(fwd_df)}")
```

## Recipe 1: Build a VintagedForecast

A `VintagedForecast` holds fundamental model outputs, one value per observation date and target period. Each row carries a `data_vintage`, the date the model's inputs were known. The constructor checks that the vintage is not later than the observation date, so look-ahead errors are caught when the object is built.

```python title="Illustrative: NameError. NameError: name 'VintagedForecast' is not defined"
forecast = VintagedForecast.from_dataframe(
    fund_df,
    observation_date="observation_date",
    data_vintage="data_vintage",
    target_period="target_period",
    value_col="value",
)
print(f"Rows: {forecast.n_rows}")
print(f"Target periods: {len(forecast.target_periods)}")
```

## Recipe 2: Build a ForwardCurve

A `ForwardCurve` holds the market forward prices observed on each date for each target month. It is built the same way, with the price column named by `value_col`.

```python title="Illustrative: NameError. NameError: name 'ForwardCurve' is not defined"
curve = ForwardCurve.from_dataframe(
    fwd_df,
    observation_date="observation_date",
    target_period="target_period",
    value_col="price",
)
print(f"Rows: {curve.n_rows}")
print(f"Observation dates: {len(curve.observation_dates)}")
```

## Recipe 3: Align and compute divergence

`align(forecast, curve)` joins the two on observation date and target period and returns a `DivergencePanel`. Each row gains a `divergence` column, the fundamental value minus the forward price, and a `relative_horizon` column, the number of months between the observation and the target.

```python title="Illustrative: NameError. NameError: name 'align' is not defined"
panel = align(forecast, curve)
df = panel.to_dataframe()
print(f"Panel rows: {panel.n_rows}, horizons: {panel.horizons}")
print(f"Mean divergence: {df['divergence'].mean():.2f}")
```

## Recipe 4: Add settlements and read cohorts

A cohort is one target month followed through its horizons. It becomes complete when a settlement value is attached. The block below attaches a synthetic settlement to every target month that is at least two months old, then counts the cohorts.

```python title="Illustrative: NameError. NameError: name 'np' is not defined"
rng = np.random.default_rng(7)
cutoff = df["observation_date"].max() - pd.DateOffset(months=2)
settled = df.groupby("target_period")["forward_value"].mean()
settled = settled + rng.normal(0, 0.5, len(settled))
df["settlement_value"] = df["target_period"].map(
    lambda tp: settled[tp] if pd.Timestamp(tp) < cutoff else np.nan
)
settled_panel = DivergencePanel(df)

cohorts = settled_panel.as_cohorts()
print(f"Cohorts: {cohorts.n_cohorts}, complete: {cohorts.n_complete}")
print(f"Incomplete: {cohorts.filter_incomplete().n_cohorts}")
```

## Recipe 5: Slice by date and horizon

Every filter returns a new panel. `as_of` keeps observations on or before a date, `at_horizon` keeps one horizon or a set of horizons, and `filter_dates` keeps an observation window. The original panel is unchanged.

```python title="Illustrative: NameError. NameError: name 'settled_panel' is not defined"
snapshot = settled_panel.as_of("2023-01-01").at_horizon([1, 2, 3])
print(f"As of 2023-01-01, horizons 1-3: {snapshot.n_rows} rows")

window = settled_panel.filter_dates(start="2023-01-01", end="2023-06-30")
print(f"Observation window 2023 H1: {window.n_rows} rows")
print(f"Original panel rows: {settled_panel.n_rows}")
```

## Recipe 6: Normalise divergence for comparison

Raw divergence is in price units. `z_score` standardises each value against a rolling window of history, and `percentile_rank` gives its rank within that window on a 0 to 100 scale. Both leave early rows empty, because the rolling window needs some history first.

```python title="Illustrative: NameError. NameError: name 'settled_panel' is not defined"
z_panel = settled_panel.z_score(window=52)
pct_panel = settled_panel.percentile_rank(window=52)
z = z_panel.to_dataframe()["divergence_zscore"]
pct = pct_panel.to_dataframe()["divergence_percentile"]
print(f"z-score: {z.notna().sum()} values, sd {z.std():.2f}")
print(f"percentile: {pct.notna().sum()} values, median {pct.median():.1f}")
```

## Recipe 7: Read the convergence path

`mean_path()` on a collection of complete cohorts gives the average divergence at each horizon. It shows how divergence changes as settlement approaches on this panel.

```python title="Illustrative: NameError. NameError: name 'settled_panel' is not defined"
path = settled_panel.as_cohorts().filter_complete().mean_path()
print(path.round(2).to_string(index=False))
```

## Recipe 8: Convergence probability with a Beta posterior

`posterior_convergence_probability` scores each complete cohort at one horizon as converged or not, against its M+0 settlement row, and returns a `BetaPosterior`. The cohort's M+0 row must exist. A panel without settlement rows raises `InsufficientDataError`. This recipe therefore uses a small panel built with explicit M+0 rows, which keeps the example self-contained.

```python title="Illustrative: NameError. NameError: name 'np' is not defined"
def convergence_panel(n_targets=40, seed=42):
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2020-01-01")
    rows = []
    for k in range(n_targets):
        target = base + pd.DateOffset(months=k)
        settle = rng.uniform(0.1, 0.9)
        for h in range(0, 7):
            obs = target - pd.DateOffset(months=h)
            value = settle if h == 0 else 0.5 + 0.2 * h + rng.normal(0, 0.05)
            rows.append({
                "observation_date": obs,
                "target_period": target.strftime("%Y-%m"),
                "fundamental_value": 50.0 + value,
                "forward_value": 50.0,
                "divergence": value,
                "relative_horizon": h,
                "data_vintage": obs - pd.Timedelta(days=1),
                "settlement_value": 50.0 if h == 0 else float("nan"),
            })
    return DivergencePanel(pd.DataFrame(rows))


conv_panel = convergence_panel()
post = posterior_convergence_probability(conv_panel, horizon=3)
lo, hi = post.credible_interval(0.90)
print(f"n = {post.n_observations}, posterior mean = {post.mean:.3f}")
print(f"90% credible interval = [{lo:.3f}, {hi:.3f}]")
```

## Recipe 9: Assess one target period

`assess_signal(panel, target_period)` summarises the signal for one settlement month: a recommendation, a confidence level, and the convergence probability, using the history in the panel. It needs enough history, so the call below uses the panel from recipe 8, which has 40 targets.

```python title="Illustrative: NameError. conv_panel comes from the recipe above"
from py_signals import assess_signal

target = conv_panel.target_periods[-1]
result = assess_signal(conv_panel, target)
print(f"Target: {target}")
print(f"Recommendation: {result.recommendation.value}")
print(f"Confidence: {result.confidence.value}")
print(f"Convergence probability: {result.convergence_probability:.1%}")
```

## Recipe 10: Detect regime breaks

`detect_regime_breaks` scores the panel's metric over time and returns one row per observation, with a rolling z-score, CUSUM statistics, and an `is_break` flag. Count the flagged rows to see how many breaks were found. With the settings in the block, the flag fires on 75 of the 100 observations in this synthetic series, so the window and threshold need tuning to the series before the flags mean anything.

```python title="Illustrative: NameError. settled_panel comes from the recipe above"
from py_signals.analysis import detect_regime_breaks

breaks = detect_regime_breaks(settled_panel, window=12, threshold=3.0)
print(f"Observations scored: {len(breaks)}")
print(f"Flagged as breaks: {int(breaks['is_break'].sum())}")
print(list(breaks.columns))
```

## A stacked panel is scored inside each series

`half_life_by_target` on one series is one row per target month. Stack a second series in `group` and the frame gains a `group` column, one AR(1) per `(group, target_period)`. The first series' half-life does not move. `convergence_by_quantile`, `test_cointegration` and the other one-number tests raise `ConfigurationError` and name the groups. Chapter 148 prints the Brent and WTI pair.

## Where to go next

- The chapter on Bayesian convergence and panel operations covers the posterior in depth, including regime splits and how the estimate tightens as cohorts settle.
- `py_signals.analysis` holds the convergence, timing and validation functions, and `py_signals.assessment` holds the signal assessor used in recipe 9.
- Chapters 104 to 109 are a tutorial block: three tables to a panel (193), the tidymodels bridge on the dashboard sample tables (194), evaluating a signal with IC, hit rate, inference and trades (195), exploring a panel (196), the dashboard Signals tab (197) and a study checklist (198).
- Every number in this guide comes from synthetic inputs. Replace the helpers with your own aligned inputs before drawing any conclusion.
