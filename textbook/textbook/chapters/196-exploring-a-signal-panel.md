# Chapter 107: Exploring a signal panel before you trust it

Before scoring a signal, look at the panel it is scored on. This tutorial is an exploratory data analysis (EDA) pass over a `DivergencePanel`: what `align()` kept and dropped, how the relative horizons are populated, where the divergence is large, how cohorts travel toward settlement, and whether the vintage discipline held. The panel is built from the bundled sample tables (synthetic, see Chapter 105), so every figure and number below comes from code you can run. Nothing here is investment advice.

## Learning Objectives

- Read `alignment_report` and the settlement coverage as a data audit
- Explain relative horizons and why only M+0 rows carry a settlement
- Find an outlier regime with a ranked table, a time-series plot and a heatmap
- Compare divergence distributions by horizon with quantiles and `plot_divergence_distribution`
- Move from a panel to cohorts: `as_cohorts()`, `filter_complete()`, the mean path, `plot_cohort_paths` and `plot_funnel`
- Check vintage discipline with `plot_vintage_audit`
- Use an EDA checklist that says what to look at and what counts as a red flag

Chapter 100 documents each plot function and `PlotConfig`; this page uses a small set of them to answer EDA questions in order. Run the blocks from the repository root (they read the sample tables and write PNGs into `textbook/textbook/images/signals_tutorial/`).

## Build the panel

The block refits a linear regression of the spread on its three drivers at 94 forecast dates (2019-01 to 2026-10) with `signals_from_workflow(..., assess=False)` and keeps the panel. Every later block starts the same way.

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
result = signals_from_workflow(WF, VINTAGES[12:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False)
panel = result.panel
df = panel.to_dataframe()
print(type(panel).__name__, "| rows", panel.n_rows, "| forecast dates", df.observation_date.nunique(),
      "| target periods", df.target_period.nunique())
print("columns:", df.columns.tolist())
print(df.head(3).round(2).to_string(index=False))
```

```text
DivergencePanel | rows 564 | forecast dates 94 | target periods 99
columns: ['observation_date', 'target_period', 'fundamental_value', 'data_vintage', 'forward_value', 'relative_horizon', 'settlement_value', 'divergence']
observation_date target_period  fundamental_value data_vintage  forward_value  relative_horizon  settlement_value  divergence
      2019-01-01       2019-01              10.10   2019-01-01           8.86                 0               NaN        1.24
      2019-01-01       2019-02               8.13   2019-01-01           6.78                 1               NaN        1.35
      2019-01-01       2019-03               8.21   2019-01-01           7.66                 2               NaN        0.54
```

## The data audit: alignment report and coverage

`alignment_report` is a dictionary the panel keeps from `align()`. It counts the rows that came in, the rows that survived, the M+0 forward rows dropped, the rows dropped by a vintage lag, and the settlement values cleared from rows observed before the month ended.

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
result = signals_from_workflow(WF, VINTAGES[12:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False)
panel = result.panel
df = panel.to_dataframe()
print("alignment_report:")
for k, v in panel.alignment_report.items():
    print(f"  {k:32s} {v}")

print()
print(panel.summary())
by_h = df.groupby("relative_horizon").agg(rows=("divergence", "size"), forecast_dates=("observation_date", "nunique"),
                                          with_settlement=("settlement_value", lambda s: int(s.notna().sum())),
                                          mean_div=("divergence", "mean"), std_div=("divergence", "std"))
print(by_h.round(2).to_string())
```

```text
alignment_report:
  fundamental_rows                 564
  forward_rows                     564
  panel_rows                       564
  dropped_m0_forward_rows          0
  dropped_vintage_lag_rows         0
  cleared_premature_settlements    180

DivergencePanel Summary
============================================================
Rows: 564
Observation Date Range: 2019-01-01 to 2026-10-01
Unique Observation Dates: 94
Unique Target Periods: 99
Horizons: [0, 1, 2, 3, 4, 5]

Divergence Statistics:
  Mean:  -0.1861
  Std:   11.4940
  Min:   -78.8491
  25%:   -2.4668
  50%:   1.2810
  75%:   5.3944
  Max:   30.6083

Settlement Coverage:
  Settled: 36 (6.4%)
  Pending: 528 (93.6%)
                  rows  forecast_dates  with_settlement  mean_div  std_div
relative_horizon                                                          
0                   94              94               36     -0.99    17.32
1                   94              94                0     -0.72    12.78
2                   94              94                0     -0.58    10.70
3                   94              94                0     -0.13     9.57
4                   94              94                0      0.41     8.58
5                   94              94                0      0.91     7.35
```

Three observations follow from the numbers. First, `relative_horizon` is the number of months between the observation date and the target month, so M+0 is the delivery month's own first observation. Second, only M+0 rows carry a settlement value: `align()` clears the settlement on every row observed before the month ends (the `cleared_premature_settlements` count), so no earlier row can see its own outcome. Third, the sample's settlements cover 36 months (2023-10 to 2026-09), so only 36 of the 99 target periods are complete, however many forecast dates there are. That limit, not the number of observation rows, sets how many cohorts a settlement-based assessment can learn from.

## Where is the divergence large?

Rank the rows first, then draw them. A table finds the extreme rows; a picture shows whether they cluster.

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
result = signals_from_workflow(WF, VINTAGES[12:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False)
panel = result.panel
df = panel.to_dataframe()
import matplotlib
matplotlib.use("Agg")
from py_signals.visualization import plot_divergence_timeseries, plot_divergence_heatmap

cols = ["observation_date", "target_period", "relative_horizon", "fundamental_value", "forward_value", "divergence"]
print("largest negative divergences")
print(df.nsmallest(6, "divergence")[cols].round(2).to_string(index=False))
print("\nlargest positive divergences")
print(df.nlargest(4, "divergence")[cols].round(2).to_string(index=False))

fig = plot_divergence_timeseries(panel)
fig.savefig("textbook/textbook/images/signals_tutorial/s196_divergence_timeseries.png", dpi=80)
fig = plot_divergence_heatmap(panel, date_freq="Q")
fig.savefig("textbook/textbook/images/signals_tutorial/s196_divergence_heatmap.png", dpi=80)
print("\nsaved 2 figures")
```

```text
largest negative divergences
observation_date target_period  relative_horizon  fundamental_value  forward_value  divergence
      2026-06-01       2026-06                 0              15.03          93.88      -78.85
      2026-04-01       2026-04                 0              13.02          83.47      -70.45
      2026-05-01       2026-05                 0              10.30          78.10      -67.80
      2026-07-01       2026-07                 0              14.37          78.24      -63.86
      2026-06-01       2026-07                 1              16.03          76.02      -59.99
      2026-07-01       2026-08                 1              17.62          62.98      -45.37

largest positive divergences
observation_date target_period  relative_horizon  fundamental_value  forward_value  divergence
      2026-10-01       2027-01                 3              58.10          27.49       30.61
      2023-01-01       2023-01                 0              14.08         -12.18       26.26
      2026-10-01       2026-12                 2              58.26          32.39       25.87
      2026-10-01       2027-02                 4              50.17          27.22       22.95

saved 2 figures
```

![Divergence by relative horizon over time](../images/signals_tutorial/s196_divergence_timeseries.png)

*Figure 196.1. `plot_divergence_timeseries(panel)`: one line per horizon M+0 to M+5; the green dotted band marks the settlement period (`show_settlements=True`). The deep dip in 2026 is the largest feature.*

![Divergence heatmap by quarter and horizon](../images/signals_tutorial/s196_divergence_heatmap.png)

*Figure 196.2. `plot_divergence_heatmap(panel, date_freq="Q")`: blue is fair value below forward, red above. The darkest cells are M+0 and M+1 in the 2026 quarters.*

The deepest divergences all sit in 2026-04 to 2026-07, at the front of the curve, where the forward (62 to 94) is far above the model's fair value (10 to 18). The largest positive ones are a different case: they sit at the last forecast date, 2026-10, where fair value is 50 to 58 against a forward of 27 to 32, and one 2023-01 M+0 row has a forward of -12.18. The figures make the structure plain: this is one episode, not scattered noise, and it is concentrated at M+0 and M+1. It is also a feature of this synthetic file, not a statement about any market. Before scoring, decide how to treat it: keep it and report scores with and without it, or investigate the forward and fair-value series for that period. Averages and standard deviations of the divergence will be dominated by it, so use medians and quantiles for summaries.

## Coverage: is every cell filled?

A heatmap of rows per cell shows holes that a count hides.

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
result = signals_from_workflow(WF, VINTAGES[12:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False)
panel = result.panel
df = panel.to_dataframe()
import matplotlib
matplotlib.use("Agg")
from py_signals.visualization import plot_coverage_heatmap

fig = plot_coverage_heatmap(panel)
fig.savefig("textbook/textbook/images/signals_tutorial/s196_coverage_heatmap.png", dpi=80)

per_date = df.groupby("observation_date").size()
print("rows per forecast date: min", per_date.min(), "max", per_date.max())
gaps = pd.Series(sorted(df.observation_date.unique())).diff().dt.days.value_counts().sort_index()
print("days between consecutive forecast dates:")
print(gaps.to_string())
```

```text
rows per forecast date: min 6 max 6
days between consecutive forecast dates:
28.0     6
29.0     2
30.0    31
31.0    54
```

![Data coverage heatmap](../images/signals_tutorial/s196_coverage_heatmap.png)

*Figure 196.3. `plot_coverage_heatmap(panel)`: observation counts by date and horizon. Every cell holds one observation (the colour bar is 1.0).*

Every forecast date has the same number of rows (one per horizon), and the dates are about a month apart (28 to 31 days). A panel with weekly dates, missing months, or horizons that stop part-way would show up here as stripes or blank cells.

## Distributions by horizon

Compare the shape of the divergence at each horizon, not only the mean.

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
result = signals_from_workflow(WF, VINTAGES[12:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False)
panel = result.panel
df = panel.to_dataframe()
import matplotlib
matplotlib.use("Agg")
from py_signals.visualization import plot_divergence_distribution

q = df.groupby("relative_horizon")["divergence"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
q["skew"] = df.groupby("relative_horizon")["divergence"].skew()
q["mean"] = df.groupby("relative_horizon")["divergence"].mean()
print(q.round(2).to_string())

fig = plot_divergence_distribution(panel, by_horizon=True)
fig.savefig("textbook/textbook/images/signals_tutorial/s196_distribution_by_horizon.png", dpi=80)
```

```text
                   0.05  0.25   0.5  0.75   0.95  skew  mean
relative_horizon                                            
0                -27.18 -2.39  2.97  7.18  14.39 -2.89 -0.99
1                -27.00 -1.98  1.93  5.48  12.91 -2.45 -0.72
2                -20.92 -3.89  1.15  5.72  12.22 -1.41 -0.58
3                -16.43 -3.27  1.13  4.89  12.75 -0.57 -0.13
4                -16.62 -1.75  0.88  4.30  14.25 -0.56  0.41
5                -12.38 -1.80  0.87  4.49  13.78 -0.59  0.91
```

![Divergence distribution by horizon](../images/signals_tutorial/s196_distribution_by_horizon.png)

*Figure 196.4. `plot_divergence_distribution(panel, by_horizon=True)`.*

The spread of the divergence is widest at M+0 and narrows with horizon, and the mean sits below the median at the front of the curve because of the 2026 episode. For the z-scores and percentile ranks that `assess_signal` uses, a heavy tail inflates the standard deviation, so a large z-score is harder to reach and a moderate one means less than it would in a Gaussian history.

## From rows to cohorts

A cohort is one target period followed across horizons: the path of its divergence from M+5 down to M+0. `panel.as_cohorts()` builds them; `filter_complete()` keeps the ones that have a settlement. The mean path and the convergence analysis summarise how divergence changes as the month approaches.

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
result = signals_from_workflow(WF, VINTAGES[12:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False)
panel = result.panel
df = panel.to_dataframe()
import matplotlib
matplotlib.use("Agg")
from py_signals.visualization import plot_cohort_paths, plot_funnel

cohorts = panel.as_cohorts()
print(cohorts.summary())
complete = cohorts.filter_complete()
print("complete cohorts:", complete.n_cohorts, "of", cohorts.n_cohorts)

print("\nmean path (complete cohorts)")
print(complete.mean_path().round(2).to_string(index=False))

analysis = complete.analyze_convergence()
print()
print(analysis.summary())

fig = plot_cohort_paths(complete, n_recent=12)
fig.savefig("textbook/textbook/images/signals_tutorial/s196_cohort_paths.png", dpi=80)
fig = plot_funnel(analysis, cohorts=complete)
fig.savefig("textbook/textbook/images/signals_tutorial/s196_funnel.png", dpi=80)
```

```text
Cohort Collection Summary
Total Cohorts: 99
Complete: 36 (36.4%)
Incomplete: 63 (63.6%)
Periods: 2019-01 to 2027-03

Average Compression Rate (complete): -1.3621/period
complete cohorts: 36 of 99

mean path (complete cohorts)
 relative_horizon  mean_divergence  std_divergence  n_cohorts
                0            -5.64           24.55         36
                1            -2.55           17.86         36
                2            -0.57           14.01         36
                3             1.48           10.98         36
                4             3.54            8.17         36
                5             4.66            6.57         36

Convergence Analysis: n=36 completed cohorts
============================================================

Settlement pct_converged: 3%  (same rate on every horizon row)

Horizon | Mean Div | Compression | Direction   | Pct Converged
        | ($/bbl)  | Rate ($/mo) | Consistency | by Settlement
--------+----------+-------------+-------------+--------------
M+5     | +4.66    | --          | --          | 3%          
M+4     | +3.54    | -0.96       | 42%         | 3%          
M+3     | +1.48    | -1.46       | 47%         | 3%          
M+2     | -0.57    | -1.60       | 39%         | 3%          
M+1     | -2.55    | -0.72       | 56%         | 3%          
```

![Cohort paths](../images/signals_tutorial/s196_cohort_paths.png)

*Figure 196.5. `plot_cohort_paths(complete, n_recent=12)`: the 12 most recent complete cohorts, lines coloured by outcome (all red here), and a dashed mean.*

![Convergence funnel](../images/signals_tutorial/s196_funnel.png)

*Figure 196.6. `plot_funnel(analysis, cohorts=complete)`: 25-75th and 5-95th percentile bands of the divergence from M+5 to M+1 across the 36 complete cohorts, with the mean and median.*

Look at the mean path before the per-cohort lines. It runs from positive at M+5 to negative at M+0, so on average the sign of the divergence changes as the month approaches rather than shrinking toward zero. Mean divergence is a poor description of convergence for that reason, and the sample's `pct_converged` by settlement is 3 percent. A funnel would narrow if cohorts converged; this one widens toward M+1 (it stops there), and the M+0 standard deviation in the table above is 24.55 against 6.57 at M+5. The 2026 rows are the largest M+0 values, so they are likely a large part of that; I did not recompute without them (Exercise 1). The dashed mean in Figure 196.5 ends near -26 while the table's all-cohort mean at M+0 is -5.64: the figure draws only the 12 most recent cohorts, and I read its mean as taken over those, which I did not check in the code. Both figures are a reason to examine the metrics of Chapter 106 rather than the mean path.

## Vintage discipline

`plot_vintage_audit(panel)` draws the observation date against the data vintage, the lag distribution, the freshness over time and a text summary. It is a check that the panel the bridge built respects the rule that nothing is newer than its observation date.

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
result = signals_from_workflow(WF, VINTAGES[12:], frames_for, fwd, settle, predictors=DRIVERS, outcome=TARGET,
                               product_type="spread", restrict_forwards=True, assess=False)
panel = result.panel
df = panel.to_dataframe()
import matplotlib
matplotlib.use("Agg")
from py_signals.visualization import plot_vintage_audit

lag = (df.observation_date - df.data_vintage).dt.days
print("vintage lag in days: min", lag.min(), "max", lag.max(), "| any vintage after observation:", bool((lag < 0).any()))
fig = plot_vintage_audit(panel)
fig.savefig("textbook/textbook/images/signals_tutorial/s196_vintage_audit.png", dpi=80)
```

```text
vintage lag in days: min 0 max 0 | any vintage after observation: False
```

![Vintage audit](../images/signals_tutorial/s196_vintage_audit.png)

*Figure 196.7. `plot_vintage_audit(panel)`.*

Here the lag is zero everywhere because the bridge stamps each fair value with its forecast date: the model was refit that day on rows published by then, so the vintage of the fair value is the forecast date itself. In a panel built from a table you supply (Chapter 104) the lag has a spread, and a negative value would have been refused at construction. The audit proves that the stamp is consistent, not that the stamp is honest; that depends on the data behind it.

## An EDA checklist

| Question | Look at | Red flag |
|---|---|---|
| What was kept? | `alignment_report`, `n_rows` | large `dropped_*` counts you did not expect |
| How many cohorts can settle? | `summary()` settlement coverage, `filter_complete()` | few complete cohorts relative to rows |
| Where is the gap large? | ranked table, time series, heatmap | one episode that dominates the statistics |
| Are cells filled? | coverage heatmap, gaps between dates | stripes, blank horizons, uneven dates |
| What shape is the gap? | quantiles by horizon, distribution plot | heavy tails, strong skew, a mean far from the median |
| Does it converge? | mean path, funnel | sign change or widening toward M+0 |
| Is the stamp consistent? | vintage audit | any negative lag |

## When to use this, pros and cons

| Pros | Cons |
|---|---|
| Finds data problems and regimes before a metric hides them | Plots do not test anything; a visible pattern still needs a test |
| Uses the same panel the metrics use, so what you see is what is scored | Matplotlib figures are static; the dashboard draws the interactive plotly versions of four of them (Chapter 108) |
| Cheap: every block here runs in seconds | A short, single-regime sample can look more regular than it is |

## Summary

- Read the alignment report and the settlement coverage before any score.
- Only M+0 rows carry a settlement, so complete cohorts, not rows, set the sample size.
- Rank extreme rows, then plot them; one episode can dominate every average.
- Summarise heavy-tailed divergence with quantiles.
- Judge convergence from the mean path and funnel, and from the metrics in Chapter 106.
- The vintage audit checks consistency of the stamp, not its honesty.

## Exercises

1. Drop the 2026 rows (`df[df.observation_date < "2026-01-01"]`) and rebuild the panel from the remaining forecast dates. How do the mean and standard deviation by horizon change?
2. Plot `plot_seasonal_divergence(panel, freq="month")` and describe what it shows for a 94-date sample.
3. Use `set_config(default_backend="plotly")` and draw the heatmap again. What type comes back?

## Related chapters

Chapter 94 (cohorts), Chapter 95 (timing), Chapter 100 (every plot), Chapter 101 (carry, overlap), Chapter 104 (panels), Chapter 106 (evaluation), Chapter 108 (dashboard).
