# Chapter 4: The Gas-Demand Panel (and a Contrast with Ames Housing)

## Learning Objectives

- Understand the European gas-demand panel that is the running example from here on
- Perform exploratory data analysis on a time series target and its weather drivers
- Decide when a log transformation of the target is justified, and when it is not
- Recognise level shifts, outliers and missing values in a daily series
- See how a time-ordered panel differs from the cross-sectional Ames housing benchmark

![Style A: Ames Sale_Price on the left of ~; size / quality / neighborhood on the right.](../images/style-a/sa_ch04_ames_roles.png)

## Introducing the Gas-Demand Panel

The file `_md/__data/european_gas_demand_weather_data.csv` holds daily natural-gas demand and two weather variables for 24 European countries from 2013-01-01 to 2024-01-01. It is a **panel**: 24 time series stacked one under another, identified by the `country` column. We use it throughout the textbook because it offers:

- A **continuous target** (`gas_demand`) with strong seasonality and a slow upward drift
- **Physical drivers** (`temperature`, `wind_speed`) whose relationship to the target is real but not linear
- **Many series** of differing size, which makes grouped modeling (Chapter 44) a genuine question rather than a toy
- **Dates that matter**: the right way to split, resample and engineer features is always by time

```python
import pandas as pd
import numpy as np

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
print(f"Shape: {gas.shape}")
print(f"Columns: {gas.columns.tolist()}")
print(f"Dates: {gas['date'].min().date()} to {gas['date'].max().date()}")
print(f"Countries ({gas['country'].nunique()}): {sorted(gas['country'].unique())}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Shape: (96432, 5)
Columns: ['date', 'temperature', 'wind_speed', 'gas_demand', 'country']
Dates: 2013-01-01 to 2024-01-01
Countries (24): ['Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Czech Republic', 'Denmark', 'Estonia', 'Finland', 'France', 'Germany', 'Greece', 'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania', 'Luxembourg', 'Netherlands', 'Poland', 'Portugal', 'Romania', 'Slovakia', 'Spain', 'Sweden']</div>

Each country has one row per day:

```python
per_country = gas.groupby("country").agg(
    first=("date", "min"), last=("date", "max"),
    n_days=("date", "count"), mean_demand=("gas_demand", "mean"),
).round(0)
per_country.head(8)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                    first       last  n_days  mean_demand
country                                                  
Austria        2013-01-01 2024-01-01    4018      18829.0
Belgium        2013-01-01 2024-01-01    4018      17622.0
Bulgaria       2013-01-01 2024-01-01    4018       6128.0
Croatia        2013-01-01 2024-01-01    4018       6090.0
Czech Republic 2013-01-01 2024-01-01    4018      17868.0
Denmark        2013-01-01 2024-01-01    4018       6059.0
Estonia        2013-01-01 2024-01-01    4018       6190.0
Finland        2013-01-01 2024-01-01    4018       6370.0</div>

Most chapters from here to Chapter 9 work on a single series, Germany, because it is the largest and the easiest to reason about. Chapter 9 returns to the full panel for one experiment.

```python
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
print(de.shape, de["date"].is_monotonic_increasing, de["date"].diff().dt.days.max())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(4018, 5) True 1.0</div>

The step between consecutive dates is one day everywhere: no gaps, so lags and rolling windows mean what you expect.

> **Coming from R?** Tidy Modeling with R uses the Ames housing data as its running example. This textbook uses a time-ordered panel instead, because the library's job is forecasting. Ames is still worth a look as a contrast; see the last section of this chapter.

## The Target: Gas Demand

![Germany's daily gas demand from 2013 to 2024 as a thin blue line with a 30-day rolling mean in amber; the last 20 percent of days, the chronological test window, is shaded.](../images/ch04_germany_demand_series.png)

*Germany's daily gas demand in the bundled CSV, with the window `initial_time_split(prop=0.8)` holds out for testing.*

The target is `gas_demand`, daily demand in the file's units:

```python
de["gas_demand"].describe()
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">count     4018.000000
mean     35552.315233
std      16171.920505
min       5348.895175
25%      21471.194014
50%      33880.348337
75%      47690.256311
max      92827.550187</div>

Several things stand out:

1. **A wide range**: the largest day is many times the smallest.
2. **Strictly positive**, which matters for transformation choices.
3. **A seasonal swing** that dominates everything else:

```python
de["month"] = de["date"].dt.month
de["year"] = de["date"].dt.year
de.groupby("month")["gas_demand"].mean().round(0)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">month
1     50043.0
2     54485.0
3     54004.0
4     48512.0
5     41803.0
6     30839.0
7     22052.0
8     16522.0
9     16431.0
10    22029.0
11    30956.0
12    40132.0</div>

![Box plot of Germany's daily gas demand for each calendar month, high in winter and lowest in August and September.](../images/ch04_demand_by_month.png)

*Daily gas demand by calendar month, Germany, 2013 to 2024 (bundled CSV).*

### Is a log transform justified?

For a right-skewed positive target such as house prices, the log is a routine choice. Here the question is empirical:

```python
de["log_demand"] = np.log(de["gas_demand"])
print(f"Raw skewness:  {de['gas_demand'].skew():.2f}")
print(f"Log skewness:  {de['log_demand'].skew():.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Raw skewness:  0.43
Log skewness:  -0.35</div>

Look at which way the skew moved. The raw series is only mildly skewed, and logging it swings the distribution toward a long left tail, because summer troughs get stretched. A transform of the target is a modeling decision with a cost, and you must back-transform forecasts, and the back-transformed mean is biased. Chapter 9 measures exactly what the transform does to forecast error under time-ordered resampling.

![Two histograms of Germany's daily gas demand: the raw series on the left and its natural log on the right, with skewness in each title.](../images/ch04_demand_distribution.png)

*Germany's daily gas demand, raw and logged (bundled CSV, 4,018 days).*

## Key Predictors: Weather

Two weather variables are available for every country-day.

| Variable | Description | Type |
|----------|-------------|------|
| `temperature` | Daily mean temperature (degrees C) | Numeric |
| `wind_speed` | Daily mean wind speed | Numeric |
| `country` | Series identifier (24 levels) | Categorical |
| `date` | Calendar day | Datetime |

Temperature is the strongest driver. Cold days burn gas for heating:

```python
print(f"Correlation temperature vs demand: {de['temperature'].corr(de['gas_demand']):.3f}")
print(f"Correlation wind vs demand:        {de['wind_speed'].corr(de['gas_demand']):.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Correlation temperature vs demand: -0.629
Correlation wind vs demand:        0.184</div>

A single correlation hides the shape. Heating demand rises as temperature falls below a threshold and is flat above it, so the relationship is a hockey stick rather than a line:

```python
bins = pd.cut(de["temperature"], [-20, 0, 5, 10, 15, 20, 25, 40])
de.groupby(bins, observed=True)["gas_demand"].agg(["mean", "count"]).round(0)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                mean  count
temperature                
(-20, 0]     51212.0    302
(0, 5]       46569.0    821
(5, 10]      41024.0    896
(10, 15]     31023.0    805
(15, 20]     24200.0    826
(20, 25]     20497.0    333
(25, 40]     17265.0     35</div>

Mean demand falls steeply from the coldest bin to the 15-20 degree bin, then flattens. Chapter 9 builds features that respect that shape.

![Scatter of daily gas demand against temperature for Germany with the mean of each temperature bin drawn as an amber line that falls and then flattens.](../images/ch04_demand_vs_temperature.png)

*Germany, daily gas demand against temperature; the amber line joins the bin means from the table above.*

The same relationship holds in every country, with different levels and slopes:

```python
by_country = gas.groupby("country").apply(lambda g: g["temperature"].corr(g["gas_demand"]), include_groups=False)
print(by_country.round(2).describe()[["min", "50%", "max"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">min   -0.70
50%   -0.65
max   -0.58
dtype: float64</div>

## Trend and Vintage

A yearly summary shows that the level of the series is not constant. German demand drifts upward from 2013 to 2023 while mean temperature stays near 10 degrees. (The 2024 row is a single day, 1 January, so its mean is a winter value and not comparable.)

```python
yearly = de.groupby("year")[["gas_demand", "temperature"]].mean().round(1)
yearly
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      gas_demand  temperature
year                         
2013     32158.9          8.7
2014     32516.6         10.4
2015     33154.7         10.1
2016     34469.6          9.8
2017     34768.5          9.9
2018     34698.6         10.9
2019     36563.9         10.7
2020     36988.9         10.8
2021     37697.9          9.3
2022     38785.2         10.8
2023     39182.3         11.0
2024     68189.9          5.6</div>

Two things follow for modeling. First, **chronological splitting** matters: the last years of the series have a higher level than the first, so a random split lets the model interpolate between years it will never see in production, while a time split makes it extrapolate. Second, any relationship between temperature and demand learned on early years is learned on a lower baseline. That is a property of the world, not of the algorithm, and a random split would hide it.

## Missing Values and Outliers

```python
print(gas.isnull().sum())
print("zero or negative demand:", int((gas["gas_demand"] <= 0).sum()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">date           0
temperature    0
wind_speed     0
gas_demand     0
country        0
dtype: int64
zero or negative demand: 0</div>

The file is complete, so missing-value handling is a skill we practise on deliberately damaged copies (Chapter 2 and Chapter 9). Outliers are another matter. A rolling-median screen flags days that sit far from their neighbours:

```python
med = de["gas_demand"].rolling(15, center=True, min_periods=8).median()
mad = (de["gas_demand"] - med).abs().rolling(15, center=True, min_periods=8).median()
flag = (de["gas_demand"] - med).abs() > 6 * mad
print("flagged days:", int(flag.sum()), "of", len(de))
de.loc[flag, ["date", "gas_demand", "temperature"]].head(5)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">flagged days: 29 of 4018
          date    gas_demand  temperature
122 2013-05-03  64022.518610         11.4
140 2013-05-21  25884.264948         11.4
177 2013-06-27  36948.247517         12.3
370 2014-01-06  54468.268785          5.5
489 2014-05-05  57478.066052          9.8</div>

A flagged day is not automatically an error: a cold snap is real demand. Flag it, look at it, and then decide. Whatever you decide, a step that caps or removes outliers in the *outcome* belongs to a modeling pipeline and has to be evaluated like one; see Chapter 9.

## Exploratory Relationships

Before modeling, look at how the target relates to its own past. Daily demand is highly autocorrelated:

```python
for lag in (1, 7, 365):
    print(f"autocorrelation at lag {lag:3d}: {de['gas_demand'].autocorr(lag):.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">autocorrelation at lag   1: 0.760
autocorrelation at lag   7: 0.757
autocorrelation at lag 365: 0.754</div>

The lag-1 autocorrelation is high, and Chapter 9 will show why that number is much less useful than it looks when you need to forecast more than one day ahead.

![Horizontal bars of the correlation between temperature and gas demand for each country, all negative, with Germany highlighted.](../images/ch04_country_temperature_correlation.png)

*Correlation of daily temperature with daily gas demand, one bar per country (bundled CSV).*

### Correlation between countries

```python
wide = gas.pivot(index="date", columns="country", values="gas_demand")
corr = wide.corr()
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().sort_values()
print(pairs.head(2).round(2))
print(pairs.tail(2).round(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">country  country
Austria  Sweden     0.74
         Ireland    0.74
dtype: float64
country  country
Greece   Italy      0.8
Italy    Spain      0.8
dtype: float64</div>

Countries move together because the weather moves together. For a panel this means the countries are not 24 independent observations, which affects resampling and uncertainty.

## A Contrast: Cross-Sectional Ames Housing

Tidy Modeling with R teaches on the Ames housing data: 2,930 home sales in Ames, Iowa (2006-2010), 82 variables, target `sale_price`. It is cross-sectional: each row is a different house, order carries no information, and a random split is legitimate. Three things you do there that you do **not** do on the gas panel:

- log-transform the target because it is right-skewed and positive (a defensible default for prices);
- split at random (`initial_split`) rather than by time;
- engineer location with a dummy-encoded `neighborhood` factor of 28 levels and use `step_other()` to collapse rare ones.

The block below is illustrative only. It downloads Ames from OpenML if the network is available and otherwise prints a message; nothing else in the book depends on it.

```python
try:
    from sklearn.datasets import fetch_openml
    ames = fetch_openml(name="house_prices", as_frame=True, parser="auto").frame
    print(ames.shape)
except Exception as exc:
    ames = None
    print("Ames not downloaded (offline or unavailable):", type(exc).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(1460, 81)</div>

Offline, the `except` branch runs instead and prints `Ames not downloaded (offline or unavailable): <ExceptionName>`, and the rest of the chapter carries on with the gas data.

## Preparing for Modeling

A practical starting point for the gas example is a recipe on Germany's training days. The split and recipe machinery are covered in Chapters 5 and 9; this just shows the shape.

```python
from py_recipes.recipe import recipe
from py_rsample.initial_split import initial_time_split

split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
print(len(train), len(test), train["date"].max().date(), test["date"].min().date())

rec = (
    recipe(train, "gas_demand ~ temperature + wind_speed")
    .step_normalize(["temperature", "wind_speed"])
)
print(type(rec).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">3214 804 2021-10-19 2021-10-20
Recipe</div>

## Summary

The gas-demand panel gives 24 daily series with a strongly seasonal, weather-driven target and a slow upward drift in level. The dates are complete, so lags are well defined. Temperature is the main driver and its effect is non-linear. Transforming the target is not automatic: it has to be justified by measurement. Ames housing remains a useful cross-sectional contrast, but it is not the dataset the rest of this book uses.

## Exercises

1. **Distribution Analysis**: For three countries of your choice, compute the skewness of `gas_demand` and of its logarithm. Does the log help in all three?

2. **Cross-country correlation**: Which pair of countries has the lowest correlation of daily demand? Suggest a reason.

3. **Outlier screen**: Change the 6 in the rolling-median screen to 4 and to 10. How does the flagged count change, and what does that say about choosing the threshold?

4. **Trend**: Compute the ratio of 2023 mean demand to 2015 mean demand for each country. Which countries grew the most and which fell?

5. **Feature brainstorm**: List three features you could derive from `date` and `temperature` (for example, a heating-season flag). Which recipe steps could create them?
