# Chapter 2: A Python Data Science Primer

## Learning Objectives

- Use pandas DataFrames and Series for tabular data manipulation
- Apply method chaining for readable data transformations
- Understand vectorized operations and why they matter for performance
- Reshape data with melt, pivot, and groupby aggregations
- Recognize the Python data science stack that py-tidymodels builds upon

![Style A: pandas DataFrame → method chain → recipe then model.](../images/style-a/sa_ch02_pandas_chain.png)

## The Python Data Science Stack

py-tidymodels builds on top of Python's established data science libraries. Before diving into modeling, you need fluency with three core packages:

- **pandas**: Tabular data manipulation (DataFrames, Series)
- **numpy**: Numerical arrays and vectorized math
- **matplotlib/plotly**: Visualization (py-tidymodels uses Plotly for interactive plots)

If you are comfortable with these, skim this chapter. If you are coming from R or are new to Python data science, read carefully --- the idioms here will appear throughout every subsequent chapter.

We do not aim to teach Python from scratch. This is a targeted primer on the patterns and idioms that py-tidymodels uses heavily. If you need a full introduction to Python, consult *Python for Data Analysis* by Wes McKinney or the official pandas documentation.

## The running example

Every chapter from here to Chapter 9 uses one real dataset that ships with the repository: daily natural-gas demand and weather for 24 European countries, 2013-01-01 to 2024-01-01. Chapter 4 introduces the whole panel; here we read the file and work on one country, Germany, so the pandas idioms have something concrete to act on. The path is relative to the repository root, so run these examples from there.

## pandas DataFrames

A DataFrame is a two-dimensional labeled data structure. Every py-tidymodels function accepts and returns DataFrames:

```python
import pandas as pd
import numpy as np

# Read from CSV (the typical starting point); parse_dates turns the date column into datetime64
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
print(gas.shape)
print(gas.dtypes)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(96432, 5)
date           datetime64[ns]
temperature           float64
wind_speed            float64
gas_demand            float64
country                object
dtype: object</div>

The file stacks all 24 countries one under another. For now keep Germany and put the dates in order:

```python
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
print(de.shape)
de.head()
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(4018, 5)
        date  temperature  wind_speed    gas_demand  country
0 2013-01-01          5.1        19.5  53125.284431  Germany
1 2013-01-02          3.7        17.4  47852.935343  Germany
2 2013-01-03          6.3        22.6  23259.387347  Germany
3 2013-01-04          8.2        21.2  37440.428912  Germany
4 2013-01-05          6.2        17.8  40268.128319  Germany</div>

### Essential Operations

**Selecting columns:**

```python
# Single column (returns Series)
demand = de["gas_demand"]

# Multiple columns (returns DataFrame)
subset = de[["date", "temperature", "gas_demand"]]
print(type(demand).__name__, type(subset).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Series DataFrame</div>

**Filtering rows:**

```python
# Boolean indexing
cold_days = de[de["temperature"] < 0]

# Multiple conditions (use & for AND, | for OR, wrap each in parentheses)
cold_and_calm = de[(de["temperature"] < 0) & (de["wind_speed"] < 3)]
print(len(cold_days), len(cold_and_calm))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">290 2</div>

**Adding and transforming columns:**

```python
# New column via assignment
de["log_demand"] = np.log(de["gas_demand"])
de["month"] = de["date"].dt.month

# Conditional column
de["is_heating_season"] = de["month"].isin([10, 11, 12, 1, 2, 3]).astype(int)
print(de[["date", "gas_demand", "log_demand", "month", "is_heating_season"]].head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date    gas_demand  log_demand  month  is_heating_season
0 2013-01-01  53125.284431   10.880408      1                  1
1 2013-01-02  47852.935343   10.775888      1                  1
2 2013-01-03  23259.387347   10.054464      1                  1</div>

**Sorting:**

```python
de_sorted = de.sort_values("gas_demand", ascending=False)
print(de_sorted[["date", "gas_demand"]].head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">           date    gas_demand
3708 2023-02-26  92827.550187
3351 2022-03-06  84529.076455
3726 2023-03-16  84471.050329</div>

**Summary statistics:**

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
max      92827.550187
Name: gas_demand, dtype: float64</div>

```python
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
12    40132.0
Name: gas_demand, dtype: float64</div>

Demand in January is about three times its August level. That seasonal swing is the structure the rest of the book teaches models to learn.

### Index Behavior

pandas DataFrames have an integer index by default. When you filter rows, the index retains its original values, which can cause confusion:

```python
# After filtering, index has gaps
filtered = de[de["temperature"] < 0]
print(filtered.index[:8].tolist())  # not contiguous

# Reset to 0, 1, 2, ...
filtered = filtered.reset_index(drop=True)
print(filtered.index[:8].tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">[10, 11, 12, 13, 14, 15, 16, 17]
[0, 1, 2, 3, 4, 5, 6, 7]</div>

Always use `.reset_index(drop=True)` after filtering if you need contiguous integer indexing. The `drop=True` prevents the old index from being added as a column.

### Copying DataFrames

pandas uses reference semantics by default. Assigning a DataFrame to a new variable creates a reference. It does not make a copy:

```python
df2 = de        # df2 and de point to the SAME object
df3 = de.copy() # df3 is an independent copy
print(df2 is de, df3 is de)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">True False</div>

When you need to modify a DataFrame without affecting the original, always use `.copy()`. py-tidymodels handles this internally --- you do not need to defensively copy data before passing it to `fit()` or `predict()`.

## Method Chaining

![Method chaining comparison: raw scattered data on the left transformed into a clean filtered and log-transformed relationship on the right using .query(), .assign(), and .sort_values()](../images/ch02_method_chaining.png)

Python's pandas supports method chaining, where you apply a sequence of transformations without intermediate variables. This produces clean, readable code:

```python
# Without chaining (cluttered with temporaries)
df = de.copy()
df = df[df["gas_demand"] > 0]
df["log_demand"] = np.log(df["gas_demand"])
df = df.sort_values("log_demand")
df = df[["log_demand", "temperature", "date"]]

# With chaining (one fluid pipeline)
result = (
    de
    .query("gas_demand > 0")
    .assign(log_demand=lambda d: np.log(d["gas_demand"]))
    .sort_values("log_demand")
    [["log_demand", "temperature", "date"]]
)
print(result.equals(df))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">True</div>

Key chaining methods:

- `.query("condition")` --- filter rows using a string expression
- `.assign(col=lambda df: ...)` --- add or modify columns
- `.rename(columns={"old": "new"})` --- rename columns
- `.drop(columns=["col"])` --- remove columns
- `.sort_values("col")` --- sort rows
- `.reset_index(drop=True)` --- reset the integer index

py-tidymodels itself uses chaining extensively. Recipe construction is a chain of step methods; here is one on the first 90 percent of Germany's days (the split itself is the subject of Chapter 5):

```python
from py_recipes.recipe import recipe

n_train = int(len(de) * 0.9)
train = de.iloc[:n_train]

rec = (
    recipe(train, "gas_demand ~ temperature + wind_speed")
    .step_normalize(["temperature", "wind_speed"])
)
print(type(rec).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Recipe</div>

> **Coming from R?** Method chaining in pandas is analogous to piping with `%>%` or `|>` in R. The `.query()` method is similar to `dplyr::filter()`, and `.assign()` maps to `dplyr::mutate()`.

## Vectorized Operations

Vectorized operations apply a computation to an entire column (or array) at once, without explicit Python loops. They are the foundation of performant data science code:

```python
import time

t0 = time.perf_counter()
de["demand_per_degree"] = de["gas_demand"] / (20 - de["temperature"])   # vectorized
t_vec = time.perf_counter() - t0

t0 = time.perf_counter()
slow = [de.loc[i, "gas_demand"] / (20 - de.loc[i, "temperature"]) for i in range(len(de))]  # loop
t_loop = time.perf_counter() - t0
print(f"vectorized {t_vec*1000:.2f} ms, loop {t_loop*1000:.0f} ms, ratio {t_loop/t_vec:.0f}x")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">vectorized 0.58 ms, loop 119 ms, ratio 206x</div>

![Vectorized vs loop performance: numpy/pandas vectorized operations are 100-670x faster than Python loops across all array sizes](../images/ch02_vectorized_performance.png)

The vectorized version is typically 100x or more faster because pandas and numpy execute the operation in compiled C code rather than interpreted Python. Timings vary by machine; the ratio is what matters.

**Common vectorized patterns:**

```python
# Arithmetic
de["wind_chill_proxy"] = de["temperature"] - 0.5 * de["wind_speed"]

# Comparisons (return boolean Series)
is_freezing = de["temperature"] < 0

# Datetime operations
de["day_of_week"] = de["date"].dt.dayofweek   # 0=Monday, 6=Sunday
de["year"] = de["date"].dt.year

# numpy functions on columns
de["sqrt_wind"] = np.sqrt(de["wind_speed"])
print(is_freezing.mean().round(3), de["day_of_week"].nunique(), de["year"].min(), de["year"].max())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">0.072 7 2013 2024</div>

**When you must iterate**, use `.apply()` as a last resort:

```python
# Only when the operation cannot be vectorized
def season(row):
    return "heating" if row["month"] in (10, 11, 12, 1, 2, 3) else "off"

de["season"] = de.apply(season, axis=1)
print(de["season"].value_counts())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">season
off        2013
heating    2005
Name: count, dtype: int64</div>

## Groupby Aggregations

Grouped operations split data by a categorical variable, apply a function, and combine the results. On the full 24-country panel the natural grouping is the country:

```python
# Mean demand per country
gas.groupby("country")["gas_demand"].mean().round(0).sort_values(ascending=False).head(5)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">country
Poland     35713.0
Germany    35552.0
France     34789.0
Spain      33161.0
Italy      32545.0
Name: gas_demand, dtype: float64</div>

```python
# Multiple aggregations
gas.groupby("country")["gas_demand"].agg(["mean", "median", "count"]).head(4).round(0)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">             mean   median  count
country                          
Austria   18829.0  17845.0   4018
Belgium   17622.0  16896.0   4018
Bulgaria   6128.0   5786.0   4018
Croatia    6090.0   5785.0   4018</div>

```python
# Multiple columns, multiple functions
summary = gas.groupby("country").agg(
    avg_demand=("gas_demand", "mean"),
    avg_temp=("temperature", "mean"),
    n_days=("gas_demand", "count"),
)
summary.round(1).head(4)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          avg_demand  avg_temp  n_days
country                               
Austria      18828.9       6.0    4018
Belgium      17621.6      10.8    4018
Bulgaria      6128.4       8.0    4018
Croatia       6090.1       8.2    4018</div>

Groupby is essential for panel data and nested modeling (Chapter 44), where you fit separate models per group.

### Transform and Apply

Beyond aggregation, `groupby` supports transformations that return values matched to the original DataFrame's index:

```python
# Group-level demeaning (subtract each country's mean)
gas["demand_demeaned"] = gas["gas_demand"] - gas.groupby("country")["gas_demand"].transform("mean")

# Group-level ranking
gas["demand_rank"] = gas.groupby("country")["gas_demand"].rank(ascending=False)
print(gas.groupby("country")["demand_demeaned"].mean().abs().max() < 1e-6)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">True</div>

The `.transform()` method returns a Series with the same index as the input, making it safe to assign back to the DataFrame.

## Reshaping: Melt and Pivot

![Wide vs long format: wide table with one column per metric is melted into long format with one row per model-metric combination](../images/ch02_reshape_melt_pivot.png)

Model evaluation results often come in wide format but need to be long for plotting. The panel itself is a good example: it is long (one row per country-day). A wide table with one column per country is what you want for correlating countries with each other:

```python
wide_panel = gas.pivot(index="date", columns="country", values="gas_demand")
print(wide_panel.shape)
wide_panel[["Germany", "France", "Italy"]].corr().round(2)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(4018, 24)
country  Germany  France  Italy
country                        
Germany     1.00    0.77   0.78
France      0.77    1.00   0.79
Italy       0.78    0.79   1.00</div>

```python
# Wide format: one column per metric
wide = pd.DataFrame({
    "model": ["linear", "forest", "boost"],
    "rmse": [25000, 22000, 21000],
    "mae": [18000, 16000, 15500],
})

# Long format: one row per model-metric combination
long = wide.melt(id_vars="model", var_name="metric", value_name="value")
print(long)

# Back to wide
wide_again = long.pivot(index="model", columns="metric", values="value").reset_index()
print(wide_again.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    model metric  value
0  linear   rmse  25000
1  forest   rmse  22000
2   boost   rmse  21000
3  linear    mae  18000
4  forest    mae  16000
5   boost    mae  15500
['model', 'mae', 'rmse']</div>

## Missing Values

Missing data is represented as `NaN` (Not a Number) in pandas. Detecting and handling missing values is critical before modeling. The gas file is complete, so to see the tools work we knock out a few observations on a copy:

```python
holes = de.copy()
holes.loc[[10, 11, 400], "temperature"] = np.nan

# Count missing values per column
print(holes.isnull().sum()[["temperature", "wind_speed", "gas_demand"]])

# Percentage missing
print((holes.isnull().sum() / len(holes) * 100).round(2)["temperature"])

# Drop rows with any NaN in specific columns
print(len(holes.dropna(subset=["temperature", "gas_demand"])))

# Fill missing values
holes["temperature"] = holes["temperature"].fillna(holes["temperature"].median())
print(holes["temperature"].isnull().sum())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">temperature    3
wind_speed     0
gas_demand     0
dtype: int64
0.07
4015
0</div>

Filling with the median of the whole column, as above, uses the future to fill the past, which is the wrong habit for a time series. py-tidymodels provides recipe steps for imputation that learn imputation values from training data and apply them consistently to test data; Chapter 9 returns to the time-series version of this problem:

```python
holes = de.copy()
holes.loc[[10, 11, 400], "temperature"] = np.nan
train_holes = holes.iloc[:n_train]

rec = (
    recipe(train_holes, "gas_demand ~ temperature + wind_speed")
    .step_impute_median(["temperature"])
)
print(type(rec).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Recipe</div>

> **py-tidymodels Extra:** py-tidymodels v0.9.1 added NaN-aware data splitting. Functions like `initial_time_split()` accept `target` and `drop_na_target` parameters to automatically handle rows where the target variable is missing.

## Merging DataFrames

Combining data from multiple sources is common in practice. pandas provides `merge()` for SQL-style joins:

```python
# Left join: attach each country's yearly mean demand to every one of its days
yearly = (
    gas.assign(year=gas["date"].dt.year)
    .groupby(["country", "year"], as_index=False)["gas_demand"].mean()
    .rename(columns={"gas_demand": "year_mean_demand"})
)
joined = gas.assign(year=gas["date"].dt.year).merge(yearly, on=["country", "year"], how="left")
print(joined.shape, joined["year_mean_demand"].isnull().sum())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(96432, 9) 0</div>

Join types: `"inner"` (intersection), `"left"` (keep all left rows), `"right"` (keep all right rows), `"outer"` (union). For time series work, `pd.merge_asof()` handles inexact date matching:

```python
# Join on nearest preceding date (useful for irregular time series)
weekly = de[de["date"].dt.dayofweek == 0][["date", "temperature"]].rename(columns={"temperature": "monday_temp"})
combined = pd.merge_asof(de[["date", "gas_demand"]].sort_values("date"), weekly.sort_values("date"), on="date")
print(combined.head(8))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date    gas_demand  monday_temp
0 2013-01-01  53125.284431          NaN
1 2013-01-02  47852.935343          NaN
2 2013-01-03  23259.387347          NaN
3 2013-01-04  37440.428912          NaN
4 2013-01-05  40268.128319          NaN
5 2013-01-06  33029.233922          NaN
6 2013-01-07  40833.761906          5.2
7 2013-01-08  28538.152773          5.2</div>

Note: a join that carries a yearly mean back onto each day, as in the first example, lets each day see the rest of its year. That is acceptable for description and wrong for a forecasting feature, because a forecast date would be using information from after it.

## Data Types

pandas distinguishes between data types, and py-tidymodels respects these distinctions:

```python
# Check types
print(gas.dtypes)

# Common types:
# int64, float64    → numeric (used as predictors directly)
# object, category  → categorical (dummy-encoded by formulas)
# datetime64        → datetime (auto-excluded from formulas)
# bool              → boolean (treated as numeric 0/1)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">date               datetime64[ns]
temperature               float64
wind_speed                float64
gas_demand                float64
country                    object
demand_demeaned           float64
demand_rank               float64
dtype: object</div>

Categorical columns in a formula are automatically dummy-encoded. Datetime columns are automatically excluded (use recipe steps like `step_date()` to extract features from them).

```python
# Convert types explicitly
gas["country"] = gas["country"].astype("category")
print(gas["country"].dtype, gas["date"].dtype)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">category datetime64[ns]</div>

## String and Datetime Operations

pandas provides rich string and datetime functionality that you will use when preparing data for modeling.

**String operations** via the `.str` accessor:

```python
countries = pd.Series(gas["country"].astype(str).unique())
print(countries.str.upper().head(3).tolist())
print(countries[countries.str.contains("Re")].tolist())

# Split and extract
print(countries[countries.str.contains(" ")].str.split().str[0].tolist())

# Replace patterns
print(countries.str.replace(r"\s+", "_", regex=True)[countries.str.contains(" ")].tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['AUSTRIA', 'BELGIUM', 'BULGARIA']
['Czech Republic']
['Czech']
['Czech_Republic']</div>

**Datetime operations** via the `.dt` accessor:

```python
dates = de["date"]
parts = pd.DataFrame({"year": dates.dt.year, "month": dates.dt.month,
                      "day_of_week": dates.dt.dayofweek,  # 0=Monday, 6=Sunday
                      "quarter": dates.dt.quarter})
print(parts.iloc[[0, 500, 2000]])

# Time differences
days_since_start = (dates - dates.min()).dt.days
print(days_since_start.iloc[[0, 1, -1]].tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      year  month  day_of_week  quarter
0     2013      1            1        1
500   2014      5            4        2
2000  2018      6            6        2
[0, 1, 4017]</div>

These accessors are vectorized --- they operate on the entire Series at once. Never loop through rows to extract datetime components.

> **Coming from R?** The `.str` accessor is analogous to `stringr` functions. The `.dt` accessor maps to `lubridate` functions like `year()`, `month()`, `wday()`.

## numpy Essentials

numpy provides the numerical foundation. Key operations used throughout py-tidymodels:

```python
import numpy as np

# Array creation
x = np.array([1, 2, 3, 4, 5])
zeros = np.zeros(100)
sequence = np.arange(0, 10, 0.5)
grid = np.linspace(0, 1, 50)

# Mathematical functions
print(np.log(x).round(3), np.exp(x).round(1), np.sqrt(x).round(3), np.mean(x), np.std(x).round(3))
print(np.corrcoef(de["temperature"], de["gas_demand"])[0, 1].round(3))   # correlation matrix entry

# Random number generation (modern API)
rng = np.random.default_rng(seed=42)
sample = rng.normal(loc=0, scale=1, size=100)
print(sample.mean().round(4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">[0.    0.693 1.099 1.386 1.609] [  2.7   7.4  20.1  54.6 148.4] [1.    1.414 1.732 2.    2.236] 3.0 1.414
-0.629
-0.0503</div>

The correlation between temperature and demand is strongly negative: cold days burn more gas. Every model in the next chapters starts from that fact.

> **py-tidymodels Extra:** py-tidymodels uses `np.random.default_rng(seed)` for local random number generation rather than the global `np.random.seed()`. This ensures reproducibility without global state pollution.

## Summary

The Python data science stack --- pandas for data manipulation, numpy for numerical computing --- provides the foundation that py-tidymodels builds upon. Method chaining produces readable transformation pipelines. Vectorized operations ensure performance. Groupby aggregations handle grouped data. Missing value detection and type awareness are prerequisites for reliable modeling.

Every py-tidymodels function takes DataFrames in and returns DataFrames out. Once these operations feel familiar, the rest of the book reads more easily.

## Exercises

1. **Method Chaining**: Using the Germany series, write a single method chain that keeps days with demand above the median, adds a log-transformed demand column, sorts by it, and selects only three columns of interest.

2. **Groupby Analysis**: On the 24-country panel compute the mean, standard deviation, and count of `gas_demand` per country. Which country has the highest coefficient of variation (std/mean)?

3. **Missing Value Audit**: Write a function that takes a DataFrame and returns a summary DataFrame with columns `column_name`, `n_missing`, `pct_missing`, and `dtype`, sorted by `pct_missing` descending. Apply it to the gas panel, then to a copy where you have blanked out 5 percent of `temperature`.

4. **Reshaping**: Create a wide DataFrame with three model names and four metric columns. Melt it to long format. Then pivot it back. Verify that the round-trip produces the original structure.
