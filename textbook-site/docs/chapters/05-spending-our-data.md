# Chapter 5: Spending Our Data

![Concept visual: a cracked glass wall between past and future data, with particles leaking through and a night owl guarding.](../images/art/concept-ch05-data-leakage.jpg)

## Learning Objectives

- Understand why holding out test data is essential for honest model evaluation
- Use `initial_time_split()` for chronological train/test splitting
- Recognize the data leakage risks that splitting prevents
- Appreciate validation sets as a middle ground between training and testing
- Know when and how to use `drop_na_target` for datasets with missing target values

![Style A: train (learn), CV assess, sealed test. Spend the future last.](../images/style-a/sa_ch05_spend_data.png)

## The Fundamental Problem

A model that memorizes its training data can report perfect training metrics while being useless on new data. This is overfitting, and it is the central problem in prediction work.

The solution is simple in principle: evaluate models on data they have never seen. But the execution requires discipline. You must decide *before fitting any model* how to partition your data, and you must never use the test set for any decision, including feature selection, hyperparameter tuning, and model comparison. The test set is spent once, at the very end, to give an unbiased estimate of future performance.

py-tidymodels enforces this discipline through its splitting functions in `py_rsample`.

## Train/Test Splits

```mermaid
graph LR
    D[Germany, 4,018 days] --> TR[Training Set<br/>80% = 3,214]
    D --> TE[Test Set<br/>20% = 804]
    style TR fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style TE fill:#43222E,stroke:#F07178,color:#E6EDF7
```

### Basic Splitting

The simplest split divides data into two parts: a training set for model fitting and a test set for evaluation:

```python
import numpy as np
import pandas as pd
from py_rsample.initial_split import initial_time_split

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)

split = initial_time_split(de, prop=0.8)
train = split.training()
test = split.testing()

print(f"Training: {len(train)} rows")
print(f"Testing:  {len(test)} rows")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Training: 3214 rows
Testing:  804 rows</div>


The `prop` parameter controls the fraction allocated to training. A value of 0.8 means 80% training, 20% testing.

### Chronological Splitting

```mermaid
gantt
    title Time Series Cross-Validation (5 folds)
    dateFormat YYYY
    section Fold 1
    Training :done, 2015, 2018
    Test     :active, 2018, 2019
    section Fold 2
    Training :done, 2015, 2019
    Test     :active, 2019, 2020
    section Fold 3
    Training :done, 2015, 2020
    Test     :active, 2020, 2021
    section Fold 4
    Training :done, 2015, 2021
    Test     :active, 2021, 2022
    section Fold 5
    Training :done, 2015, 2022
    Test     :active, 2022, 2023
```

![Chronological vs random split: the top panel shows correct chronological splitting with a clear split point, the bottom panel shows dangerous random splitting where future data leaks into training](../images/ch05_chronological_split.png)

For time-ordered data, random splitting is dangerous. If you randomly assign rows to train and test, future observations leak into the training set, and the model learns patterns it should not have access to. This produces optimistic evaluation metrics that do not reflect real-world performance.

`initial_time_split()` splits **chronologically** --- the first `prop` fraction of rows becomes training, and the remainder becomes testing:

```python
# Time series data: split at 80% of the timeline
split = initial_time_split(de, prop=0.8, date_column="date")
train = split.training()
test = split.testing()

# All training dates precede all test dates
print(f"Train ends:   {train['date'].max().date()}")
print(f"Test starts:  {test['date'].min().date()}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Train ends:   2021-10-19
Test starts:  2021-10-20</div>


The `date_column` parameter specifies which column contains the date. The data is sorted by this column before splitting, ensuring strict temporal ordering.

> **Coming from R?** This is equivalent to `rsample::initial_time_split()` in R. The `prop` parameter works identically. The `date_column` parameter replaces the need to pre-sort data.

### Gap Splitting

Sometimes you want a gap between training and test data to prevent information leakage from lag features. The parameter for this is `lag`, **not** `gap` --- `initial_time_split()` accepts `**kwargs` for forward compatibility, so passing `gap=7` does not raise an error, but it is silently ignored and has no effect on the split whatsoever:

```python
# This looks like it creates a 7-row gap, but gap is not a real parameter.
# It is swallowed by **kwargs and does nothing.
split_broken = initial_time_split(de, prop=0.8, date_column="date", gap=7)

# The correct parameter is lag=
split_fixed = initial_time_split(de, prop=0.8, date_column="date", lag=7)

train_b, test_b = split_broken.training(), split_broken.testing()
train_f, test_f = split_fixed.training(), split_fixed.testing()

print(f"gap=7  (wrong):  test_start={test_b['date'].min().date()}  n_test={len(test_b)}")
print(f"lag=7 (correct): test_start={test_f['date'].min().date()}  n_test={len(test_f)}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">gap=7  (wrong):  test_start=2021-10-20  n_test=804
lag=7 (correct): test_start=2021-10-27  n_test=797</div>


`gap=7` produces the exact same split as passing nothing at all --- `test_start` and `n_test` are unchanged. `lag=7`, by contrast, pushes `test_start` forward by 7 days and drops the 7 rows that would otherwise have fallen in the gap, shrinking the test set from 804 rows to 797.

`lag` accepts three forms, and they are **not** interchangeable once your data isn't daily-frequency: an `int` is a **row count** (skip N rows between train and test, regardless of the calendar gap that implies), while a period string like `"7 days"`/`"1 month"` or a `pd.Timedelta` is a **calendar duration** (skip however many rows fall within that duration). On daily data the two coincide --- `lag=7` and `lag="7 days"` both drop 7 rows. On weekly data (one row every 7 days) they diverge sharply: `lag=7` (int) skips 7 *rows*, i.e. 49 calendar days, while `lag="7 days"` (str) skips only the 1 row that falls within a literal 7-day window. Verified directly:

```python
weekly = (de.set_index("date")[["gas_demand"]].resample("7D").mean().reset_index())   # one row per week

s_int = initial_time_split(weekly, prop=0.8, date_column="date", lag=7)        # int: row count
s_str = initial_time_split(weekly, prop=0.8, date_column="date", lag="7 days")  # str: calendar duration

print(f"weekly rows: {len(weekly)}")
print(f"lag=7 (int):      test_start={s_int.testing()['date'].min().date()}  n_test={len(s_int.testing())}")
print(f"lag='7 days':     test_start={s_str.testing()['date'].min().date()}  n_test={len(s_str.testing())}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">weekly rows: 574
lag=7 (int):      test_start=2021-12-07  n_test=108
lag='7 days':     test_start=2021-10-26  n_test=114</div>


For daily data (the common case for this chapter's Germany series), pick whichever form matches how you think about the gap. If your recipe creates 14-day lag features on daily data, `lag=14` (or equivalently `lag="14 days"`) ensures the test set's lag features do not reach into the training period:

```python
split = initial_time_split(de, prop=0.8, date_column="date", lag=14)
print(len(split.training()), len(split.testing()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">3214 790</div>

> **Pitfall:** Because `initial_time_split()` accepts arbitrary `**kwargs` without validating unknown keys, a typo'd or misremembered parameter name (`gap=`, `buffer=`, `horizon=`) fails silently instead of raising a `TypeError`. Always inspect the resulting split's `test_start` / `n_test` after adding a lag, the way this section does, to confirm the gap actually took effect --- do not trust that the call worked just because it did not error.

## What About Stratified Splitting?

![Stratified vs random split: random splitting can over-represent rare categories in the test set, while stratified splitting preserves the original proportions in both train and test](../images/ch05_stratified_vs_random.png)

Stratified splitting ensures that the train and test sets have similar distributions of a key variable (e.g., similar proportions of each country in a panel). This is important for classification problems and for datasets where certain categories are rare.

py-tidymodels' `initial_time_split()` does not currently support stratification. For non-temporal data where stratification is needed, you can pre-stratify manually:

```python
from sklearn.model_selection import train_test_split

# Stratify the panel by country: each country keeps its share of train and test rows
tr_rand, te_rand = train_test_split(gas, test_size=0.2, stratify=gas["country"], random_state=42)
print(tr_rand["country"].value_counts(normalize=True).head(3).round(4).to_dict())
print(te_rand["country"].value_counts(normalize=True).head(3).round(4).to_dict())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'France': 0.0417, 'Italy': 0.0417, 'Germany': 0.0417}
{'Sweden': 0.0417, 'Finland': 0.0417, 'Latvia': 0.0417}</div>

For temporal data, stratification is rarely appropriate because it would violate chronological ordering.

> **Coming from R?** R's `rsample::initial_split(strata=)` provides built-in stratification. This is a gap in the current py-tidymodels implementation.

Where one split holds out a single window, resampling repeats the hold-out. The two resampling schemes below behave very differently on a time series. `time_series_cv` always assesses on days after the ones it fits on, and the analysis window grows. `vfold_cv` shuffles the rows, so every fold fits on days that come after some of the days it scores:

![Two panels of fold layouts over 1,461 rows in time order. Left, four rolling-origin folds where the blue analysis rows grow and the amber assessment rows always follow them. Right, five vfold_cv folds where amber assessment rows are scattered through the whole span.](../images/ch05_resampling_fold_layout.png)

*Fold layouts drawn from the splits that `time_series_cv(initial="730 days", assess="90 days", skip="120 days")` and `vfold_cv(v=5, seed=42)` return, on Germany's first four years of gas demand.*

## Validation Sets

A validation set is a third partition, carved from the training data, used for model selection decisions during development. The typical split is:

- **Training** (60-70%): Fit models
- **Validation** (10-20%): Compare models, select hyperparameters
- **Test** (20%): Final unbiased evaluation

```python
data = de

# Two-stage split
split = initial_time_split(data, prop=0.8, date_column="date")
train_val = split.training()
test = split.testing()

# Split training further for validation
val_split = initial_time_split(train_val, prop=0.75, date_column="date")  # 0.75 * 0.8 = 0.6
train = val_split.training()
validation = val_split.testing()

print(f"Training:   {len(train)} rows ({len(train)/len(data):.0%})")
print(f"Validation: {len(validation)} rows ({len(validation)/len(data):.0%})")
print(f"Testing:    {len(test)} rows ({len(test)/len(data):.0%})")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Training:   2410 rows (60%)
Validation: 804 rows (20%)
Testing:    804 rows (20%)</div>


In practice, cross-validation (Chapter 18) is usually preferred over a single validation set because it uses data more efficiently. But explicit validation sets are useful when:

- The dataset is very large and cross-validation is computationally expensive
- You need a fixed development set for rapid iteration
- The evaluation metric requires a sufficiently large sample

## Data Leakage

![Three types of data leakage: target leakage (predictor derived from target), temporal leakage (random split mixes future into training), and preprocessing leakage (fit scaler on full data before splitting)](../images/ch05_data_leakage_types.png)

Data leakage occurs when information from outside the training set influences model fitting. It produces unrealistically good evaluation metrics and models that fail in production. Common forms:

### Target Leakage

A predictor that is derived from or is a proxy for the target:

```python
# WRONG: a rescaled copy of the target is not a predictor, it is the target
leaky = de.assign(demand_ratio=de["gas_demand"] / de["gas_demand"].mean())
print(round(leaky[["gas_demand", "demand_ratio"]].corr().iloc[0, 1], 6))   # a perfect "predictor" of the target
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">1.0</div>

### Temporal Leakage

Using future information to predict the past:

```python
# WRONG: random split mixes future days into training
rand_train, rand_test = train_test_split(de, test_size=0.2, random_state=0)
print(f"random split: train contains days after the first test day: "
      f"{(rand_train['date'] > rand_test['date'].min()).sum()} rows")

# CORRECT: chronological split
split = initial_time_split(de, prop=0.8, date_column="date")
print(f"time split:   latest train {split.training()['date'].max().date()} < earliest test {split.testing()['date'].min().date()}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">random split: train contains days after the first test day: 3213 rows
time split:   latest train 2021-10-19 &lt; earliest test 2021-10-20</div>

### Preprocessing Leakage

Fitting preprocessing steps on the full dataset before splitting:

```python
# WRONG: normalization parameters computed on full data (including test)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
de_scaled = scaler.fit_transform(de[["temperature", "wind_speed"]])
# Now split --- but the scaler already saw test data statistics
leaky_mean = scaler.mean_[0]

# CORRECT: split first, then fit preprocessing on training only
split = initial_time_split(de, prop=0.8)
train = split.training()
test = split.testing()
honest_mean = train["temperature"].mean()
print(f"temperature mean seen by scaler: leaky {leaky_mean:.2f}, training-only {honest_mean:.2f}")
# Recipe/workflow handles preprocessing correctly
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">temperature mean seen by scaler: leaky 10.21, training-only 10.18</div>

py-tidymodels prevents preprocessing leakage by design. When you use a `Recipe` inside a `Workflow`, the recipe is fitted (prepped) only on the training data. The test data is transformed using training-derived parameters.

### Feature Selection Leakage

A subtler form of leakage occurs when feature selection uses the full dataset:

```python
# WRONG: feature selection sees test data
from sklearn.feature_selection import SelectKBest, f_regression
X = de[["temperature", "wind_speed"]]
y = de["gas_demand"]
selector = SelectKBest(f_regression, k=1).fit(X, y)  # All data
print("kept using all rows:", X.columns[selector.get_support()].tolist())
# Now split --- but feature selection already used test data

# CORRECT: feature selection inside a recipe
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors

rec = (
    recipe(train, "gas_demand ~ temperature + wind_speed")
    .step_select_corr(all_numeric_predictors(), threshold=0.9)
)
# step_select_corr learns correlation structure from training data only
print(type(rec).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">kept using all rows: ['temperature']
Recipe</div>

Any data-dependent operation --- imputation, normalization, feature selection, PCA --- must be done after splitting, using only training data. The recipe/workflow pattern ensures this automatically.

## Handling Missing Target Values

Real-world datasets sometimes have missing values in the target variable. Common reasons include:

- **Trailing future rows**: forecasting datasets where future target values are not yet known
- **Scattered gaps**: data collection failures or survey non-response

py-tidymodels provides built-in NaN target handling:

```python
# Automatically drop rows where the target is NaN before splitting
trailing = de.copy()
trailing.loc[trailing.index[-30:], "gas_demand"] = np.nan   # 30 future days with no target yet

kept = initial_time_split(trailing, prop=0.8, date_column="date", target="gas_demand", drop_na_target=True)
plain = initial_time_split(trailing, prop=0.8, date_column="date", target="gas_demand", drop_na_target=False)
print("drop_na_target=True :", len(kept.training()), len(kept.testing()))
print("drop_na_target=False:", len(plain.training()), len(plain.testing()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">drop_na_target=True : 3190 798
drop_na_target=False: 3214 804</div>

The `target` parameter specifies which column to check for NaN values, and `drop_na_target=True` removes those rows before computing the split point. This is cleaner than manual filtering because it happens atomically with the split.

> **py-tidymodels Extra:** NaN target handling was added in v0.9.1. All split functions (`initial_time_split`, `time_series_cv`, `vfold_cv`, and the nested/global variants) support these parameters.

## The Test Set Is Sacred

It bears repeating: the test set must be used exactly once. Every time you peek at test metrics and then adjust your model, you contaminate the estimate. The test set becomes a second validation set, and your reported metrics are optimistic.

Practical guidelines for test set discipline:

1. **Split before anything else.** The very first operation on your data should be the train/test split.
2. **Lock the test set away.** Do not compute summary statistics on the test set. Do not visualize it. Do not use it to decide whether to log-transform the target.
3. **Use cross-validation for development.** All model selection, hyperparameter tuning, and feature engineering decisions should be made using the training set alone, typically via cross-validation (Chapter 18).
4. **Evaluate once at the end.** When you have finalized your model, evaluate it on the test set and report those metrics.

This discipline is harder than it sounds. The temptation to "just check" the test set is constant. But every check degrades the unbiasedness of your final estimate.

## How Much Data for Training?

The `prop` parameter controls how much data goes to training. Common choices:

- **0.75-0.80**: Standard starting point. Sufficient test data for reliable metrics.
- **0.90**: When data is scarce. Small test set may produce noisy metrics.
- **0.50-0.67**: When you want a large test set for high-confidence evaluation.

For time series, the "proportion" is conceptually the fraction of the timeline dedicated to training. If you have 5 years of data and use `prop=0.8`, you train on 4 years and test on 1 year.

For Germany's 4,018 days, `prop=0.8` gives 3,214 training days and 804 test days (about 2.2 years). This is a reasonable balance --- the training set is large enough for most models, and the test set has enough observations for reliable metric estimates.

The right answer depends on:
- How much data is available (more data allows smaller training fractions)
- How stable the data-generating process is (non-stationary data benefits from larger training sets)
- How precisely you need to estimate test performance (larger test sets give tighter confidence intervals)

## Practical Example: A Germany Gas-Demand Split

```python
# Split 80/20 (de was loaded above)
split = initial_time_split(de, prop=0.8)
train = split.training()
test = split.testing()

print(f"Training: {len(train)} rows ({len(train)/len(de):.0%})")
print(f"Testing:  {len(test)} rows ({len(test)/len(de):.0%})")

# Compare the two periods
print(f"\nMean demand (train): {train['gas_demand'].mean():,.0f}")
print(f"Mean demand (test):  {test['gas_demand'].mean():,.0f}")
print(f"\nMean temperature (train): {train['temperature'].mean():.2f}")
print(f"Mean temperature (test):  {test['temperature'].mean():.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Training: 3214 rows (80%)
Testing:  804 rows (20%)

Mean demand (train): 34,733
Mean demand (test):  38,826

Mean temperature (train): 10.18
Mean temperature (test):  10.31</div>


Mean temperature is almost the same in the two periods, yet mean demand is about 12 percent higher in the test window. That is the upward drift from Chapter 4 showing up: the test set is the future, and the future is not drawn from the same distribution as the past. Note also that the test window starts in October, so it covers only part of the seasonal cycle.

## Three-way splits

`initial_validation_time_split` cuts an already ordered frame into training, validation, and test in one call. `prop` is `(training, validation)`; the rest is the test set. `validation_set` stacks the training and validation rows into the one-split rset that `fit_resamples` and `tune_grid` already accept, and leaves the test rows behind. `initial_validation_split` is the same three shares drawn at random (`seed=` repeats the draw). See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_rsample import initial_validation_split, initial_validation_time_split, validation_set

frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=20, freq="D"),
    "y": list(range(20)),
})
ordered = initial_validation_time_split(frame, prop=(0.6, 0.2), date_column="date")
print(len(ordered.training()), len(ordered.validation()), len(ordered.testing()))
rset = validation_set(ordered)
print(len(rset), rset.splits[0].assessment()["y"].tolist())
random_split = initial_validation_split(frame, prop=(0.6, 0.2), seed=1)
print(len(random_split.training()), len(random_split.validation()), len(random_split.testing()))
```

That prints `12 4 4`, then `1 [12, 13, 14, 15]`, then `12 4 4`. The assessment rows of the rset are the validation rows, and the test rows play no part. [Chapter 21](13-grid-search.md#last-fit) uses the same split with `last_fit(..., add_validation_set=True)`.

## Summary

Splitting data into training and test sets is the foundation of honest model evaluation. `initial_time_split()` provides chronological splitting that prevents temporal leakage. The test set should be used exactly once, at the end. Validation sets offer an intermediate evaluation surface for model development. Data leakage --- from target variables, temporal ordering, or preprocessing --- produces misleadingly optimistic results and must be prevented by splitting before any data-dependent processing. py-tidymodels' workflow architecture prevents preprocessing leakage by design.

## Exercises

1. **Split Comparison**: Split Germany's series using `initial_time_split()` with `prop=0.7`, `0.8`, and `0.9`. Compare the size of each test set. Does mean demand differ meaningfully between training and test for each split?

2. **Temporal Ordering**: Verify that `initial_time_split()` preserves chronological ordering on the gas data. What is the latest date in training and the earliest date in testing? Now shuffle the rows of `de` before splitting with `date_column="date"` and repeat. What does the `date_column` argument buy you?

3. **Leakage Detection**: A colleague creates a feature `country_mean_demand` by computing each country's mean demand on the full panel, then splits into train/test. Explain why this leaks information and how to fix it using a recipe step instead.

4. **NaN Target**: Create a synthetic dataset with 100 rows where the last 10 rows have `NaN` target values. Split with `drop_na_target=True` and without. How do the split sizes differ?

5. **Gap Splitting**: Explain why a gap between training and test periods is important when using lag features. If your recipe creates 7-day lags, what is the minimum gap you should use?
