# Chapter 18: Resampling for Evaluating Performance

## Learning Objectives

- Understand why a single train/test split provides an uncertain estimate of model performance
- Use V-fold cross-validation (`vfold_cv`) for reliable performance estimation
- Apply time series cross-validation for temporal data
- Evaluate workflows across resamples with `fit_resamples()`
- Speed up cross-validation with parallel processing

## The Problem with a Single Split

In Chapter 5, we split data into training and test sets and evaluated on the test set. This gives one number --- a single RMSE, a single R-squared. But how reliable is that number?

The answer depends on the test set size. With a small test set, the metric estimate is noisy. A different random split might produce a very different RMSE. With a large test set, you waste training data.

**Resampling** solves this by creating multiple train/test splits from the same data and averaging the results. Each split gives an estimate; the average is more stable, and the spread reveals uncertainty.

![Style A: holdout is one look; time_series_cv slides a gold assess window; time_series_nested_cv keeps the outer coral test sealed while inner windows tune.](../images/style-a/sa_ch10_holdout_cv_nested.png)

## V-Fold Cross-Validation

The snippets in this chapter run in order against the synthetic tables built below: a housing-style table `ames` (2,930 rows, seed 42), a daily `demand` series, and a two-store daily panel. Swap in your own data under the same names.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# Housing-style table: 2,930 rows, numeric and categorical predictors
n = 2930
ames = pd.DataFrame({
    "gr_liv_area": rng.normal(1500, 400, n).round(0),
    "year_built": rng.integers(1900, 2010, n).astype(float),
    "overall_qual": rng.integers(1, 10, n).astype(float),
    "neighborhood": rng.choice(["North", "South", "East", "West", "Center"], n),
})
ames["sale_price"] = (
    90 * ames["gr_liv_area"] + 400 * (ames["year_built"] - 1900)
    + 9000 * ames["overall_qual"] + rng.normal(0, 25000, n)
).round(0)
train = ames.sample(frac=0.8, random_state=1).reset_index(drop=True)

# Daily demand series (two years) and a two-store daily panel
dates = pd.date_range("2022-01-01", periods=730, freq="D")
demand = 100 + 0.05 * np.arange(730) + 10 * np.sin(2 * np.pi * np.arange(730) / 7) + rng.normal(0, 3, 730)
ts_data = pd.DataFrame({"date": dates, "demand": demand})
ts_train = ts_data
data = pd.concat(
    [pd.DataFrame({"date": dates, "store_id": s, "y": demand * k + rng.normal(0, 2, 730)})
     for s, k in (("A", 1.0), ("B", 0.6))],
    ignore_index=True,
)
```

The most common resampling strategy splits data into V equal-sized **folds**. Each fold takes a turn as the test set while the remaining V-1 folds are used for training:

```python
from py_rsample.vfold_cv import vfold_cv

folds = vfold_cv(ames, v=10)
```

With `v=10`, this creates 10 splits. In each split, 90% of the data is training and 10% is testing. Every observation appears in exactly one test fold.

### Accessing Splits

```python
# Number of folds
print(len(folds))  # 10

# Access individual splits
first_split = folds[0]
train_fold = first_split.training()
test_fold = first_split.testing()

print(f"Training: {len(train_fold)} rows, Testing: {len(test_fold)} rows")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">10
Training: 2637 rows, Testing: 293 rows</div>

### Choosing V

- **V=5**: Common default. Faster but higher variance.
- **V=10**: Standard recommendation. Good balance of bias and variance.
- **V=n** (leave-one-out): Low bias but extremely high variance and computational cost.

For most problems, **10-fold CV** is the right starting point.

### Repeated Cross-Validation

For even more stable estimates, you can repeat the entire V-fold process multiple times with different random partitions:

```python
folds = vfold_cv(ames, v=10, repeats=3)
# Creates 30 splits: 10 folds x 3 repetitions
```

Repeated CV reduces the variance of the metric estimate at the cost of more computation. With 10-fold CV repeated 3 times, you fit 30 models instead of 10. This is worth it when the dataset is small and fold-to-fold variability is high.

![Repeated CV: 3 repeats of 5-fold CV yielding 15 total fits, with each fold taking a turn as the held-out test set](../images/ch10_repeated_cv.png)

```mermaid
graph TD
    subgraph "V-Fold CV (V=5)"
        direction TB
        F1["Fold 1: ████ ████ ████ ████ ▓▓▓▓"]
        F2["Fold 2: ████ ████ ████ ▓▓▓▓ ████"]
        F3["Fold 3: ████ ████ ▓▓▓▓ ████ ████"]
        F4["Fold 4: ████ ▓▓▓▓ ████ ████ ████"]
        F5["Fold 5: ▓▓▓▓ ████ ████ ████ ████"]
    end
    F1 --> AVG[Average Metrics<br/>RMSE ± SE]
    F2 --> AVG
    F3 --> AVG
    F4 --> AVG
    F5 --> AVG
```

![5-Fold Cross-Validation: Each fold takes a turn as the test set (red) while the rest are used for training (green)](../images/ch10_cv_folds.png)

> **Coming from R?** `vfold_cv()` works identically to R's `rsample::vfold_cv()`. The `v` parameter is the same. Repeated CV is also supported.

![Bootstrap sampling: drawing with replacement from the original sample, showing duplicates and out-of-bag observations](../images/ch10_bootstrap.png)

## Time Series Cross-Validation

For temporal data, standard V-fold CV violates chronological ordering --- future data leaks into training folds. Time series CV uses **rolling** or **expanding** windows:

```python
from py_rsample.time_series_cv import time_series_cv

cv = time_series_cv(
    ts_data,
    date_column="date",
    initial="365 days",     # Training window size
    assess="30 days",       # Test window size
    skip="30 days",         # Step between windows
)
```

This creates multiple splits where:
- Each training window starts from the beginning (expanding) or slides forward (rolling)
- Each test window immediately follows its training window
- No future data ever appears in the training set

### Visualizing Time Series CV

Conceptually, time series CV looks like this:

```
Split 1: [=====TRAIN=====][TEST]
Split 2: [======TRAIN======][TEST]
Split 3: [=======TRAIN=======][TEST]
Split 4: [========TRAIN========][TEST]
```

Each successive split has a larger training window (expanding) and tests on the next chronological period.

![Time Series CV (Expanding Window): Training windows grow over time; test windows follow chronologically; unused data shown in gray](../images/ch10_ts_cv_folds.png)

### Parameters

- `date_column`: The datetime column for ordering
- `initial`: Size of the first training window (e.g., `"365 days"`, `"6 months"`)
- `assess`: Size of each test window
- `skip`: How far to advance between splits (defaults to `assess`)
- `cumulative`: If `True` (default), training windows expand. If `False`, they slide at fixed size.

```python
# Expanding window (cumulative=True, default)
# Training grows: 365d, 395d, 425d, ...

# Sliding window (cumulative=False)
# Training stays fixed: 365d, 365d, 365d, ...
cv_sliding = time_series_cv(
    ts_data,
    date_column="date",
    initial="365 days",
    assess="30 days",
    cumulative=False,
)
```

> **py-tidymodels Extra:** Time series CV supports `target` and `drop_na_target` parameters for handling datasets with missing target values, added in v0.9.1.

## Evaluating with `fit_resamples()`

Rather than manually looping through folds, `fit_resamples()` automates the evaluation:

```python
from py_tune.tune import fit_resamples
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg
from py_yardstick.metrics import rmse, mae, r_squared, metric_set

# Define workflow
wf = (
    workflow()
    .add_formula("sale_price ~ gr_liv_area + year_built + overall_qual + neighborhood")
    .add_model(linear_reg())
)

# Create folds
folds = vfold_cv(train, v=10)

# Evaluate across all folds
metrics = metric_set(rmse, mae, r_squared)
results = fit_resamples(wf, resamples=folds, metrics=metrics)
```

`fit_resamples()` fits the workflow on each training fold, predicts on each test fold, and computes metrics. The result is a `TuneResults` object.

### Analyzing Results

```python
# Mean metrics across folds
results.show_best("rmse")

# Select the best configuration (useful when comparing within tune_grid)
results.select_best("rmse")

# One row per fold and metric, then summarise across folds
all_metrics = results.collect_metrics()
print(all_metrics.groupby("metric")["value"].agg(["mean", "std", "count"]))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">                   mean          std  count
metric                                     
mae        20352.945416  1303.845853     10
r_squared      0.752796     0.030343     10
rmse       25552.626731  1562.704461     10</div>

The `std` column reveals how much the metric varies across folds. A high standard deviation relative to the mean indicates unstable performance --- the model may be sensitive to which data it sees.

![Box plot of RMSE across 5 folds for three models, with individual fold results overlaid, showing both central tendency and spread](../images/ch10_cv_metric_distribution.png)

## Time Series CV with fit_resamples

For time series data, use time series CV instead of V-fold:

```python
from py_rsample.time_series_cv import time_series_cv
from py_parsnip.models.arima_reg import arima_reg

# Time series CV
cv = time_series_cv(ts_data, date_column="date", initial="365 days", assess="30 days")

wf_ts = (
    workflow()
    .add_formula("demand ~ .")
    .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1))
)

results = fit_resamples(wf_ts, resamples=cv, metrics=metric_set(rmse, mae))
results.show_best("rmse")
```

## Nested and Global CV

For panel data with groups, specialized CV functions exist:

```python
from py_rsample.time_series_cv import time_series_nested_cv, time_series_global_cv

# Per-group CV (each group gets its own folds)
nested_cv = time_series_nested_cv(
    data,
    date_column="date",
    group_col="store_id",
    initial="6 months",
    assess="1 month",
)

# Global CV (folds span all groups)
global_cv = time_series_global_cv(
    data,
    date_column="date",
    group_col="store_id",
    initial="6 months",
    assess="1 month",
)
```

These integrate with `WorkflowSet.fit_nested_resamples()` and `WorkflowSet.fit_global_resamples()` for multi-model comparison on grouped data.

## Parallel Processing

Cross-validation is embarrassingly parallel --- each fold is independent. Use `n_jobs` to distribute across CPU cores:

```python
# Sequential (default)
results = fit_resamples(wf, resamples=folds, metrics=metrics, n_jobs=1)

# All available cores
results = fit_resamples(wf, resamples=folds, metrics=metrics, n_jobs=-1)

# Specific number of workers
results = fit_resamples(wf, resamples=folds, metrics=metrics, n_jobs=4)
```

The parallel backend uses `loky` for true multiprocessing. Typical speedup is 3-6x on modern multi-core machines.

> **Coming from R?** R's `tune::fit_resamples()` uses the `parallel` backend (e.g., `doParallel`). py-tidymodels uses `joblib` with the `loky` backend, which provides true process-level parallelism without the Global Interpreter Lock limitation.

## Interpreting CV Results

Cross-validation produces two numbers you should always inspect: the **mean** and the **standard deviation** of each metric across folds.

The mean tells you expected performance. If the mean RMSE is 24,000, your model typically makes predictions that are off by about $24,000.

The standard deviation tells you how stable that estimate is. If the std is 1,800, the per-fold RMSE ranges from roughly 22,200 to 25,800 (one standard deviation on each side). If the std is 8,000, the model is inconsistent --- some folds are well-modeled and others are not.

**What to do with high CV variance:**
- Increase the number of folds (more folds = smaller test sets = more estimates)
- Use repeated CV to average over random partition effects
- Investigate whether certain subsets of data are harder to predict (geographic regions, time periods)
- Consider whether the model is too complex for the data size

**What a negative R-squared in one fold means:**
It means the model did worse than predicting the mean for that fold. This often happens when one fold contains an unusual subset of data. It does not necessarily mean the model is bad overall --- but it is a signal worth investigating.

## How Resampling Relates to Tuning

`fit_resamples()` evaluates a **fixed** workflow --- no hyperparameters are varied. It answers: "How well does this specific configuration perform?"

Chapter 19+ covers `tune_grid()`, which varies hyperparameters and evaluates each combination across resamples. The resampling infrastructure is the same; tuning adds the hyperparameter search layer on top.

```python
# fit_resamples: evaluate one configuration across V folds
results = fit_resamples(wf, resamples=folds, metrics=metrics)

# tune_grid: evaluate many configurations across V folds (Chapter 19+)
# tune_results = tune_grid(wf, resamples=folds, grid=param_grid, metrics=metrics)
```

## Row-matched CV metrics

When recipes remove rows (e.g., `step_naomit()` after `step_lag()`), the baked data has fewer rows than the original fold. py-tidymodels keeps truth and predictions in step row by row:

```python
# Recipe with lag features that produce NaN rows
from py_recipes import recipe, all_predictors

rec = (
    recipe(ts_train, "demand ~ .")
    .step_lag(["demand"], lags=[1, 7])
    .step_naomit(all_predictors())
)

wf = workflow().add_recipe(rec).add_model(linear_reg())

# CV metrics are computed on baked data (after NaN removal)
# Truth and predictions are aligned by index
results = fit_resamples(wf, resamples=cv, metrics=metrics)
```

This ensures that metrics reflect the actual predictions and never compare arrays of different shapes.

> **py-tidymodels Extra:** Row-aligned CV with NaN-dropping recipes is handled automatically. R's tidymodels requires manual handling of row count mismatches between prepped data and original data.

## Practical Example: Comparing CV Strategies

```python
import pandas as pd
from py_rsample.vfold_cv import vfold_cv
from py_rsample.time_series_cv import time_series_cv
from py_tune.tune import fit_resamples
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg
from py_yardstick.metrics import rmse, mae, metric_set

# Same workflow
wf = (
    workflow()
    .add_formula("sale_price ~ gr_liv_area + year_built + overall_qual + neighborhood")
    .add_model(linear_reg())
)

metrics = metric_set(rmse, mae)

# Strategy 1: 10-fold CV
folds_10 = vfold_cv(train, v=10)
results_10 = fit_resamples(wf, resamples=folds_10, metrics=metrics)

# Strategy 2: 5-fold CV
folds_5 = vfold_cv(train, v=5)
results_5 = fit_resamples(wf, resamples=folds_5, metrics=metrics)

# Compare
def summarise(res):
    return res.collect_metrics().groupby("metric")["value"].agg(["mean", "std", "count"])

print("10-fold CV:")
print(summarise(results_10))
print("\n5-fold CV:")
print(summarise(results_5))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">10-fold CV:
                mean          std  count
metric                                  
mae     20362.123881  1323.931569     10
rmse    25592.848652  1495.556216     10

5-fold CV:
                mean         std  count
metric                                 
mae     20351.951622  377.509983      5
rmse    25611.633733  405.738911      5</div>

## Resampling as a Foundation

Everything in the rest of this textbook builds on resampling. Hyperparameter tuning (Chapters 19+) is resampling with a parameter grid. Model comparison via WorkflowSet is resampling across multiple model specifications. Even conformal prediction uses resampling to calibrate prediction intervals.

The investment in understanding resampling pays dividends throughout your modeling practice. When someone asks "how well does your model perform?" the answer should never be a single number from a single train/test split. It should be "the mean RMSE across 10 folds is X with a standard deviation of Y," giving both a point estimate and a measure of uncertainty.

## Sliding resamples

`sliding_window` walks row positions. The current row is in the analysis set, plus `lookback` rows before it. The assessment set is rows `assess_start` through `assess_stop` after the current row. A repeated date can fall on both sides of that cut, because the cut is a row number.

`sliding_index` uses an index column. On a datetime column an integer offset counts days. Rows that share an index value stay on the same side of the cut.

`sliding_period` groups a datetime column by `period` (`"year"`, `"quarter"`, `"month"`, `"week"`, `"day"`, `"hour"`, `"minute"`, `"second"`, `"millisecond"`). `lookback`, `assess_start`, and `assess_stop` count groups. Every row in a selected group is included, so a panel date is wholly in training, wholly in assessment, or in neither. See [Parity API homes](../parity-homes.md).

![Three row-by-split grids showing sliding_window analysis rows in gold and assessment rows in blue: a one-row step gives nine splits, a step of 3 gives three, and assessing rows three and four ahead leaves a gap between the two sets](../images/ch10_sliding_resamples.png)

*A 14-row table, `sliding_window(lookback=3, ...)`. Top: with `assess_stop=2`, the default step walks one row at a time. Middle: the same window with `step=3` keeps every third split. Bottom: `assess_start=3, assess_stop=4` assesses rows three and four ahead, which leaves a gap between the analysis and assessment rows. `sliding_index()` on a daily date column gives the same layout as the top panel.*

<!-- wave-e-example -->
```python
import pandas as pd
from py_rsample import sliding_index, sliding_period, sliding_window

daily = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=8, freq="D"),
    "y": list(range(8)),
})
window = sliding_window(daily, lookback=2, assess_start=1, assess_stop=1)
print(len(window))
print(window[0].analysis()["date"].dt.strftime("%m-%d").tolist())
print(window[0].assessment()["date"].dt.strftime("%m-%d").tolist())

rows = []
for month in ("2024-01", "2024-02", "2024-03", "2024-04"):
    for symbol in ("A", "B"):
        rows.append({"date": pd.Timestamp(month + "-15"), "symbol": symbol, "y": 1.0})
panel = pd.DataFrame(rows)
monthly = sliding_period(
    panel, "date", period="month", lookback=1, assess_start=1, assess_stop=1
)
for split in monthly:
    train_months = sorted(set(split.analysis()["date"].dt.strftime("%Y-%m")))
    test_months = sorted(set(split.assessment()["date"].dt.strftime("%Y-%m")))
    print(train_months, test_months, len(split.analysis()), len(split.assessment()))
indexed = sliding_index(daily, "date", lookback=2, assess_start=1, assess_stop=1)
print(len(indexed), indexed.kind)
```

The window has 5 splits. The first analysis dates are 01-01, 01-02, 01-03 and the assessment date is 01-04. The monthly resamples print:

```text
['2024-01', '2024-02'] ['2024-03'] 4 2
['2024-02', '2024-03'] ['2024-04'] 4 2
```

Each month's two symbols stay together, and no training month is after the assessment month. `sliding_index` on the daily series also returns 5 splits (`sliding_index`), because an integer lookback of 2 is two days.

## One split from indices

`make_splits` builds one `RSplit`. The mapping form takes 0-based positions and the source frame. Analysis and assessment positions must be disjoint.

<!-- wave-e-example -->
```python
import pandas as pd
from py_rsample import make_splits

frame = pd.DataFrame({"y": list(range(20))})
one = make_splits({"analysis": [0, 1, 2, 3], "assessment": [4, 5]}, frame)
print(one.analysis()["y"].tolist(), one.assessment()["y"].tolist())
```

That prints `[0, 1, 2, 3] [4, 5]`.

## An inner calibration cut

`internal_calibration_split` carves one split's analysis rows into an inner analysis set and a calibration set. Pass one split, or an `InitialValidationSplit`. A resample collection (`vfold_cv`, `sliding_window`, `manual_rset`) is rejected: pass `resamples[0]` and `get_split_args(resamples)`. The calibration rows are `calibration(inner)`.

This function lives in `py_rsample` only. `py_tune` and `py_workflows` do not call it. A workflow calibrator still holds out its own time-ordered tail.

<!-- wave-e-example -->
```python
import pandas as pd
from py_rsample import calibration, initial_validation_time_split, internal_calibration_split

frame = pd.DataFrame({"y": list(range(20))})
split = initial_validation_time_split(frame, prop=(0.6, 0.2))
inner = internal_calibration_split(split, seed=1)
print(inner.analysis()["y"].tolist())
print(calibration(inner)["y"].tolist())
print(set(split.validation()["y"]).isdisjoint(set(inner.analysis()["y"])))
```

The inner analysis rows are `0` through `7`. The calibration rows are `8` through `11`. The validation rows (`12` through `15`) are not in that inner cut. The three-way split itself is [Chapter 5](05-spending-our-data.md#three-way-splits).

## The resample classes, and auditing them with `ResampleAudit`

The constructors above return small classes. You rarely build them yourself, but their names appear in reprs, type checks and error messages:

- `validation_set()` returns a `ValidationSet`: one split whose assessment set is the validation rows. `time_ordered` is `True` when it came from `initial_validation_time_split()`.
- `manual_rset()` returns a `ManualRSet`, one `RSplit` per id you pass.
- `sliding_window()`, `sliding_index()` and `sliding_period()` return a `SlidingResamples`. Its `kind` attribute names the constructor, and `params` holds `lookback`, `assess_start` and `assess_stop`.

All three iterate as `RSplit` objects and support `len()` and indexing, so `fit_resamples()` and the tuners take them the way they take `vfold_cv()`. The data below are two years of daily German gas demand from `_md/__data/european_gas_demand_weather_data.csv`. Each block in this section runs in a few seconds.

```python
import warnings
import pandas as pd
from py_rsample import (initial_validation_time_split, validation_set, make_splits,
                        manual_rset, sliding_period, audit_resamples, vfold_cv)
warnings.filterwarnings("ignore", category=UserWarning)

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = (gas[(gas["country"] == "Germany") & (gas["date"] >= "2022-01-01")
          & (gas["date"] < "2024-01-01")].reset_index(drop=True))
print(len(de), de["date"].min().date(), de["date"].max().date())

val = validation_set(initial_validation_time_split(de, prop=(0.6, 0.2), date_column="date"))
print(type(val).__name__, val)
print(val[0].validation()["date"].min().date(), val[0].validation()["date"].max().date())

h1 = de["date"] < "2023-01-01"
q = de.index[(de["date"] >= "2023-01-01") & (de["date"] < "2023-04-01")]
q2 = de.index[(de["date"] >= "2023-04-01") & (de["date"] < "2023-07-01")]
manual = manual_rset(
    [make_splits({"analysis": de.index[h1], "assessment": q}, de),
     make_splits({"analysis": de.index[de["date"] < "2023-04-01"], "assessment": q2}, de)],
    ids=["2023Q1", "2023Q2"],
)
print(type(manual).__name__, manual, [len(s.assessment()) for s in manual])

monthly = sliding_period(de, "date", period="month", lookback=11,
                         assess_start=1, assess_stop=1)
print(type(monthly).__name__, monthly.kind, len(monthly))
print(monthly)
```

```text
730 2022-01-01 2023-12-31
ValidationSet ValidationSet(id='validation', kind=time, train=438, validation=146)
2023-03-15 2023-08-07
ManualRSet ManualRSet(['2023Q1', '2023Q2']) [90, 91]
SlidingResamples sliding_period 12
SlidingResamples(sliding_period, 12 splits, lookback=11, assess_start=1, assess_stop=1, period='month')
```

The validation set holds 146 days, from mid-March to early August 2023. The last 146 rows are the test set, and `validation_set()` leaves them out. The manual rset has two quarterly assessment windows of 90 and 91 days. The monthly window trains on 12 months and assesses the next one, which gives 12 splits over two years.

`audit_resamples(splits, date_column=None, target_horizon=0, *, scheme=None, group_column=None)` checks the folds before you fit anything. It returns a `ResampleAudit` and does not raise. The audit has `scheme`, `n_folds`, `findings`, an `ok` property (no error-level findings), `to_dataframe()` and `to_dict()`.

```python
for name, rs in [("validation", val), ("manual", manual), ("monthly", monthly)]:
    a = audit_resamples(rs, date_column="date")
    print(name, type(a).__name__, a.scheme, a.n_folds, a.ok, len(a.findings))

gap = audit_resamples(manual, date_column="date", target_horizon=7, scheme="forward")
print(gap.ok, gap.to_dict()["counts"])
print(gap.to_dataframe()[["severity", "code", "fold"]].to_string(index=False))

shuffled = vfold_cv(de, v=5, seed=1)
leak = audit_resamples(shuffled, date_column="date", scheme="forward")
print(leak.ok, leak.to_dict()["counts"])
print(leak.to_dataframe().groupby(["severity", "code"]).size().to_string())
```

```text
validation ResampleAudit forward 1 True 0
manual ResampleAudit random 2 True 0
monthly ResampleAudit forward 12 True 0
True {'error': 0, 'warning': 2, 'info': 0}
severity             code   fold
 warning insufficient_gap 2023Q1
 warning insufficient_gap 2023Q2
False {'error': 5, 'warning': 2, 'info': 0}
severity  code                
error     test_not_after_train    5
warning   non_monotonic_folds     2
```

Three things show up here:

- The scheme is inferred from the class. A time-ordered `ValidationSet` and a `SlidingResamples` are audited as forward schemes. A `ManualRSet` is audited as `"random"`, so the date checks don't run on it until you pass `scheme="forward"`.
- With `target_horizon=7`, both manual splits get an `insufficient_gap` warning. The message reads "Only 0 row(s) between training and test; a label spanning 7 row(s) overlaps the test window." A 7-day-ahead label built on the last training day would reach into the assessment quarter. A warning leaves `ok` as `True`.
- Shuffled 5-fold CV audited as a forward scheme fails. All 5 folds assess dates that are not after their training dates.

The audit only reads indices. The three objects still fit like any other resamples:

```python
from py_parsnip import linear_reg
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import metric_set, rmse

wf = workflow().add_formula("gas_demand ~ temperature + wind_speed").add_model(linear_reg())
rows = []
for name, rs in [("validation", val), ("manual", manual), ("monthly", monthly)]:
    per_fold = fit_resamples(wf, rs, metrics=metric_set(rmse)).collect_metrics()
    rows.append({"resamples": name, "folds": len(per_fold),
                 "mean_rmse": per_fold["value"].mean(), "min": per_fold["value"].min(),
                 "max": per_fold["value"].max()})
print(pd.DataFrame(rows).round(0).to_string(index=False))
```

```text
 resamples  folds  mean_rmse     min     max
validation      1    12990.0 12990.0 12990.0
    manual      2    13784.0 12534.0 15035.0
   monthly     12    12949.0  7803.0 19013.0
```

`collect_metrics()` on a `fit_resamples()` result has one row per fold here, so the table summarises those rows. The mean RMSE is about 13,000 under all three schemes. The monthly windows show what one split hides: single months range from 7,803 to 19,013. `NestedResamples`, the outer-by-inner design, has its own `audit()`; see [Chapter 25](82-nested-cross-validation.md#reading-the-design-and-the-result-objects).

## Summary

Resampling provides more reliable performance estimates than a single train/test split. V-fold cross-validation (`vfold_cv`) is the standard approach for non-temporal data; time series CV respects chronological ordering for temporal data. `fit_resamples()` automates the evaluation loop, fitting the workflow on each training fold and computing metrics on each test fold. Parallel processing via `n_jobs` speeds up the computation. The resulting metrics include both the mean and standard deviation across folds, revealing both performance level and stability.

## Exercises

1. **V Sensitivity**: Evaluate the same workflow with `vfold_cv(v=5)`, `vfold_cv(v=10)`, and `vfold_cv(v=20)`. How does the mean RMSE change? How does the standard deviation change? Which V gives the most stable estimate?

2. **CV vs. Single Split**: Compare the RMSE from a single `initial_time_split()` test set to the mean RMSE from 10-fold CV. Are they similar? How does the CV standard deviation compare to the gap between the two estimates?

3. **Time Series CV Windows**: For a time series dataset, create CV with `initial="180 days"` and `initial="365 days"`. How many folds does each produce? How does the mean RMSE differ?

4. **Parallel Speedup**: Time `fit_resamples()` with `n_jobs=1` and `n_jobs=-1` on a 10-fold CV with a moderately complex model (e.g., `rand_forest(trees=200)`). What is the speedup ratio?

5. **Expanding vs. Sliding**: Create time series CV with `cumulative=True` and `cumulative=False`. Compare the mean RMSE. When would you prefer one over the other?
