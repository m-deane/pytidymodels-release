# Resampling Guide

Cross-Validation and Train/Test Splits for reliable model evaluation.

## Overview

**Resampling** is the process of creating multiple training/testing splits to evaluate model performance more reliably than a single train/test split.

### Key Resampling Methods

| Method | Use Case | Function |
| --- | --- | --- |
| Train/Test Split | Single evaluation | `initial_split()`, `initial_time_split()` |
| K-Fold CV | General ML | `vfold_cv()` |
| Time Series CV | Forecasting | `time_series_cv()` |
| Nested CV | Grouped forecasting | `time_series_nested_cv()` |
| Global CV | Global models | `time_series_global_cv()` |
| Repeated CV | Reduce variance | `vfold_cv(repeats=3)` |

## Why Resampling Matters

### Problem: Single Split Can Be Misleading

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 40
data = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})
train, test = train_test_split(data, test_size=0.2, random_state=42)
print(len(train), len(test))
```

**Issues with single split:**

- High variance in performance estimates
- May select easy/hard test samples by chance
- Can't assess model stability
- Overfitting to test set if you tune based on it

### Solution: Multiple Splits via Cross-Validation

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

rng = np.random.default_rng(0)
n = 40
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + 0.3 * data["x2"] + rng.normal(scale=0.1, size=n)
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
folds = vfold_cv(data, v=5)
results = fit_resamples(wf, resamples=folds, metrics=metric_set(rmse, mae))
metrics = results.collect_metrics()
print(metrics.head())
```

## Train/Test Splits

### Basic Train/Test Split

```python
import numpy as np
import pandas as pd
from py_rsample import initial_split

rng = np.random.default_rng(0)
data = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
split = initial_split(data, prop=0.8)
train = split.training()
test = split.testing()
print(f"Train size: {len(train)}, Test size: {len(test)}")
```

### Stratified Split (Classification)

For classification, stratify by outcome to maintain class proportions:

```python
import numpy as np
import pandas as pd
from py_rsample import initial_split

species = np.array(["setosa", "versicolor", "virginica"] * 12)
data = pd.DataFrame({"x": np.arange(len(species), dtype=float), "species": species})
split = initial_split(data, prop=0.75, strata="species")
train = split.training()
test = split.testing()
print(train["species"].value_counts(normalize=True))
print(test["species"].value_counts(normalize=True))
```

### Time-Based Split

For time series, use chronological splits:

```python
import numpy as np
import pandas as pd
from py_rsample import initial_time_split

n = 40
data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "y": np.arange(n, dtype=float),
    }
)
split = initial_time_split(data, prop=0.8)
train = split.training()
test = split.testing()
print(train["date"].iloc[-1], test["date"].iloc[0], len(train), len(test))
```

!!! warning

    Always use chronological splits for time series (never random)!

## Standard Cross-Validation

### V-Fold Cross-Validation

```python
import numpy as np
import pandas as pd
from py_rsample import vfold_cv

data = pd.DataFrame({"x": np.arange(40, dtype=float), "y": np.arange(40, dtype=float)})
folds = vfold_cv(data, v=5)
print(len(list(folds)))
```

**Typical values:**

- **v=5:** Faster, higher bias
- **v=10:** Good balance (most common)
- **v=20:** Lower bias, slower

### Stratified V-Fold CV

For classification with imbalanced classes:

```python
import numpy as np
import pandas as pd
from py_rsample import vfold_cv

outcome = np.array(["yes"] * 30 + ["no"] * 10)
data = pd.DataFrame({"x": np.arange(40, dtype=float), "outcome": outcome})
folds = vfold_cv(data, v=5, strata="outcome")
print(len(list(folds)))
```

### Repeated V-Fold CV

Reduce variance by repeating CV multiple times:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
n = 40
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + rng.normal(scale=0.2, size=n)
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
folds = vfold_cv(data, v=3, repeats=2)
results = fit_resamples(wf, resamples=folds, metrics=metric_set(rmse))
print(results.collect_metrics().shape)
```

## Time Series Cross-Validation

### Why Time Series CV is Different

**Standard CV (WRONG for time series):**

```text
Fold 1: [Test][Train][Train][Train][Train]
         ^^^^^ Uses future data to predict past!
```

**Time Series CV (CORRECT):**

```text
Fold 1: [Train      ][Test]
Fold 2: [Train           ][Test]
Fold 3: [Train                ][Test]
         Always predict future from past!
```

`time_series_cv` takes `initial`, `assess`, and `slice_limit`. Period strings such as `"20 days"` work when the series covers that span. The short frames below use row counts.

### Rolling Window CV

Each fold uses a fixed-size training window:

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_cv

n = 40
data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "y": np.arange(n, dtype=float),
    }
)
folds = time_series_cv(
    data,
    date_column="date",
    initial=18,
    assess=4,
    skip=2,
    cumulative=False,
    slice_limit=3,
)
print(len(list(folds)))
```

### Expanding Window CV

Training window grows with each fold:

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_cv

n = 40
data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "y": np.arange(n, dtype=float),
    }
)
folds = time_series_cv(
    data,
    date_column="date",
    initial=18,
    assess=4,
    skip=2,
    cumulative=True,
    slice_limit=3,
)
print(len(list(folds)))
```

**When to use:**

- **Rolling:** Recent data most relevant (concept drift)
- **Expanding:** More training data improves model

## Group-Aware Cross-Validation

For panel/grouped time series (e.g., sales across multiple stores):

### Nested CV (Per-Group Models)

Each group gets independent CV splits. `time_series_nested_cv` is per-group single-level CV, not outer-by-inner nested tuning.

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_nested_cv

n = 20
a = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "store_id": "A",
        "y": np.arange(n, dtype=float),
    }
)
b = a.copy()
b["store_id"] = "B"
train_data = pd.concat([a, b], ignore_index=True)
cv_folds = time_series_nested_cv(
    train_data,
    group_col="store_id",
    date_column="date",
    initial=10,
    assess=3,
    skip=1,
    cumulative=False,
    slice_limit=2,
)
print(sorted(cv_folds))
```

### Global CV (Global Models)

All groups share the same CV splits:

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_global_cv

n = 20
a = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "store_id": "A",
        "y": np.arange(n, dtype=float),
    }
)
b = a.copy()
b["store_id"] = "B"
train_data = pd.concat([a, b], ignore_index=True)
cv_folds = time_series_global_cv(
    train_data,
    group_col="store_id",
    date_column="date",
    initial=10,
    assess=3,
    skip=1,
    cumulative=False,
    slice_limit=2,
)
print(len(list(cv_folds)))
```

## Choosing the Right Strategy

### Decision Tree

```text
Is your data time series?
|-- YES
|   |-- Multiple groups (stores, regions)?
|   |   |-- YES --> Per-group models?
|   |   |   |-- YES --> time_series_nested_cv()
|   |   |   +-- NO (global model) --> time_series_global_cv()
|   |   +-- NO (single entity) --> time_series_cv()
|   +-- Need simple split? --> initial_time_split()
|
+-- NO (general ML)
    |-- Classification with imbalanced classes?
    |   |-- YES --> vfold_cv(strata='outcome')
    |   +-- NO --> vfold_cv()
    |-- Small dataset (need low variance)?
    |   +-- YES --> vfold_cv(repeats=3)
    +-- Need simple split? --> initial_split()
```

## Best Practices

### 1. Never Use Random Splits for Time Series

```python
import numpy as np
import pandas as pd
from py_rsample import initial_split, initial_time_split

n = 40
time_series_data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "y": np.arange(n, dtype=float),
    }
)
random_split = initial_split(time_series_data, prop=0.8)
chrono_split = initial_time_split(time_series_data, prop=0.8)
print(len(random_split.training()), len(chrono_split.training()))
```

### 2. Use Enough Folds

**Rule of thumb:** v=10 for most datasets, v=5 for very large datasets.

### 3. Match Assessment Period to Forecast Horizon

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_cv

n = 40
data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "y": np.arange(n, dtype=float),
    }
)
folds = time_series_cv(
    data,
    date_column="date",
    initial=20,
    assess=4,
    skip=2,
    slice_limit=3,
)
print(len(list(folds)))
```

### 4. Don't Overfit to CV Results

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import initial_split, vfold_cv
from py_tune import finalize_workflow, tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
n = 40
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + 0.5 * data["x2"] + rng.normal(scale=0.2, size=n)
split = initial_split(data, prop=0.75)
train = split.training()
test = split.testing()
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=tune()))
tune_results = tune_grid(
    wf,
    resamples=vfold_cv(train, v=3),
    grid=pd.DataFrame({"penalty": [0.01, 0.1]}),
    metrics=metric_set(rmse),
)
best_params = tune_results.select_best("rmse")
final_wf = finalize_workflow(wf, best_params)
final_fit = final_wf.fit(train)
evaluated = final_fit.evaluate(test, inplace=True)
print(best_params, type(evaluated).__name__)
```

## Common Pitfalls

### Pitfall 1: Using Standard CV for Time Series

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_cv, vfold_cv

n = 40
time_series_data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "y": np.arange(n, dtype=float),
    }
)
shuffled = vfold_cv(time_series_data, v=5)
ordered = time_series_cv(
    time_series_data,
    date_column="date",
    initial=18,
    assess=4,
    slice_limit=3,
)
print(len(list(shuffled)), len(list(ordered)))
```

### Pitfall 2: Ignoring Data Leakage

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
n = 40
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + rng.normal(scale=0.2, size=n)

# Scaling with the full-sample mean uses rows that later land in the test fold.
data_normalized = data.copy()
data_normalized["x1"] = (data["x1"] - data["x1"].mean()) / data["x1"].std()
leaky_folds = vfold_cv(data_normalized, v=3)

rec = recipe("y ~ .", data).step_normalize(["x1", "x2"])
wf = workflow().add_recipe(rec).add_model(linear_reg())
results = fit_resamples(wf, vfold_cv(data, v=3), metrics=metric_set(rmse))
print(len(list(leaky_folds)), results.collect_metrics().shape)
```

### Pitfall 3: Reporting CV Performance as Final

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import initial_split, vfold_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
n = 40
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + 0.4 * data["x2"] + rng.normal(scale=0.15, size=n)
split = initial_split(data, prop=0.75)
train = split.training()
test = split.testing()
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
metrics = metric_set(rmse)
cv_results = fit_resamples(wf, vfold_cv(train, v=3), metrics)
final_fit = wf.fit(train)
evaluated = final_fit.evaluate(test, inplace=True)
_, _, stats = evaluated.extract_outputs()
test_rmse = stats[(stats["split"] == "test") & (stats["metric"] == "rmse")]["value"]
print(cv_results.collect_metrics().shape, float(test_rmse.iloc[0]))
```

## Code References

- Train/test splits: `py_rsample/initial_split.py`
- Time series CV: `py_rsample/time_series_cv.py`
- V-fold CV: `py_rsample/vfold_cv.py`
- Split classes: `py_rsample/split.py`
- Group-aware CV: `time_series_nested_cv()`, `time_series_global_cv()`

## See Also

- [quickstart](quickstart.md) - Basic CV examples
- [tuning](tuning.md) - Using CV for hyperparameter tuning
- [workflows](workflows.md) - Workflow pipelines
- [time series](time_series.md) - Time series forecasting strategies
