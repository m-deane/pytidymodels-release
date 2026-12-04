# Recipe Guide

Recipes are the preprocessing layer in py-tidymodels. A recipe is a specification: it records a sequence of steps, learns parameters from training data with `prep`, and applies those parameters to any later frame with `bake`.

`Recipe` exposes 183 `step_*` methods: imputation, scaling, encoding, feature engineering, unsupervised filters, supervised filters, feature selection, regime detection, time series, and financial indicators.

*[Figure not in source tree: recipe_pipeline.png]*

## What Are Recipes?

A recipe:

* Defines a sequence of preprocessing steps
* Learns parameters from training data (`prep`)
* Applies those parameters to new data (`bake`)
* Keeps test rows out of the statistics it learns
* Can be saved and reused on a later frame

## The prep/bake Pattern

### Basic Workflow

```python
import pandas as pd
from py_recipes import recipe

train_data = pd.DataFrame(
    {
        "x1": [1.0, 2.0, 3.0, 4.0],
        "x2": [4.0, 3.0, 2.0, 1.0],
        "category": ["a", "b", "a", "b"],
    }
)
test_data = pd.DataFrame(
    {
        "x1": [5.0, 6.0],
        "x2": [0.0, 1.0],
        "category": ["a", "b"],
    }
)

rec = recipe().step_normalize(["x1", "x2"]).step_dummy(["category"])
rec_prepped = rec.prep(train_data)
train_processed = rec_prepped.bake(train_data)
test_processed = rec_prepped.bake(test_data)
print(train_processed.shape, test_processed.shape)
```

### Why Separate prep and bake?

`prep()` learns parameters from the training frame:

- Normalization: means and standard deviations
- Encoding: factor levels for categorical variables
- Imputation: median or mean values used to fill missing data
- PCA: components and loadings

`bake()` applies those parameters to any frame:

- Test rows are scaled with the training mean and standard deviation
- Test categories use the training factor levels
- Missing test values are filled with the training median
- Test rows are projected onto the training components

Test rows never enter the statistics the recipe stores.

## Recipe Steps by Category

### Imputation Steps

```python
from py_recipes import recipe

rec = (
    recipe()
    .step_impute_median(["numeric_col1", "numeric_col2"])
    .step_impute_mean(["other_numeric"])
    .step_impute_mode(["categorical_col"])
    .step_impute_knn(["complex_numeric"], neighbors=5)
)
print(len(rec.steps))
```

### Normalization Steps

```python
from py_recipes import recipe

rec = (
    recipe()
    .step_normalize()
    .step_range()
    .step_center()
    .step_scale()
)
print([type(step).__name__ for step in rec.steps])
```

`step_normalize` standardizes, `step_range` rescales to a minimum and maximum, `step_center` subtracts the mean, and `step_scale` divides by the standard deviation. With no column list, each step uses its numeric default.

### Encoding Steps

`step_dummy` requires `columns`. `step_target_encode` requires `columns` and `outcome`. Recipe has no `step_ordinal`; `step_integer` encodes categories as integers. Likelihood encodings are documented in [Chapter 98](../../chapters/98-likelihood-encodings-and-embeddings.md).

```python
from py_recipes import recipe
from py_recipes.selectors import all_nominal

rec = (
    recipe()
    .step_dummy(all_nominal())
    .step_target_encode(["category"], outcome="y")
    .step_integer(["size"])
)
print(len(rec.steps))
```

### Feature Engineering Steps

`step_ns` takes one column name, not a list. `step_poly` takes a list.

```python
from py_recipes import recipe

rec = (
    recipe()
    .step_poly(["x1"], degree=3)
    .step_interact([("x1", "x2")])
    .step_ns("age", df=4)
    .step_log(["price", "income"])
    .step_pca(["var1", "var2", "var3"], num_comp=2)
)
print(len(rec.steps))
```

### Filtering Steps

These three filters do not take an outcome. `step_corr` drops one column from each highly correlated pair. `step_nzv` drops near-zero variance. `step_filter_missing` drops columns whose missing share exceeds the threshold.

```python
from py_recipes import recipe

rec = (
    recipe()
    .step_corr(threshold=0.9)
    .step_nzv()
    .step_filter_missing(threshold=0.5)
)
print(len(rec.steps))
```

### Feature Selection Steps

Supervised selection steps require an `outcome`. `step_select_shap` and `step_select_permutation` also require a `model`. Recipe has no `step_select_rf_importance` or `step_select_mutual_info`; the supervised filters with those jobs are `step_filter_rf_importance` and `step_filter_mutual_info`.

`step_select_genetic_algorithm` requires `outcome` and a parsnip `model`. Multi-objective search is `use_nsga2=True` with `nsga2_objectives` drawn from `"performance"`, `"sparsity"`, and `"cost"`.

`step_select_ensemble` requires `outcome`. Combine methods with `aggregation` (`"voting"` is the default). The method names are `lasso`, `ridge`, `elastic_net`, `rf_importance`, `mutual_info`, `correlation`, `anova`, and `variance`.

The calls below build the specification. They do not `prep`, so they do not fit the selection models.

```python
from py_parsnip import linear_reg
from py_recipes import recipe

model = linear_reg()

rec = (
    recipe()
    .step_select_shap(outcome="y", model=model, top_n=10)
    .step_select_permutation(outcome="y", model=model, top_n=10)
    .step_filter_rf_importance(outcome="y", top_n=10)
    .step_filter_mutual_info(outcome="y", top_n=10)
)
print("supervised", len(rec.steps))

rec = (
    recipe()
    .step_select_pcmci(outcome="y", tau_max=3, top_n=10)
    .step_select_varlingam(outcome="y", lags=2, top_n=10)
)
print("causal", len(rec.steps))

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=model,
    top_n=10,
    population_size=20,
    generations=10,
)
print("genetic", type(rec.steps[0]).__name__)

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=model,
    population_size=20,
    generations=10,
    use_nsga2=True,
    nsga2_objectives=["performance", "sparsity"],
)
print("nsga2", rec.steps[0].use_nsga2, rec.steps[0].nsga2_objectives)

rec = recipe().step_select_ensemble(
    outcome="y",
    methods=["lasso", "rf_importance", "mutual_info"],
    top_n=10,
    aggregation="voting",
)
print("ensemble", rec.steps[0].aggregation)
```

### Additional Encoding Steps

```python
from py_recipes import recipe

rec = recipe().step_indicate_na(["price", "income"])
rec = recipe().step_integer(["color", "brand"])
rec = recipe().step_novel(["product_id"])
rec = recipe().step_quantile_encode(
    outcome="price",
    columns=["brand", "city"],
    quantile=0.5,
    smoothing=5.0,
)
rec = recipe().step_woe(columns=["segment"], outcome="churn")
print(type(rec.steps[-1]).__name__)
```

### Additional Feature Engineering

```python
from py_recipes import recipe

rec = recipe().step_best_normalize(["price", "income"])
rec = recipe().step_math_features(
    columns=["q1_sales", "q2_sales", "q3_sales"],
    functions=["sum", "mean", "range"],
)
rec = recipe().step_relative_features(
    columns=["store_a", "store_b"],
    reference="national_avg",
    functions=["ratio", "pct_diff"],
)
rec = recipe().step_breakpoint_dummies(["gdp"], penalty=5.0)
rec = recipe().step_optimal_bin(
    outcome="target",
    columns=["age", "income"],
    monotonic_trend="auto",
)
print(len(rec.steps))
```

### Additional Dimensionality Reduction

`step_vmd` takes the number of modes as `K`. `step_fpca` names the lag columns produced by `step_lag`.

```python
from py_recipes import recipe

rec = recipe().step_scaled_pca(outcome="target", n_components=5)

lag_columns = [f"sales_lag_{i}" for i in range(1, 5)]
rec = recipe().step_lag(["sales"], lags=[1, 2, 3, 4]).step_fpca(
    columns=lag_columns,
    n_components=2,
)
rec = recipe().step_sir(outcome="target", n_directions=3)
rec = recipe().step_vmd(["price"], K=4)
print(type(rec.steps[-1]).__name__, rec.steps[-1].K)
```

### Advanced Feature Selection

Each of these steps requires `outcome`. The SHAP-RFE, PowerSHAP, and sparse-group calls record the step; `prep` is what imports and runs the optional backends.

```python
from py_recipes import recipe

rec = recipe().step_vif(threshold=10.0, outcome="target")
rec = recipe().step_pvalue(outcome="target", threshold=0.05)
rec = recipe().step_vip(outcome="target", threshold=1.0)
rec = recipe().step_boruta(outcome="target", max_iter=20)
rec = recipe().step_rfe(outcome="target", n_features=10)
rec = recipe().step_mrmr(outcome="target", n_features=10)
rec = recipe().step_select_shaprfecv(outcome="target", n_features_to_select=10, cv=3)
rec = recipe().step_select_powershap(outcome="target", iterations=5, power_alpha=0.01)
rec = recipe().step_select_sgl(
    outcome="target",
    groups={"x1": 1, "x2": 1, "x3": 2, "x4": 2},
    alpha=0.05,
    l1_ratio=0.5,
)
rec = recipe().step_select_screening(
    outcome="target",
    screening_method="mutual_info",
    screening_top_n=20,
    refined_method="lasso",
    refined_top_n=5,
)
rec = recipe().step_select_monotonic(outcome="target", threshold=0.3)
print(type(rec.steps[-1]).__name__)
```

### Causal Selection

```python
from py_recipes import recipe

rec = recipe().step_select_granger(outcome="gdp", max_lag=4, alpha=0.05)
rec = recipe().step_select_pcmci(outcome="target", tau_max=3, top_n=10)
rec = recipe().step_select_varlingam(outcome="target", lags=2, top_n=10)
print([type(step).__name__ for step in (rec.steps[-1],)])
print(rec.steps[-1].lags)
```

### Regime Detection

`step_detect_regime` selects the ruptures cost with `model` (default `"l2"`). It has no `method` argument. `n_bkps` is the fixed break count; leave it unset to use `penalty`.

```python
from py_recipes import recipe

rec = recipe().step_detect_regime(columns=["sales"], model="l2", penalty=3.0)
print(rec.steps[0].model, rec.steps[0].penalty)
```

### Financial Indicators

These steps record OHLC column names. They are not fitted here.

```python
from py_recipes import recipe

rec = recipe().step_oscillators(
    date_col="date",
    close_col="close",
    rsi_periods=[14, 28],
    macd=True,
)
rec = recipe().step_volatility(
    date_col="date",
    close_col="close",
    bbands=True,
)
rec = recipe().step_trend(
    date_col="date",
    close_col="close",
    high_col="high",
    low_col="low",
)
rec = recipe().step_risk(
    date_col="date",
    close_col="close",
    drawdown=True,
    hurst=True,
    hurst_window=20,
)
print(len(rec.steps))
```

### Time Series Steps

Date steps take the date column as a string: `step_timeseries_signature`, `step_fourier`, and `step_holiday`. `step_rolling` uses `stats`. `step_expanding` and `step_ewm` use `statistics`.

```python
from py_recipes import recipe

rec = (
    recipe()
    .step_lag(["sales"], lags=[1, 7, 14, 28])
    .step_lead(["price"], leads=[1, 3])
    .step_diff(["sales"], lag=1)
    .step_pct_change(["sales"])
    .step_timeseries_signature("date")
    .step_fourier("date", period=52, K=2)
    .step_holiday("date", country="US")
    .step_rolling(["sales"], window=7, stats=["mean", "std"])
    .step_expanding(["sales"], statistics=["mean"])
    .step_ewm(["sales"], statistics=["mean"], span=7)
    .step_stationary(["gdp"], test="adf")
    .step_deseasonalize(["sales"], period=52)
    .step_naomit()
)
print(len(rec.steps))
```

`step_rolling` defaults to `closed="left"`, so the current row is outside the window. `step_expanding` defaults to `exclude_current=True`. A feature at time t is built from rows before t.

## Filter scores

Score tables are not recipe steps. [Chapter 86](../../chapters/86-filter-scores-and-supervised-step-safety.md) is the full treatment of supervised-step safety. The helpers below live on `py_recipes`:

* `bind_scores(scores, names=None)` joins tidy frames (columns `variable`, `score`, `direction`) into one predictor-by-score table
* `fill_safe_values(scores, directions=None)` replaces missing and infinite scores with a finite value on the safe side of that score's direction
* `rank_best_score(scores, directions=None, ties="min", fill_safe=True)` ranks each score in its own direction and averages the ranks

`imp_rf_conditional` is the registered filter-score name for conditional permutation importance. It is not a `Recipe` method. The function is `score_imp_rf_conditional` in `py_recipes.filter_scores`. The example uses two small tidy frames so it does not fit a forest.

```python
import pandas as pd
from py_recipes import bind_scores, fill_safe_values, rank_best_score
from py_recipes.filter_scores import get_filter_score

entry = get_filter_score("imp_rf_conditional")
print(entry.name, entry.fn.__name__, entry.direction)

pearson = pd.DataFrame(
    {
        "variable": ["x1", "x2", "x3"],
        "score": [0.8, 0.1, float("nan")],
        "direction": ["maximize", "maximize", "maximize"],
    }
)
anova = pd.DataFrame(
    {
        "variable": ["x1", "x2", "x3"],
        "score": [0.01, 0.4, float("inf")],
        "direction": ["minimize", "minimize", "minimize"],
    }
)
wide = bind_scores({"cor_pearson": pearson, "aov_pval": anova})
filled = fill_safe_values(wide)
ranked = rank_best_score(wide, ties="min", fill_safe=True)
print(filled.round(4).to_string())
print(ranked.to_string(index=False))
```

## Complete Example

### A short pipeline

The fit uses `linear_reg` on 30 rows. The same `add_model` slot accepts another spec; this page does not fit a tree.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.selectors import all_nominal, all_numeric_predictors
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 30
frame = pd.DataFrame(
    {
        "y": rng.normal(size=n),
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "price": np.abs(rng.normal(size=n)) + 1,
        "income": np.abs(rng.normal(size=n)) + 1,
        "age": rng.integers(18, 70, size=n),
        "category": rng.choice(["a", "b", "c"], size=n),
    }
)
train_data = frame.iloc[:20].copy()
test_data = frame.iloc[20:].copy()

rec = (
    recipe("y ~ .", train_data)
    .step_impute_median(all_numeric_predictors())
    .step_impute_mode(all_nominal())
    .step_log(["price", "income"])
    .step_poly(["age"], degree=2)
    .step_interact([("price", "income")])
    .step_normalize(all_numeric_predictors())
    .step_dummy(all_nominal())
    .step_select_corr("y", threshold=0.9, method="multicollinearity")
    .step_nzv()
)
rec_prepped = rec.prep(train_data)
train_processed = rec_prepped.bake(train_data)
test_processed = rec_prepped.bake(test_data)

wf = workflow().add_formula("y ~ .").add_model(linear_reg())
fit = wf.fit(train_processed).evaluate(test_processed, inplace=True)
print(train_processed.shape, test_processed.shape, type(fit).__name__)
```

### Time Series Example

`step_mutate` takes one dictionary of callables. Each callable receives the whole frame.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(1)
n = 40
frame = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "sales": np.abs(rng.normal(loc=10, size=n)) + 1,
        "price": np.abs(rng.normal(loc=5, size=n)) + 1,
    }
)
train_ts = frame.iloc[:32].copy()
test_ts = frame.iloc[32:].copy()

rec = (
    recipe()
    .step_lag(["sales", "price"], lags=[1, 7])
    .step_mutate(
        {
            "sales_ma7": lambda df: df["sales"].rolling(7).mean(),
            "sales_ma28": lambda df: df["sales"].rolling(28).mean(),
        }
    )
    .step_timeseries_signature("date")
    .step_diff(["sales"], lag=1)
    .step_impute_median()
    .step_normalize()
)
rec_prepped = rec.prep(train_ts)
train_processed = rec_prepped.bake(train_ts)
test_processed = rec_prepped.bake(test_ts)
print(train_processed.shape, test_processed.shape)
```

## Selectors

### Built-in Selectors

`py_recipes.selectors` provides `has_role`, `all_nominal`, `all_numeric`, and `all_numeric_predictors`. It has no `has_type`.

```python
from py_recipes import recipe
from py_recipes.selectors import (
    all_nominal,
    all_numeric,
    all_numeric_predictors,
    all_outcomes,
    all_predictors,
    has_role,
)

print(
    [
        all_numeric.__name__,
        all_nominal.__name__,
        all_predictors.__name__,
        all_outcomes.__name__,
        all_numeric_predictors.__name__,
        has_role.__name__,
    ]
)
rec = recipe().step_normalize(all_numeric()).step_dummy(all_nominal()).step_center(has_role("predictor"))
print(len(rec.steps))
```

`all_numeric_predictors()` leaves the outcome column alone when the recipe was built with a formula.

```python
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors

rec = recipe("y ~ x1 + x2 + x3").step_normalize(all_numeric_predictors())
print(rec.formula, len(rec.steps))
```

### Custom Selection

```python
from py_recipes import recipe
from py_recipes.selectors import ends_with, starts_with

rec = recipe().step_normalize(["x1", "x2", "x3"])
rec = recipe().step_log(starts_with("price_"))
rec = recipe().step_center(ends_with("_amount"))
print(len(rec.steps))
```

## Best Practices

### Order of Operations

1. Impute missing values
2. Create features (log, polynomial, interactions)
3. Normalize numeric features
4. Encode categoricals
5. Filter weak or redundant features

```python
from py_recipes import recipe

rec = (
    recipe()
    .step_impute_median()
    .step_log(["price"])
    .step_normalize()
    .step_dummy(["category"])
    .step_corr(threshold=0.9)
)
print(len(rec.steps))
```

### Avoid Data Leakage

Prep on the training rows. The second prep below runs, and it is the leak: the test rows help choose the means and standard deviations.

```python
import pandas as pd
from py_recipes import recipe

train_data = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0]})
test_data = pd.DataFrame({"x1": [8.0, 9.0]})
all_data = pd.concat([train_data, test_data], ignore_index=True)
rec = recipe().step_normalize(["x1"])

rec_prepped = rec.prep(train_data)
train_baked = rec_prepped.bake(train_data)
test_baked = rec_prepped.bake(test_data)
print(train_baked["x1"].mean(), test_baked["x1"].iloc[0])

leaked = recipe().step_normalize(["x1"]).prep(all_data)
print(leaked.bake(test_data)["x1"].iloc[0])
```

### Reuse Prepped Recipes

```python
import pickle
import tempfile
from pathlib import Path

import pandas as pd
from py_recipes import recipe

train_data = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0]})
new_data = pd.DataFrame({"x1": [5.0, 6.0]})
rec_prepped = recipe().step_normalize(["x1"]).prep(train_data)

directory = Path(tempfile.mkdtemp(prefix="ptm-recipe-"))
path = directory / "recipe.pkl"
with path.open("wb") as handle:
    pickle.dump(rec_prepped, handle)
with path.open("rb") as handle:
    rec_loaded = pickle.load(handle)
print(rec_loaded.bake(new_data)["x1"].tolist())
```

## Common Patterns

### Handling Missing Data

`step_mutate` takes a dictionary of callables. Recipe has no `step_filter`.

```python
from py_recipes import recipe

rec = recipe().step_impute_median()
rec = recipe().step_mutate({"price_missing": lambda df: df["price"].isna()}).step_impute_median(["price"])
rec = recipe().step_impute_knn(["numeric_col"], neighbors=5).step_impute_bag(["complex_col"])
print(len(rec.steps))
```

### Dealing with Skewness

`step_log`, `step_boxcox`, and `step_yeojohnson` default to `inplace=False` and append `_log`, `_boxcox`, or `_yeojohnson`. There is no `step_BoxCox` or `step_YeoJohnson`.

```python
import pandas as pd
from py_recipes import recipe

data = pd.DataFrame({"price": [1.0, 2.0, 4.0, 8.0], "income": [2.0, 3.0, 5.0, 9.0]})
logged = recipe().step_log(["price", "income"]).prep(data).bake(data)
boxed = recipe().step_boxcox(["price"]).prep(data).bake(data)
yeo = recipe().step_yeojohnson(["price"]).prep(data).bake(data)
print(logged.columns.tolist())
print(boxed.columns.tolist())
print(yeo.columns.tolist())
```

### Reducing Dimensionality

```python
from py_recipes import recipe
from py_recipes.selectors import all_numeric

rec = recipe().step_normalize().step_pca(all_numeric(), num_comp=10)
rec = recipe().step_select_corr("y", threshold=0.9, method="multicollinearity")
print(type(rec.steps[0]).__name__)
```

`step_select_corr` requires `outcome`. `method="multicollinearity"` drops the predictor in a correlated pair that is less related to that outcome. `step_corr` is the unsupervised alternative and does not take an outcome.

### Rare Categories

Recipe has no `step_filter`. `step_other` pools levels whose frequency is below `threshold`.

```python
from py_recipes import recipe

rec = recipe().step_other(["category"], threshold=0.05)
print(rec.steps[0].threshold)
```

## Next Steps

* [Recipe API](../api/recipes.md)
* [Workflows](workflows.md)
* [Time series](time_series.md)
* [Basic regression](../examples/basic_regression.md)
* [Chapter 86: Filter scores and supervised-step safety](../../chapters/86-filter-scores-and-supervised-step-safety.md)
* [Chapter 98: Likelihood encodings, sparse PCA and UMAP](../../chapters/98-likelihood-encodings-and-embeddings.md)
* [Chapter 99: Building an optimisation step by step with opt_spec](../../chapters/99-the-opt-spec-verb-api.md)
* [Chapter 100: Simulating trades from a signal panel](../../chapters/100-simulating-trades-from-signals.md)
* [Chapter 101: Calibrators, the Diebold-Mariano test and metrics you cannot rank by](../../chapters/101-calibrators-forecast-comparison-and-unrankable-metrics.md)
* [Chapter 102: Nested tuning with the genetic, racing and annealing tuners](../../chapters/102-nested-tuning-with-every-tuner.md)
* [Chapter 103: One recursive forecaster for many series, and causal one-step volatility](../../chapters/103-multi-series-recursion-and-causal-volatility.md)
* [Chapter 104: Model cards, monitoring data and the overlap plot](../../chapters/104-model-cards-monitoring-data-and-overlap.md)
* [Chapter 105: What the skills can do, and when to use them](../../chapters/105-what-the-skills-can-do.md)
