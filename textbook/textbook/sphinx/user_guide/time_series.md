# Time Series Modeling

This guide covers time series forecasting with py-tidymodels, including specialized models, data preparation, and best practices.

Every example below builds its own monthly frame of at most 36 rows. Prophet, NeuralProphet, and PyMC are constructed and printed. They are not fit, because those extras are not installed here.

## Time Series Models

### Native Time Series Models

**ARIMA Models** (arima_reg):

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_reg

rng = np.random.default_rng(0)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 80 + np.arange(n) * 0.5 + rng.normal(0, 1, n),
})
train = data.iloc[:28]

manual = arima_reg(
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    seasonal_period=12,
)
manual_fit = manual.fit(train, "sales ~ date")
print(manual_fit.fit_data["order"])

auto = arima_reg(
    non_seasonal_ar=2,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    seasonal_period=12,
).set_engine("auto_arima")
auto_fit = auto.fit(train, "sales ~ date")
print(auto_fit.fit_data["order"])
```

**Prophet Models** (prophet_reg):

```python
from py_parsnip import prophet_reg

spec = prophet_reg(
    growth="linear",
    n_changepoints=10,
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10.0,
    seasonality_mode="additive",
)
print(spec)
```

**Exponential Smoothing** (exp_smoothing):

`error`, `trend`, and `season` are `"additive"`, `"multiplicative"`, or `None`. The string `"none"` is stored as `None`.

```python
import numpy as np
import pandas as pd
from py_parsnip import exp_smoothing

rng = np.random.default_rng(1)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 50 + np.arange(n) * 0.4 + 4 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 0.5, n),
})
spec = exp_smoothing(
    error="additive",
    trend="additive",
    season="additive",
    seasonal_period=12,
)
fit = spec.fit(data.iloc[:28], "sales ~ date")
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
print(
    exp_smoothing(
        error="multiplicative",
        trend="additive",
        season="multiplicative",
        seasonal_period=12,
    )
)
```

**STL Decomposition** (seasonal_reg):

The periods are `seasonal_period_1`, `seasonal_period_2`, and `seasonal_period_3`. There is no `seasonal_period` argument.

```python
import numpy as np
import pandas as pd
from py_parsnip import seasonal_reg

rng = np.random.default_rng(2)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 40 + 5 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 0.4, n),
})
spec = seasonal_reg(seasonal_period_1=12)
fit = spec.fit(data, "sales ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
```

**Recursive Forecasting** (recursive_reg):

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, recursive_reg

rng = np.random.default_rng(3)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 30 + np.arange(n) * 0.3 + rng.normal(0, 1, n),
})
spec = recursive_reg(base_model=linear_reg(), lags=[1, 2, 3])
fit = spec.fit(data.iloc[:28], "sales ~ date")
print(spec)
print(fit.extract_outputs()[0][["date", "actuals", "fitted"]].tail())
```

**NeuralProphet** (neural_prophet_reg):

```python
from py_parsnip import neural_prophet_reg

spec = neural_prophet_reg(
    growth="linear",
    n_changepoints=5,
    n_lags=3,
    learning_rate=0.01,
    epochs=5,
)
print(spec)
```

**TBATS** (tbats_reg):

```python
import numpy as np
import pandas as pd
from py_parsnip import tbats_reg

rng = np.random.default_rng(4)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 20 + np.arange(n) * 0.2 + rng.normal(0, 1, n),
})
spec = tbats_reg(seasonal_period=[12], use_arma_errors=False)
fit = spec.fit(data.iloc[:28], "sales ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
```

**Theta Method** (theta_reg):

```python
import numpy as np
import pandas as pd
from py_parsnip import theta_reg

rng = np.random.default_rng(5)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 25 + np.arange(n) * 0.3 + rng.normal(0, 0.5, n),
})
spec = theta_reg(seasonal_period=12, decomposition_type="additive")
fit = spec.fit(data.iloc[:28], "sales ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
```

**Croston's Method** (croston_reg):

```python
import numpy as np
import pandas as pd
from py_parsnip import croston_reg

rng = np.random.default_rng(6)
n = 36
demand = rng.integers(0, 5, n).astype(float)
demand[demand < 2] = 0
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": demand,
})
spec = croston_reg(method="classic")
fit = spec.fit(data, "sales ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
```

**Automatic Complex Exponential Smoothing** (auto_ces):

```python
import numpy as np
import pandas as pd
from py_parsnip import auto_ces

rng = np.random.default_rng(7)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 15 + np.arange(n) * 0.2 + rng.normal(0, 0.5, n),
})
spec = auto_ces(season_length=12, model="N")
fit = spec.fit(data, "sales ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
```

**Automatic Theta Method** (auto_theta):

```python
import numpy as np
import pandas as pd
from py_parsnip import auto_theta

rng = np.random.default_rng(8)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 18 + np.arange(n) * 0.25 + rng.normal(0, 0.5, n),
})
spec = auto_theta(season_length=12, decomposition_type="additive")
fit = spec.fit(data, "sales ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
```

**VARMAX** (varmax_reg):

```python
import numpy as np
import pandas as pd
from py_parsnip import varmax_reg

rng = np.random.default_rng(9)
n = 36
sales = 40 + np.arange(n) * 0.3 + rng.normal(0, 1, n)
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": sales,
    "traffic": sales * 0.5 + rng.normal(0, 1, n),
})
spec = varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0)
fit = spec.fit(data, "sales + traffic ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'").head())
```

### Hybrid Models

ARIMA plus a small boosted tree is fit below. Prophet plus boosting is only constructed, because it needs the prophet package.

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_boost, prophet_boost

rng = np.random.default_rng(10)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 60 + np.arange(n) * 0.4 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 6, n),
})
spec = arima_boost(
    non_seasonal_ar=1,
    non_seasonal_differences=1,
    trees=15,
    tree_depth=2,
)
fit = spec.fit(data.iloc[:28], "sales ~ date + price")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
print(prophet_boost(n_changepoints=8, trees=15, tree_depth=2))
```

## Data Preparation

### Date Column Handling

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_reg

rng = np.random.default_rng(11)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 40 + np.arange(n) * 0.2 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 4, n),
})
spec = arima_reg(non_seasonal_ar=1)
fit = spec.fit(data.iloc[:28], "sales ~ date + price")
print(fit.extract_outputs()[0][["date", "fitted"]].head())

spec = arima_reg(non_seasonal_ar=1).set_args(date_col="date")
fit = spec.fit(data.iloc[:28], "sales ~ price")
print(spec.date_col)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
```

Date requirements:

* The column is a pandas datetime
* The spacing is regular (here, month start)
* Gaps are filled before fitting

### Time Series Splits

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import initial_time_split, testing, time_series_cv, training

rng = np.random.default_rng(12)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 30 + np.arange(n) * 0.3 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 5, n),
})
split = initial_time_split(
    data,
    date_column="date",
    train_start="2020-01-01",
    train_end="2022-03-01",
    test_start="2022-04-01",
    test_end="2022-12-01",
)
train = training(split)
test = testing(split)
print(len(train), len(test))
fit = linear_reg().fit(train, "sales ~ price")
print(fit.evaluate(test).extract_outputs()[2].query("split == 'test' and metric == 'rmse'"))

folds = time_series_cv(
    data,
    date_column="date",
    initial="12 months",
    assess="3 months",
    skip="0 months",
    cumulative=False,
    slice_limit=2,
)
print(len(list(folds)))
```

## Feature Engineering for Time Series

### Data Leakage Prevention

`step_rolling` defaults to `closed="left"`, so the current row stays out of the window. `step_expanding` defaults to `exclude_current=True`.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(13)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 20 + np.arange(n, dtype=float),
    "price": rng.uniform(1, 5, n),
})
rec = (
    recipe()
    .step_rolling(["sales"], window=3, stats=["mean"], closed="left")
    .step_expanding(["sales"], statistics=["mean"], exclude_current=True)
    .step_rolling(["price"], window=3, stats=["mean"], closed="right")
    .step_expanding(["price"], statistics=["mean"], exclude_current=False)
)
baked = rec.prep(data).bake(data)
print(baked.filter(like="sales").head())
```

### Lagged Features

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": np.arange(n, dtype=float) + 10,
})
rec = recipe().step_lag(["sales"], lags=[1, 3, 6]).step_impute_median()
print(rec.prep(data).bake(data).filter(like="sales").head())
```

### Rolling Statistics

`step_mutate` takes one dict of column name to callable. It does not take `sales_ma7=` as a keyword.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

n = 36
data = pd.DataFrame({
    "sales": np.arange(n, dtype=float) + 5,
    "price": np.linspace(1, 4, n),
})
rolling = (
    recipe()
    .step_rolling(["sales"], window=3, stats=["mean"], closed="left")
    .step_rolling(["sales"], window=6, stats=["mean"], closed="left")
    .step_rolling(["sales"], window=3, stats=["std"], closed="left")
    .step_impute_median()
)
print(rolling.prep(data).bake(data).filter(like="rolling").head())

mutated = recipe().step_mutate({
    "sales_ma3": lambda frame: frame["sales"].rolling(3, min_periods=1).mean(),
    "sales_ma6": lambda frame: frame["sales"].rolling(6, min_periods=1).mean(),
    "sales_std3": lambda frame: frame["sales"].rolling(3, min_periods=1).std(),
}).step_impute_median()
print(mutated.prep(data).bake(data)[["sales_ma3", "sales_ma6", "sales_std3"]].head())
```

### Time Features

`step_timeseries_signature` takes the date column as a string. Month and day of week come back as numbers named `month` and `day_of_week`.

```python
import pandas as pd
from py_recipes import recipe

data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=24, freq="MS"),
    "sales": range(24),
})
signed = (
    recipe()
    .step_timeseries_signature("date", features=["month", "day_of_week"])
    .prep(data)
    .bake(data)
)
signed["month"] = signed["month"].astype("category")
signed["day_of_week"] = signed["day_of_week"].astype("category")
encoded = recipe().step_dummy(["month", "day_of_week"]).prep(signed).bake(signed)
print([col for col in encoded.columns if col.startswith("month") or col.startswith("day")])
```

### Differencing

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

n = 36
data = pd.DataFrame({
    "sales": np.arange(n, dtype=float) + 10,
    "price": np.linspace(2, 5, n),
})
rec = (
    recipe()
    .step_diff(["sales"], lag=1)
    .step_diff(["sales"], lag=12)
    .step_impute_median()
)
print(rec.prep(data).bake(data).filter(like="diff").head())
```

## Complete Examples

### Prophet Forecasting

```python
import numpy as np
import pandas as pd
from py_parsnip import prophet_reg
from py_rsample import initial_time_split, testing, training

rng = np.random.default_rng(14)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 90 + np.arange(n) * 0.4 + rng.normal(0, 1, n),
    "promotion": rng.integers(0, 2, n),
    "price": rng.uniform(2, 8, n),
})
split = initial_time_split(
    data,
    date_column="date",
    train_start="2020-01-01",
    train_end="2022-03-01",
    test_start="2022-04-01",
    test_end="2022-12-01",
)
print(len(training(split)), len(testing(split)))
spec = prophet_reg(
    n_changepoints=8,
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10.0,
    seasonality_mode="additive",
)
print(spec)
```

### ARIMA with Auto Selection

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_reg

rng = np.random.default_rng(15)
n = 36
train = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 50 + np.arange(n) * 0.3 + rng.normal(0, 1, n),
})
spec = arima_reg(
    non_seasonal_ar=2,
    non_seasonal_differences=1,
    non_seasonal_ma=1,
    seasonal_ar=1,
    seasonal_ma=0,
    seasonal_period=12,
).set_engine("auto_arima")
fit = spec.fit(train, "sales ~ date")
print("Selected ARIMA order:", fit.fit_data["order"])
```

### Recursive ML Forecasting

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree, recursive_reg
from py_recipes import recipe

rng = np.random.default_rng(16)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 35 + np.arange(n) * 0.4 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 5, n),
})
train = data.iloc[:28].copy()
test = data.iloc[28:].copy()
rec = (
    recipe()
    .step_lag(["sales"], lags=[1, 2, 3])
    .step_timeseries_signature("date", features=["month"])
    .step_normalize()
    .step_impute_median()
)
prepped = rec.prep(train)
train_proc = prepped.bake(train)
test_proc = prepped.bake(test)
spec = recursive_reg(
    base_model=boost_tree(trees=15, tree_depth=2, learn_rate=0.1),
    lags=[1, 2, 3],
)
fit = spec.fit(train_proc, "sales ~ .")
fit = fit.evaluate(test_proc)
outputs, _, stats = fit.extract_outputs()
print(outputs[["actuals", "fitted"]].tail())
print(stats.query("metric == 'rmse'"))
```

### Using ML Models for Time Series Regression

Machine learning models fit a supervised regression on lagged and calendar features. ARIMA and exponential smoothing are the better default when the series is univariate and the forecast has to carry a seasonal structure on its own.

#### Random Forest Example

```python
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_rsample import initial_time_split, testing, training
from py_visualize import plot_forecast
from py_workflows import workflow

rng = np.random.default_rng(17)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 40 + np.arange(n) * 0.5 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 8, n),
    "promotion": rng.integers(0, 2, n),
    "temperature": rng.normal(15, 3, n),
})
split = initial_time_split(
    data,
    date_column="date",
    train_end="2022-04-01",
    test_start="2022-05-01",
)
train = training(split)
test = testing(split)
spec_rf = rand_forest(trees=20, mtry=2, min_n=2).set_mode("regression")
wf = (
    workflow()
    .add_formula("sales ~ price + promotion + temperature")
    .add_model(spec_rf)
)
fit_rf = wf.fit(train).evaluate(test, inplace=True)
outputs_rf, coefs_rf, stats_rf = fit_rf.extract_outputs()
print(outputs_rf[["date", "actuals", "fitted", "residuals", "split"]].head())
test_outputs = outputs_rf[outputs_rf["split"] == "test"]
print(test_outputs[["date", "actuals", "fitted"]].head())
fig = plot_forecast(fit_rf, title="Random forest forecast", prediction_intervals=False)
print(type(fig).__name__)
```

#### Gradient Boosting Example (XGBoost/LightGBM/CatBoost)

`boost_tree` has no `mode` argument. The engine is the `engine` argument or `set_engine`.

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree

rng = np.random.default_rng(18)
n = 36
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 40 + np.arange(n) * 0.4 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 8, n),
    "promotion": rng.integers(0, 2, n),
    "temperature": rng.normal(15, 3, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
formula = "sales ~ price + promotion + temperature"

spec_xgb = boost_tree(trees=20, tree_depth=2, learn_rate=0.1, min_n=2, engine="xgboost")
fit_xgb = spec_xgb.fit(train, formula).evaluate(test)
outputs_xgb, coefs_xgb, stats_xgb = fit_xgb.extract_outputs()
print(stats_xgb.query("split == 'test' and metric == 'rmse'"))

spec_lgbm = boost_tree(trees=20, tree_depth=2, learn_rate=0.1).set_engine("lightgbm")
fit_lgbm = spec_lgbm.fit(train, formula).evaluate(test)
outputs_lgbm, coefs_lgbm, stats_lgbm = fit_lgbm.extract_outputs()
print(stats_lgbm.query("split == 'test' and metric == 'rmse'"))

spec_cat = boost_tree(trees=20, tree_depth=2, learn_rate=0.1).set_engine("catboost")
fit_cat = spec_cat.fit(train, formula).evaluate(test)
outputs_cat, coefs_cat, stats_cat = fit_cat.extract_outputs()
print(stats_cat.query("split == 'test' and metric == 'rmse'"))
```

#### Support Vector Machines Example

```python
import numpy as np
import pandas as pd
from py_parsnip import svm_rbf

rng = np.random.default_rng(19)
n = 36
frame = pd.DataFrame({
    "sales": 40 + np.arange(n) * 0.3 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 8, n),
    "promotion": rng.integers(0, 2, n),
    "temperature": rng.normal(15, 3, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
spec_svm = svm_rbf(cost=1.0, rbf_sigma=0.1).set_mode("regression")
fit_svm = spec_svm.fit(train, "sales ~ price + promotion + temperature").evaluate(test)
outputs_svm, coefs_svm, stats_svm = fit_svm.extract_outputs()
rmse_row = stats_svm[(stats_svm["split"] == "test") & (stats_svm["metric"] == "rmse")]
print(float(rmse_row["value"].iloc[0]))
```

#### k-Nearest Neighbors Example

```python
import numpy as np
import pandas as pd
from py_parsnip import nearest_neighbor

rng = np.random.default_rng(20)
n = 36
frame = pd.DataFrame({
    "sales": 40 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 8, n),
    "promotion": rng.integers(0, 2, n),
    "temperature": rng.normal(15, 3, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
spec_knn = nearest_neighbor(neighbors=5, weight_func="distance").set_mode("regression")
fit_knn = spec_knn.fit(train, "sales ~ price + promotion + temperature").evaluate(test)
outputs_knn, coefs_knn, stats_knn = fit_knn.extract_outputs()
print(stats_knn.query("split == 'test' and metric == 'rmse'"))
```

#### Neural Network (MLP) Example

```python
import numpy as np
import pandas as pd
from py_parsnip import mlp

rng = np.random.default_rng(21)
n = 36
frame = pd.DataFrame({
    "sales": 40 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 8, n),
    "promotion": rng.integers(0, 2, n),
    "temperature": rng.normal(15, 3, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
spec_mlp = mlp(hidden_units=8, epochs=30, learn_rate=0.01).set_mode("regression")
fit_mlp = spec_mlp.fit(train, "sales ~ price + promotion + temperature").evaluate(test)
outputs_mlp, coefs_mlp, stats_mlp = fit_mlp.extract_outputs()
print(stats_mlp.query("split == 'test' and metric == 'rmse'"))
```

#### Feature Engineering for ML Time Series Models

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(22)
n = 36
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 50 + np.arange(n) * 0.4 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 8, n),
    "promotion": rng.integers(0, 2, n),
})
train = frame.iloc[:28].copy()
test = frame.iloc[28:].copy()
rec = (
    recipe("sales ~ .", train)
    .step_lag(["sales"], lags=[1, 2, 3])
    .step_rolling(["sales"], window=3, stats=["mean"], closed="left")
    .step_mutate({"sales_std3": lambda frame: frame["sales"].rolling(3, min_periods=1).std()})
    .step_timeseries_signature("date", features=["month", "quarter"])
    .step_diff(["price"], lag=1)
    .step_impute_median()
    .step_normalize()
    .step_select_corr("sales", threshold=0.95, method="multicollinearity")
)
fit = (
    workflow()
    .add_recipe(rec)
    .add_model(boost_tree(trees=15, tree_depth=2, learn_rate=0.1))
    .fit(train)
    .evaluate(test, inplace=True)
)
outputs, coefs, stats = fit.extract_outputs()
print(outputs.loc[outputs["split"] == "test", ["date", "actuals", "fitted"]].head())
```

#### Understanding the Three-DataFrame Output

`extract_outputs()` returns observation rows, a coefficient table, and one metric per row.

**1. outputs** - one row per observation:

```python
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(23)
n = 36
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 30 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 5, n),
    "promotion": rng.integers(0, 2, n),
})
fit = rand_forest(trees=15, min_n=2).fit(frame.iloc[:28], "sales ~ price + promotion")
fit = fit.evaluate(frame.iloc[28:])
outputs_rf, coefs_rf, stats_rf = fit.extract_outputs()
print(outputs_rf[["date", "actuals", "fitted", "forecast", "residuals", "split"]].head())
```

**2. coefficients** - one row per term. Tree models store importance in `coefficient`.

```python
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(24)
n = 36
frame = pd.DataFrame({
    "sales": 30 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 5, n),
    "promotion": rng.integers(0, 2, n),
    "temperature": rng.normal(15, 2, n),
})
fit = rand_forest(trees=15, min_n=2).fit(frame, "sales ~ price + promotion + temperature")
coefs_rf = fit.extract_outputs()[1]
print(coefs_rf[["variable", "coefficient", "model"]].head())
```

**3. stats** - one row per metric and split:

```python
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(25)
n = 36
frame = pd.DataFrame({
    "sales": 30 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 5, n),
    "promotion": rng.integers(0, 2, n),
})
fit = rand_forest(trees=15, min_n=2).fit(frame.iloc[:28], "sales ~ price + promotion")
fit = fit.evaluate(frame.iloc[28:])
stats_rf = fit.extract_outputs()[2]
print(stats_rf.loc[
    (stats_rf["split"] == "test") & stats_rf["metric"].isin(["rmse", "mae", "r_squared"]),
    ["metric", "value", "split", "model"],
])
```

#### Comparing Multiple ML Models

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree, nearest_neighbor, rand_forest, svm_rbf
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, r_squared, rmse

rng = np.random.default_rng(26)
n = 36
frame = pd.DataFrame({
    "sales": 40 + np.arange(n) * 0.2 + rng.normal(0, 1, n),
    "price": rng.uniform(2, 8, n),
    "promotion": rng.integers(0, 2, n),
    "temperature": rng.normal(15, 3, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
formula = "sales ~ price + promotion + temperature"
models = [
    ("rf", rand_forest(trees=15, min_n=2).set_mode("regression")),
    ("xgb", boost_tree(trees=15, tree_depth=2, learn_rate=0.1)),
    ("svm", svm_rbf(cost=1.0).set_mode("regression")),
    ("knn", nearest_neighbor(neighbors=5).set_mode("regression")),
]
wf_set = WorkflowSet.from_workflows([
    (name, workflow().add_formula(formula).add_model(model))
    for name, model in models
])
results = wf_set.fit_resamples(
    resamples=vfold_cv(train, v=2),
    metrics=metric_set(rmse, mae, r_squared),
)
rankings = results.rank_results(metric="rmse", n=4)
print(rankings[["wflow_id", "rmse_mean"]])
best_wf = wf_set[rankings.iloc[0]["wflow_id"]]
best_fit = best_wf.fit(train).evaluate(test, inplace=True)
outputs, coefs, stats = best_fit.extract_outputs()
print(stats.query("split == 'test' and metric == 'rmse'"))
```

### Panel/Grouped Time Series

Each series is 16 months, under the default `min_group_size` of 30, so the call sets `min_group_size=8`. The model is ARIMA. A Prophet spec is printed and not fit.

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_reg, prophet_reg
from py_workflows import workflow

rng = np.random.default_rng(27)
n = 16
months = pd.date_range("2021-01-01", periods=n, freq="MS")
north = pd.DataFrame({
    "date": months,
    "sales": 30 + np.arange(n) * 0.3 + rng.normal(0, 0.5, n),
    "price": rng.uniform(2, 6, n),
    "store_id": "north",
})
south = north.copy()
south["store_id"] = "south"
south["sales"] = south["sales"] + 4
panel = pd.concat([north, south], ignore_index=True)
train = panel.iloc[:24]
test = panel.iloc[24:]

wf = workflow().add_formula("sales ~ date + price").add_model(arima_reg(non_seasonal_ar=1))
nested_fit = wf.fit_nested(train, group_col="store_id", n_jobs=1, min_group_size=8)
print(nested_fit.predict(test).head())
outputs, coefs, stats = nested_fit.extract_outputs()
print(outputs[["store_id", "actuals", "fitted"]].head())
print(prophet_reg(growth="linear", n_changepoints=5, seasonality_mode="additive"))
```

## Hyperparameter Tuning for Time Series

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, prophet_reg
from py_rsample import time_series_cv
from py_tune import finalize_workflow, grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

rng = np.random.default_rng(28)
n = 36
train = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 40 + np.arange(n) * 0.3 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 5, n),
})
print(prophet_reg(changepoint_prior_scale=tune(), seasonality_prior_scale=tune()))

wf = workflow().add_formula("sales ~ price").add_model(linear_reg(penalty=tune()))
folds = time_series_cv(
    train,
    date_column="date",
    initial="12 months",
    assess="3 months",
    cumulative=True,
    slice_limit=2,
)
grid = grid_regular({"penalty": {"range": (0.01, 1.0), "trans": "log"}}, levels=2)
results = tune_grid(wf, resamples=folds, grid=grid, metrics=metric_set(rmse, mae))
best = results.select_best("rmse", maximize=False)
final_fit = finalize_workflow(wf, best).fit(train)
print(best)
print(final_fit.extract_outputs()[2].query("metric == 'rmse'"))
```

## Forecasting with forecast()

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_reg
from py_workflows import workflow

rng = np.random.default_rng(29)
n = 16
months = pd.date_range("2021-01-01", periods=n, freq="MS")
train = pd.DataFrame({
    "date": months,
    "sales": 25 + np.arange(n) * 0.4 + rng.normal(0, 0.5, n),
})
wf = workflow().add_formula("sales ~ date").add_model(arima_reg(non_seasonal_ar=1))
wf_fit = wf.fit(train)
print(wf_fit.forecast(horizon=3))

south = train.copy()
south["sales"] = south["sales"] + 2
panel = pd.concat([
    train.assign(store_id="north"),
    south.assign(store_id="south"),
], ignore_index=True)
nested_fit = wf.fit_nested(panel, group_col="store_id", n_jobs=1, min_group_size=8)
print(nested_fit.forecast(horizon=2))
```

## Quantile Regression

Pass `quantile=` on `boost_tree`. There is no `mode` argument.

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree

rng = np.random.default_rng(30)
n = 36
frame = pd.DataFrame({
    "sales": 20 + rng.normal(0, 1, n) + np.arange(n) * 0.1,
    "price": rng.uniform(1, 5, n),
    "promotion": rng.integers(0, 2, n),
})
train = frame.iloc[:28]
spec = boost_tree(trees=15, tree_depth=2, learn_rate=0.1, quantile=0.9, engine="xgboost")
fit = spec.fit(train, "sales ~ price + promotion")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))

spec_lgb = boost_tree(trees=15, tree_depth=2, learn_rate=0.1, quantile=0.9).set_engine("lightgbm")
fit_lgb = spec_lgb.fit(train, "sales ~ price + promotion")
print(spec_lgb)
print(fit_lgb.extract_outputs()[2].query("metric == 'rmse'"))
```

### Probabilistic Metrics

```python
import pandas as pd
from py_yardstick import crps, pinball_loss

y_true = pd.Series([10.0, 12.0, 11.5, 13.0])
y_mean = pd.Series([10.4, 11.6, 11.8, 12.7])
y_std = pd.Series([0.4, 0.4, 0.5, 0.5])
print(crps(y_true, mean=y_mean, std=y_std))
print(pinball_loss(y_true, y_mean, quantile=0.9))
```

## Best Practices

### Check Stationarity

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

rng = np.random.default_rng(31)
n = 36
data = pd.DataFrame({
    "sales": 10 + np.arange(n) * 0.4 + rng.normal(0, 1, n),
})
result = adfuller(data["sales"].to_numpy(), autolag="AIC")
print("ADF Statistic:", float(result[0]))
print("p-value:", float(result[1]))
if result[1] > 0.05:
    print("Series is non-stationary, consider differencing")
```

### Handle Seasonality

```python
import numpy as np
import pandas as pd
from py_parsnip import arima_reg, prophet_reg
from py_recipes import recipe

rng = np.random.default_rng(32)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 20 + 3 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 0.3, n),
})
spec = arima_reg(non_seasonal_ar=1, seasonal_period=12)
fit = spec.fit(data, "sales ~ date")
print(fit.fit_data["order"])
print(prophet_reg(seasonality_mode="additive", seasonality_yearly=True, seasonality_weekly=False))
rec = recipe().step_timeseries_signature("date", features=["month", "quarter"])
print(rec.prep(data).bake(data)[["month", "quarter"]].head())
```

### Validate on Holdout

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import initial_time_split, testing, training

rng = np.random.default_rng(33)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 15 + np.arange(n) * 0.2 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 4, n),
})
split = initial_time_split(
    data,
    date_column="date",
    train_end="2022-06-01",
    test_start="2022-07-01",
)
train = training(split)
test = testing(split)
fit = linear_reg().fit(train, "sales ~ price").evaluate(test)
print(len(train), len(test))
print(fit.extract_outputs()[2].query("split == 'test' and metric == 'rmse'"))
```

### Check Residuals

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

rng = np.random.default_rng(34)
n = 36
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 20 + np.arange(n) * 0.2 + rng.normal(0, 1, n),
    "price": rng.uniform(1, 4, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]
fit = (
    workflow()
    .add_formula("sales ~ date + price")
    .add_model(linear_reg())
    .fit(train)
    .evaluate(test, inplace=True)
)
outputs, _, stats = fit.extract_outputs()
print(stats.query("metric == 'rmse'"))
fig = plot_residuals(fit, plot_type="all", split="test")
print(type(fig).__name__)
```

### Use Appropriate Metrics

```python
import pandas as pd
from py_yardstick import mae, mape, metric_set, rmse, smape

truth = pd.Series([10.0, 12.0, 11.0, 13.0, 12.5])
estimate = pd.Series([10.4, 11.5, 11.2, 12.6, 12.8])
metrics = metric_set(rmse, mae, mape, smape)
print(metrics(truth, estimate))
```

## Common Issues

### Missing Dates

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(35)
n = 12
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": 10 + rng.normal(0, 1, n),
})
observed = data.drop(index=[2, 5])
full_index = pd.date_range(observed["date"].min(), observed["date"].max(), freq="MS")
filled = observed.set_index("date").reindex(full_index)
filled.index.name = "date"
filled = filled.reset_index()
filled["sales"] = filled["sales"].ffill()
print(int(filled["sales"].isna().sum()))
print(len(filled))
```

### Irregular Frequency

```python
import pandas as pd

data = pd.DataFrame({
    "date": pd.to_datetime([
        "2020-01-03", "2020-01-18", "2020-02-02",
        "2020-02-20", "2020-03-05", "2020-03-22",
    ]),
    "sales": [10.0, 12.0, 11.0, 13.0, 14.0, 15.0],
})
regular = data.set_index("date").resample("MS").mean().reset_index()
print(regular)
```

### Multiple Seasonality

STL takes each cycle as its own argument. A monthly series of 36 rows can carry periods 12 and 6. Prophet is printed and not fit.

```python
import numpy as np
import pandas as pd
from py_parsnip import prophet_reg, seasonal_reg

rng = np.random.default_rng(36)
n = 36
data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "sales": (
        30
        + 4 * np.sin(2 * np.pi * np.arange(n) / 12)
        + 1.5 * np.sin(2 * np.pi * np.arange(n) / 6)
        + rng.normal(0, 0.3, n)
    ),
})
spec = seasonal_reg(seasonal_period_1=12, seasonal_period_2=6)
fit = spec.fit(data, "sales ~ date")
print(spec)
print(fit.extract_outputs()[2].query("metric == 'rmse'"))
print(prophet_reg(seasonality_mode="additive", seasonality_yearly=True))
```

## Deeper Dives

Executed chapters with real printed output, in the textbook:

* Chapter 36: every registered time series model and a benchmark on one series
* Chapter 37: `predict` versus `forecast`, intervals (split-conformal is refused for raw-path models), exogenous inputs, rolling origins
* Chapter 38: ARIMA engine behaviour (on `auto_arima` and `statsforecast` the AR/MA orders are search caps, not exact orders), ETS, TBATS, Croston, unobserved components, ARFIMA, regime switching
* Chapter 39: panel forecasting with `fit_nested` and `fit_global`
* Chapter 40 and 41: hybrid, machine-learning, multivariate and volatility models

Dashboard: the Forecast tab takes a horizon, a coverage level and an interval method; see Chapter 37.

## Next Steps

* [parsnip](../api/parsnip.md) - All time series models
* [time series](../models/time_series.md) - Model reference
* [recipes](recipes.md) - Feature engineering for time series
* [tuning](tuning.md) - Hyperparameter optimization
* [time series forecasting](../examples/time_series_forecasting.md) - More examples
