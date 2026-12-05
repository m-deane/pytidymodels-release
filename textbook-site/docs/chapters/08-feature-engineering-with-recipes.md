# Chapter 9: Feature Engineering with Recipes

![Concept visual: raw data cubes pass through a prep station and an oven that stamps them into uniform tiles, with an owl chef.](../images/art/concept-ch08-recipe-prep-bake.jpg)

## Learning Objectives

- Create a `Recipe` that defines a multi-step preprocessing pipeline
- Apply common recipe steps and read what each one actually produces
- Understand the prep/bake cycle and why it prevents data leakage
- Measure, under time-ordered resampling, four ways a recipe silently corrupts a forecast evaluation
- Build time-series features that exist at forecast time

## What Is a Recipe?

A `Recipe` is a sequence of data transformation steps applied to a DataFrame. It is defined with respect to a formula and training data, then **prepped** (fitted) on training data and **baked** (applied) to any new data. This chapter uses the Germany series from Chapter 4. The calendar features below are ordinary pandas columns; everything else is done by the recipe.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
from py_rsample.initial_split import initial_time_split

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True).drop(columns="country")
de["doy_sin"] = np.sin(2 * np.pi * de["date"].dt.dayofyear / 365.25)
de["doy_cos"] = np.cos(2 * np.pi * de["date"].dt.dayofyear / 365.25)
de["month_name"] = de["date"].dt.strftime("%b")

split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()

rec = (
    recipe(train, "gas_demand ~ temperature + wind_speed + month_name")
    .step_normalize(all_numeric_predictors())
    .step_dummy(["month_name"])
)
print(type(rec).__name__, len(train), len(test))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Recipe 3214 804</div>

The recipe above declares two steps: normalize the numeric predictors (subtract the training mean, divide by the training standard deviation) and create dummy columns for `month_name`. No computation happens yet. The steps are recorded as a pipeline specification, so the whole pipeline can be defined before seeing any data and is always fitted on the training data only.

### The Prep/Bake Cycle

**Prep** fits the recipe on training data, learning parameters (means, standard deviations, category levels). **Bake** applies the learned parameters to produce a transformed DataFrame:

```python
prepped = rec.prep(train)
train_baked = prepped.bake(train)
test_baked = prepped.bake(test)
print(train_baked.shape, test_baked.shape)
print(train_baked[["temperature", "wind_speed"]].mean().round(3).to_dict())
print(test_baked[["temperature", "wind_speed"]].mean().round(3).to_dict())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(3214, 18) (804, 18)
{'temperature': -0.0, 'wind_speed': 0.0}
{'temperature': 0.017, 'wind_speed': 0.083}</div>

The training columns are centred at zero by construction. The test columns are not: they were scaled with the *training* mean and standard deviation, which is exactly what you want and exactly what a scaler fitted on the full data would not give you.

![Style A: train → prep() learns a leak-safe blueprint; new_data → bake() applies those stats only. Coral warning: never prep(test).](../images/style-a/sa_ch08_prep_bake.png)

![Recipe prep / bake: the spec is lazy; prep(train) learns means, levels, and lags; bake(train) and bake(test) reuse those parameters. Never prep on the holdout.](../images/ch08_prep_bake_cycle.png)

In practice, you rarely call `prep()` and `bake()` manually. When a recipe is used inside a `Workflow`, the workflow handles prep/bake automatically during `fit()` and `predict()`.

```mermaid
graph LR
    subgraph "Training"
        TD[Training Data] --> PREP[prep<br/>Learn Parameters]
        PREP --> PARAMS[Stored Parameters<br/>means, levels, etc.]
    end
    subgraph "Application"
        ND[New Data] --> BAKE[bake<br/>Apply Parameters]
        PARAMS --> BAKE
        BAKE --> TRANS[Transformed Data]
    end
    style PREP fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style BAKE fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style PARAMS fill:#3D3018,stroke:#FFB454,color:#E6EDF7
```

> **Coming from R?** This is identical to R's `recipes` package. `prep()` corresponds to `prep()`, and `bake()` corresponds to `bake(new_data=)`. The step naming and chaining pattern are the same.

## Column Selectors

Recipe steps need to know which columns to operate on. py-tidymodels provides **column selectors** for flexible column targeting:

```python
from py_recipes.selectors import all_numeric_predictors, all_nominal_predictors, all_predictors, all_outcomes

r = recipe(train, "gas_demand ~ temperature + wind_speed + month_name")
print(type(r.step_normalize(all_numeric_predictors())).__name__)   # numeric columns that are predictors
print(type(r.step_dummy(all_nominal_predictors())).__name__)       # categorical columns that are predictors
print(type(r.step_naomit(all_predictors())).__name__)              # every predictor
print(type(r.step_normalize(["temperature", "wind_speed"])).__name__)  # explicit names
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Recipe
Recipe
Recipe
Recipe</div>

> **py-tidymodels Extra:** Column selectors are context-aware: they automatically exclude the outcome column. When you call `all_numeric_predictors()` in a recipe with formula `"gas_demand ~ ."`, the `gas_demand` column is excluded even though it is numeric.

> **Important:** Default-selector policy: when you *omit* the column argument entirely, every value/feature step defaults to `all_numeric_predictors()`, so a bare `rec.step_normalize()` never scales the target. To deliberately include the outcome, pass `all_numeric()` or name the column.
>
> **Univariate auto-detection:** for a univariate series, where the outcome is the only numeric column, a predictor-only selection would match nothing, so steps automatically fall back to `all_numeric()` and use the outcome. This means `rec.step_lag(lags=[1, 7])` builds autoregressive features with no special-casing.

## Common Recipe Steps

Each example below prints the columns the baked test set actually has, so you can see what the step did. The helper `show` preps on `train` and bakes `test`.

```python
def show(rec_, new_data=None):
    baked = rec_.prep(train).bake(test if new_data is None else new_data)
    print(baked.shape, [c for c in baked.columns if c not in ("date", "gas_demand")])

F = "gas_demand ~ temperature + wind_speed"
```

### Normalization and Scaling

![Before and after normalization: three features with vastly different scales are transformed to zero mean and unit variance](../images/ch08_normalization.png)

`step_normalize()` centres and scales to unit variance, `step_range()` scales to [0, 1], and `step_center()` subtracts the mean only. All three change values in place and keep the column names:

```python
for name, r_ in [("normalize", recipe(train, F).step_normalize(all_numeric_predictors())),
                 ("range", recipe(train, F).step_range(["temperature", "wind_speed"])),
                 ("center", recipe(train, F).step_center(["temperature", "wind_speed"]))]:
    baked = r_.prep(train).bake(train)
    print(f"{name:10s} temperature mean {baked['temperature'].mean():8.3f}  min {baked['temperature'].min():7.3f}  max {baked['temperature'].max():7.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">normalize  temperature mean   -0.000  min  -3.358  max   2.542
range      temperature mean    0.569  min   0.000  max   1.000
center     temperature mean   -0.000  min -24.584  max  18.616</div>

### Encoding Categorical Variables

`step_dummy()` creates one indicator column per level and drops the source column. `step_integer()` encodes levels as integers in place. `step_other()` collapses rare levels into `"other"`:

```python
show(recipe(train, "gas_demand ~ temperature + month_name").step_dummy(["month_name"]))
show(recipe(train, "gas_demand ~ temperature + month_name").step_integer(["month_name"]))
other = recipe(train, "gas_demand ~ temperature + month_name").step_other(["month_name"], threshold=0.09)
print(sorted(other.prep(train).bake(test)["month_name"].unique()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 18) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name_Apr', 'month_name_Aug', 'month_name_Dec', 'month_name_Feb', 'month_name_Jan', 'month_name_Jul', 'month_name_Jun', 'month_name_Mar', 'month_name_May', 'month_name_Nov', 'month_name_Oct', 'month_name_Sep']
(804, 7) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name']
['other']</div>

Each month holds about 8 percent of the days, so a 9 percent threshold folds every month into `"other"`; real use sets the threshold well below the typical level share.

### Imputation

The gas file is complete, so we knock out values in a copy of the training data. The imputing steps learn their fill value from the training rows only:

```python
holes = train.copy()
holes.loc[holes.index[[5, 9, 40]], "temperature"] = np.nan

for name, r_ in [("median", recipe(holes, F).step_impute_median(["temperature"])),
                 ("mean", recipe(holes, F).step_impute_mean(["temperature"])),
                 ("knn", recipe(holes, F).step_impute_knn(["temperature"], neighbors=5))]:
    baked = r_.prep(holes).bake(holes)
    print(f"{name:7s} imputed values: {baked.loc[holes.index[[5, 9, 40]], 'temperature'].round(2).tolist()}  remaining NaN: {int(baked['temperature'].isna().sum())}")

flagged = recipe(holes, F).step_indicate_na(["temperature"]).step_impute_median(["temperature"]).prep(holes).bake(holes)
new_cols = [c for c in flagged.columns if c not in holes.columns]
print(new_cols, flagged[new_cols].sum().to_dict())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">median  imputed values: [10.1, 10.1, 10.1]  remaining NaN: 0
mean    imputed values: [10.19, 10.19, 10.19]  remaining NaN: 0
knn     imputed values: [4.54, 2.76, 0.26]  remaining NaN: 0
['na_ind_temperature'] {'na_ind_temperature': 3}</div>

`step_impute_mode()` does the same for categoricals. Imputation of **predictors** is routine. Imputation of the **outcome** is a different matter and is the subject of the first hazard below.

#### The step classes behind `step_impute_mean()`, `step_impute_median()` and `step_mutate()`

Each `step_*` method on a recipe appends an instance of a step class, and the classes are exported from `py_recipes` (`StepImputeMean`, `StepImputeMedian`, `StepMutate`). You rarely construct them yourself; the methods are the normal route. The classes matter when you build a step list programmatically or inspect `recipe.steps`.

| Class | Signature | What it does |
|---|---|---|
| `StepImputeMean` | `StepImputeMean(columns=None)` | Fills missing numeric values with the training mean. `None` means every numeric column with missing values, or pass names or a selector. |
| `StepImputeMedian` | `StepImputeMedian(columns=None)` | The same with the training median, which resists outliers. |
| `StepMutate` | `StepMutate(transformations)` | Creates or overwrites columns. `transformations` maps a column name to a function that takes the whole DataFrame and returns a Series. |

`step_mutate()` is the escape hatch for a derived column no dedicated step covers. It does not know which columns are outcomes or which rows are training rows, so keep its functions row-wise and never fit statistics inside them.

```python
from py_recipes import StepImputeMean, StepImputeMedian

demo = pd.DataFrame({"y": [1., 2, 3, 4, 5, 6],
                     "x1": [1., np.nan, 3, 40, 5, 6],
                     "x2": [2., 3, 4, 5, 6, 7]})
for name, step in [("mean", StepImputeMean(columns=["x1"])),
                   ("median", StepImputeMedian(columns=["x1"]))]:
    r_ = recipe(demo, "y ~ .")
    r_.steps.append(step)
    print(name, r_.prep(demo).bake(demo)["x1"].tolist())

r_ = (recipe(demo, "y ~ .")
      .step_impute_median(["x1"])
      .step_mutate({"x_ratio": lambda d: d["x1"] / d["x2"]}))
print([type(s).__name__ for s in r_.steps])
print(r_.prep(demo).bake(demo).round(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">mean [1.0, 11.0, 3.0, 40.0, 5.0, 6.0]
median [1.0, 5.0, 3.0, 40.0, 5.0, 6.0]
['StepImputeMedian', 'StepMutate']
     y    x1   x2  x_ratio
0  1.0   1.0  2.0     0.50
1  2.0   5.0  3.0     1.67
2  3.0   3.0  4.0     0.75
3  4.0  40.0  5.0     8.00
4  5.0   5.0  6.0     0.83
5  6.0   6.0  7.0     0.86</div>

The single outlier (40) pulls the mean fill to 11 while the median fill stays at 5, which is the usual reason to prefer the median.

### Dimensionality Reduction

`step_pca()` replaces the chosen columns with principal components (`PC1`, `PC2`, ...), and `step_pls()` does the supervised equivalent:

```python
show(recipe(train, F).step_normalize(all_numeric_predictors()).step_pca(num_comp=2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 5) ['month_name', 'PC1', 'PC2']</div>

### Filtering and Selection

Several steps remove columns. To see them work we add a redundant predictor: temperature in Fahrenheit.

```python
train_f = train.assign(temp_f=train["temperature"] * 1.8 + 32)
test_f = test.assign(temp_f=test["temperature"] * 1.8 + 32)
G = "gas_demand ~ temperature + wind_speed + temp_f"
```

**`step_select_corr()`** removes one of each highly correlated pair and takes the outcome name as its first argument. **`step_corr()`** is a different step: it is unsupervised and does not look at the outcome. [Arrange rows, then drop a correlated column](#arrange-rows-then-drop-a-correlated-column) runs both on the same frame.

```python
show(recipe(train_f, G).step_select_corr("gas_demand", threshold=0.9), test_f)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 7) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name']</div>

**`step_vif()`** removes predictors whose variance inflation factor exceeds the threshold. The threshold is a keyword and the columns default to the numeric predictors; the step has no positional selector:

```python
show(recipe(train_f, G).step_vif(threshold=5.0), test_f)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 8) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name', 'temp_f']</div>

**`step_select_shap()`** keeps the predictors a fitted model finds most important. It needs the outcome name and a model instance, and returns the `top_n` columns:

```python
from sklearn.ensemble import RandomForestRegressor

shap_rec = recipe(train_f, G).step_select_shap(
    "gas_demand", model=RandomForestRegressor(n_estimators=30, random_state=0),
    top_n=2, cv_folds=3, shap_samples=200, random_state=0,
)
show(shap_rec, test_f)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 5) ['doy_sin', 'doy_cos', 'temp_f']</div>

Compare the three. Correlation filtering kept `temperature` and dropped `temp_f`, VIF kept `temp_f` and dropped `temperature`, and SHAP kept `temp_f` and dropped `temperature`, `wind_speed` and `month_name`. With a redundant pair, which one survives depends on the rule, and none of the rules knows which is easier to explain to a stakeholder. (`step_select_shap` also cross-validates internally in time order, so it is slower than the other two.)

**`step_nzv()`** removes near-constant columns, **`step_naomit()`** removes rows with missing values, and **`step_rm()`** removes named columns:

```python
show(recipe(train, F).step_nzv())
show(recipe(train, F).step_rm(["wind_speed"]))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 7) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name']
(804, 6) ['temperature', 'doy_sin', 'doy_cos', 'month_name']</div>

### Interactions and Polynomials

`step_interact()` takes pairs and adds a product column. `step_poly()` replaces the source column with its powers, named `_pow_2`, `_pow_3` (there is no `_poly_1`; the source column is dropped when `inplace=True`, the default):

```python
show(recipe(train, F).step_interact([("temperature", "wind_speed")]))
show(recipe(train, F).step_poly(["temperature"], degree=3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 8) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name', 'temperature_x_wind_speed']
(804, 8) ['wind_speed', 'doy_sin', 'doy_cos', 'month_name', 'temperature_pow_2', 'temperature_pow_3']</div>

Gas demand responds to cold in a hockey-stick way (Chapter 4), so a cubic in temperature is a first, crude, approximation. `step_degree_days()` encodes the physics directly: heating degree days, `max(0, base - temperature)`, with the base chosen by a search on the training data when you leave it out.

```python
dd = recipe(train, F).step_degree_days(temperature_column="temperature", kind="hdd", base=15.0)
show(dd)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 8) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name', 'temperature_hdd']</div>

### Dates

`step_date()` expands one date column into calendar columns. Name the features you want from the valid list (`year`, `month`, `day`, `dayofweek`, `dayofyear`, `week`, `quarter`, `is_weekend`, and the month, quarter and year start/end flags); the output columns are prefixed with the source column name and the original date column is dropped unless `keep_original_date=True`:

```python
dated = recipe(train, "gas_demand ~ temperature + date").step_date("date", features=["month", "dayofweek"])
show(dated)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 8) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name', 'date_month', 'date_dayofweek']</div>

## Time Series Steps

![Style A: step_lag → step_rolling → step_fourier → step_naomit. Build features first; drop warmup NaNs last so early rows do not vanish mid-pipe.](../images/style-a/sa_ch08_ts_step_order.png)

Recipes include specialized steps for time series feature engineering. Each creates columns named after its source:

```python
ts = (
    recipe(train, F)
    .step_lag(["gas_demand"], lags=[1, 7])                      # gas_demand_lag_1, gas_demand_lag_7
    .step_rolling(["gas_demand"], window=7, stats=["mean"])     # gas_demand_rolling_7_mean
    .step_diff(["gas_demand"], differences=1)                   # gas_demand_diff_lag_1
    .step_naomit()                                              # drop the warm-up rows
)
show(ts)
print("rows lost to the warm-up:", len(test) - len(ts.prep(train).bake(test)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(797, 11) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name', 'gas_demand_lag_1', 'gas_demand_lag_7', 'gas_demand_rolling_7_mean', 'gas_demand_diff_lag_1']
rows lost to the warm-up: 7</div>

`step_fourier()` adds sine and cosine terms for a seasonal period:

```python
four = recipe(train, "gas_demand ~ temperature + date").step_fourier(date_column="date", period=365.25, K=2)
show(four)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 11) ['temperature', 'wind_speed', 'doy_sin', 'doy_cos', 'month_name', 'fourier_p365.2_k1_sin', 'fourier_p365.2_k1_cos', 'fourier_p365.2_k2_sin', 'fourier_p365.2_k2_cos']</div>

**Leakage defaults in time series steps:** `step_rolling()` uses `closed='left'` by default, excluding the current observation from the window, and `step_expanding()` excludes the current observation by default.

> **py-tidymodels Extra:** Time series recipe steps have no direct equivalent in R's recipes. R's timetk provides similar functionality but with a different API. py-tidymodels integrates time series feature engineering directly into the recipe framework.

The rest of this chapter shows that a recipe can follow every convention above and still give you a number that is wrong. Each of the four hazards below is a pipeline choice that looks reasonable, and each is measured the same way: the same model, the same folds, with and without the hazard.

## Measuring four hazards under time_series_cv

All four experiments use the same resampling: `time_series_cv` with an initial training window of 1,500 days and 180-day assessment windows, stepping 180 days at a time.

```python
from py_rsample import time_series_cv
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg
from py_tune import fit_resamples
from py_yardstick.metrics import rmse, metric_set

cv = time_series_cv(de, date_column="date", initial=1500, assess=180, skip=180, cumulative=True)
print(len(cv.splits), "folds;", len(cv.splits[0].training()), "training days,", len(cv.splits[0].testing()), "assessment days each")

FORM = "gas_demand ~ temperature + wind_speed + doy_sin + doy_cos"
tr0 = cv.splits[0].training()

def cv_rmse(rec_, resamples=cv):
    res = fit_resamples(workflow().add_recipe(rec_).add_model(linear_reg()), resamples,
                        metrics=metric_set(rmse), n_jobs=1)
    m = res.collect_metrics()
    return float(m[m["metric"] == "rmse"]["value"].mean())

baseline = cv_rmse(recipe(tr0, FORM))
print(f"baseline RMSE (raw outcome, no hazard): {baseline:,.0f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">7 folds; 1500 training days, 180 assessment days each
baseline RMSE (raw outcome, no hazard): 10,199</div>

### Hazard 1: transforming, imputing or capping the outcome

A recipe step that touches the outcome changes the thing being predicted, not just an input. The reference entries are `step_log()` and `step_hampel()` in [Chapter 181](35-recipe-steps-in-depth.md). We measure two versions of the same mistake.

First, log-transform the outcome in place and let `fit_resamples` report an error. Then do what a careful analyst does and back-transform each prediction with `exp()` before scoring against the raw demand:

```python
rec_log = recipe(tr0, FORM).step_log(["gas_demand"], inplace=True)
reported = cv_rmse(rec_log)

errors = []
for sp in cv.splits:
    tr_, te_ = sp.training(), sp.testing()
    fit_ = workflow().add_recipe(rec_log).add_model(linear_reg()).fit(tr_)
    pred = np.exp(fit_.predict(te_)[".pred"].to_numpy())
    errors.append(np.sqrt(np.mean((te_["gas_demand"].to_numpy() - pred) ** 2)))
backtransformed = float(np.mean(errors))

print(f"raw outcome:                   {baseline:10,.0f}")
print(f"log outcome, as reported:      {reported:10,.0f}   <- predictions on log scale scored against raw demand")
print(f"log outcome, exp() back:       {backtransformed:10,.0f}   ({backtransformed / baseline - 1:+.1%} vs raw)")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">raw outcome:                       10,199
log outcome, as reported:          47,372   &lt;- predictions on log scale scored against raw demand
log outcome, exp() back:           10,648   (+4.4% vs raw)</div>

The reported error is several times larger than the baseline because log-scale predictions are being compared with raw-scale truth. Even after the back-transformation, the log model is worse than the plain one on the scale that matters, because `exp()` of a mean log is not the mean. Chapter 181's `step_log()` entry covers bias correction; the point here is that you have to look at the number on the scale you will be judged on.

Second, cap the outcome. `step_hampel(strategy="cap")` clips outliers using a rolling median:

```python
for k in (3.0, 1.0):
    capped = recipe(tr0, FORM).step_hampel(["gas_demand"], window=15, n_sigmas=k, strategy="cap")
    print(f"cap at {k} sigma: RMSE {cv_rmse(capped):,.0f}  ({cv_rmse(capped) / baseline - 1:+.1%} vs raw)")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">cap at 3.0 sigma: RMSE 10,189  (-0.1% vs raw)
cap at 1.0 sigma: RMSE 10,091  (-1.1% vs raw)</div>

Capping the training outcome moves the error by about one percent in this series, because the cold-snap peaks it clips are rare and the linear model barely reacts to them. Small as that effect is, the cap was learned from the same window, and it removes exactly the days that matter for a demand forecast. Imputing missing outcome values has the same structure. Whatever you do to the outcome, score the result against the untouched actuals, on the original scale, and compare against the untouched baseline.

### Hazard 2: panel data without `group_by`

The gas file is a panel: 24 series stacked in one frame. Lags and rolling windows are computed row by row, so on stacked data a lag of one row is *the previous row*, which is not the previous day of the same country unless you say so. Sorted by date and then country, which is the natural long layout, the row above Germany's is another country on the same day. Chapter 181 documents `group_by` under `step_lag()` and `step_rolling()`.

```python
pan = gas.sort_values(["date", "country"]).reset_index(drop=True)
cvp = time_series_cv(pan, date_column="date", initial="1500 days", assess="180 days", skip="360 days", cumulative=True)
print(len(cvp.splits), "folds on", pan["country"].nunique(), "countries")
trp = cvp.splits[0].training()
PF = "gas_demand ~ temperature + wind_speed + country"

def lag_rec(**kw):
    return recipe(trp, PF).step_lag(["gas_demand"], lags=[1], **kw).step_dummy(["country"]).step_naomit()

no_lag = cv_rmse(recipe(trp, PF).step_dummy(["country"]), cvp)
wrong = cv_rmse(lag_rec(), cvp)
right = cv_rmse(lag_rec(group_by="country"), cvp)
print(f"no lag feature:                {no_lag:8,.0f}")
print(f"lag-1, no group_by (wrong):    {wrong:8,.0f}")
print(f"lag-1, group_by='country':     {right:8,.0f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">5 folds on 24 countries
no lag feature:                   8,323
lag-1, no group_by (wrong):       7,646
lag-1, group_by='country':        5,840</div>

You can also check directly that the ungrouped feature is the wrong number. Compare the baked lag column against the true previous day of the same country in the first assessment window:

```python
te_p = cvp.splits[0].testing()
truth_lag = te_p.groupby("country")["gas_demand"].shift(1)
for label, kw in [("no group_by", {}), ("group_by", {"group_by": "country"})]:
    r_ = recipe(trp, PF).step_lag(["gas_demand"], lags=[1], **kw)
    baked = r_.prep(trp).bake(te_p)
    ok = truth_lag.notna() & baked["gas_demand_lag_1"].notna()
    match = np.isclose(baked.loc[ok, "gas_demand_lag_1"], truth_lag[ok]).mean()
    print(f"{label:12s} lag equals the same country's previous day on {match:.1%} of rows")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">no group_by  lag equals the same country's previous day on 0.0% of rows
group_by     lag equals the same country's previous day on 100.0% of rows</div>

The ungrouped feature is never the right value (0.0 percent of rows match), yet its score is not catastrophic, because another country's demand on the same day carries real weather information. That is what makes this hazard dangerous: nothing fails, the score is simply attributed to the wrong cause, and it will not be available in production where you forecast one country at a time. With `group_by="country"` the feature is right and the error is lower.

### Hazard 3: warm-up rows after lag and rolling, and `step_naomit`

Lags and rolling windows create missing values at the start of each baked frame, and `step_naomit()` removes those rows. In a resampling loop the recipe is baked on each assessment set separately, so the first rows of every assessment window are dropped from scoring. Chapter 181 documents the warm-up behaviour under `step_lag()`, `step_rolling()` and `step_naomit()`.

```python
feat = (recipe(tr0, FORM)
        .step_lag(["gas_demand"], lags=[7])
        .step_rolling(["gas_demand"], window=28, stats=["mean"])
        .step_naomit())
prepped_f = feat.prep(tr0)
te0 = cv.splits[0].testing()
print("training rows:", len(tr0), "->", len(prepped_f.bake(tr0)))
print("assessment rows:", len(te0), "->", len(prepped_f.bake(te0)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">training rows: 1500 -&gt; 1472
assessment rows: 180 -&gt; 152</div>

Two things happen. Training loses 28 rows, which is harmless. The assessment window loses its first 28 days, which changes *which days are scored*. Now compare models fairly:

```python
with_lags = cv_rmse(feat)

# the no-lag baseline on all 180 days of each window, and on the same 152 days the lag model was scored on
rows_all, rows_same = [], []
for sp in cv.splits:
    tr_, te_ = sp.training(), sp.testing()
    pred = workflow().add_recipe(recipe(tr_, FORM)).add_model(linear_reg()).fit(tr_).predict(te_)[".pred"].to_numpy()
    y = te_["gas_demand"].to_numpy()
    rows_all.append(np.sqrt(np.mean((y - pred) ** 2)))
    rows_same.append(np.sqrt(np.mean((y[28:] - pred[28:]) ** 2)))

print(f"baseline, all 180 days per window:      {np.mean(rows_all):8,.0f}")
print(f"baseline, the 152 days the lag model saw: {np.mean(rows_same):8,.0f}")
print(f"lag + rolling + naomit, 152 days:       {with_lags:8,.0f}")
print(f"apparent gain {1 - with_lags / np.mean(rows_all):.1%} vs like-for-like gain {1 - with_lags / np.mean(rows_same):.1%}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">baseline, all 180 days per window:        10,199
baseline, the 152 days the lag model saw:    9,988
lag + rolling + naomit, 152 days:          9,661
apparent gain 5.3% vs like-for-like gain 3.3%</div>

The gain is real but smaller than the headline comparison suggests, because the two numbers were computed on different days. When you compare models with different warm-ups, score every model on the intersection of the days they all predict.

### Hazard 4: a lag-1 feature does not exist for a horizon above one day

A model with `lags=[1]` uses yesterday's demand. If you forecast tomorrow, yesterday is known. If you forecast seven days ahead, the value for six days from now is not known, and in a resampling loop the recipe happily fills it in from the assessment window's own actuals. The cross-validation score is then for a forecast you cannot make. The rule is that for a horizon of `h` days every lag in the recipe must be at least `h`.

```python
H = 7
rows = []
for L in (1, 7, 14):
    r_ = recipe(tr0, FORM).step_lag(["gas_demand"], lags=[L]).step_naomit()
    rows.append((L, cv_rmse(r_), "yes" if L >= H else "NO: unavailable at h=7"))
print(f"no lag: {baseline:,.0f}")
for L, e, note in rows:
    print(f"lag {L:2d}: RMSE {e:8,.0f}   usable at horizon {H}? {note}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">no lag: 10,199
lag  1: RMSE   10,166   usable at horizon 7? NO: unavailable at h=7
lag  7: RMSE   10,123   usable at horizon 7? yes
lag 14: RMSE   10,127   usable at horizon 7? yes</div>

On this series the three scores are almost the same. That is a result about the data, and it is no reason to relax: once temperature and season are in the model, yesterday's demand adds little for Germany, which you can see directly from how little persistence the series has:

```python
y = de["gas_demand"]
for h in (1, 7, 365):
    print(f"persistence RMSE, y(t) predicted by y(t-{h}): {np.sqrt(((y - y.shift(h)) ** 2).mean()):8,.0f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">persistence RMSE, y(t) predicted by y(t-1):   11,202
persistence RMSE, y(t) predicted by y(t-7):   11,266
persistence RMSE, y(t) predicted by y(t-365):   11,294</div>

A lag-1 error of 11,202 and a lag-365 error of 11,294 means the series forgets yesterday as fast as it forgets last year. The lag-1 feature costs you almost nothing here and also gains almost nothing. On a series with strong day-to-day persistence it would look much better in cross-validation than any horizon-7 model could deliver, and the CV score would not warn you. Check feature availability by construction rather than by looking at the metric: build the lags from `max(h, L)` and never mix horizons.

## Step Ordering Matters

Steps execute in the order they are defined. The order matters because later steps operate on the output of earlier steps:

```python
holes2 = train.copy()
holes2.loc[holes2.index[[5, 9, 40]], "temperature"] = np.nan

ok_order = recipe(holes2, F).step_impute_median(["temperature"]).step_normalize(all_numeric_predictors())
bad_order = recipe(holes2, F).step_normalize(all_numeric_predictors()).step_impute_median(["temperature"])
for name, r_ in [("impute then normalize", ok_order), ("normalize then impute", bad_order)]:
    b = r_.prep(holes2).bake(holes2)
    print(f"{name}: temperature mean {b['temperature'].mean():.4f}, std {b['temperature'].std():.4f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">impute then normalize: temperature mean -0.0000, std 1.0002
normalize then impute: temperature mean -0.0000, std 0.9997</div>

Here the two orders give almost the same numbers because only three rows are missing; with more missing data the differences grow, and normalizing first means the statistics are learned over a different set of rows than the values the model finally sees. A sensible default ordering:
1. **Imputation** (handle missing values)
2. **Encoding** (dummy variables, integer encoding)
3. **Feature engineering** (interactions, polynomials, lags)
4. **Filtering** (remove correlated or low-variance features, then `step_naomit()` last)
5. **Normalization** (center and scale)

## Building a Complete Recipe

Here is a full recipe for the Germany series, with every step justified by what the chapter measured:

```python
full = (
    recipe(train, "gas_demand ~ temperature + wind_speed + date + month_name")
    .step_degree_days(temperature_column="temperature", kind="hdd", base=15.0)   # physics of heating
    .step_date("date", features=["dayofweek", "month"])
    .step_dummy(["month_name"])
    .step_lag(["gas_demand"], lags=[7, 14])                                      # lags >= the horizon
    .step_naomit()
    .step_normalize(all_numeric_predictors())
)
prepped_full = full.prep(train)
baked_full = prepped_full.bake(train)
print(baked_full.shape)
print([c for c in baked_full.columns if c not in ("date",)][:12], "...")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(3200, 22)
['temperature', 'wind_speed', 'gas_demand', 'doy_sin', 'doy_cos', 'temperature_hdd', 'date_dayofweek', 'date_month', 'month_name_Apr', 'month_name_Aug', 'month_name_Dec', 'month_name_Feb'] ...</div>

Inspecting baked data is invaluable for debugging. If your model performs poorly, the first thing to check is whether the baked data looks reasonable: are the correct columns present, are the scales appropriate, did the warm-up rows disappear?

## Using Recipes in Workflows

Recipes plug directly into workflows:

```python
from py_parsnip.models.boost_tree import boost_tree

wf = workflow().add_recipe(full).add_model(boost_tree(trees=200))
fit_full = wf.fit(train).evaluate(test)
stats = fit_full.extract_outputs()[2]
print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]].round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    split     metric         value
0   train       rmse    1176.64961
4   train  r_squared      0.994498
6    test       rmse  10643.639718
10   test  r_squared      0.607363</div>

The training fit is nearly perfect and the test fit is not: a 200-tree boosted model with lag features memorises the training years. That gap is what the resampling in this chapter is designed to expose. The workflow calls `prep()` on the training data during `fit()` and `bake()` on the test data during `predict()` and `evaluate()`.

## When Not to Use a Recipe

Recipes are powerful, but they add complexity. You do not need a recipe when your model handles raw features well, your features need no transformation, or you are doing quick exploratory analysis. In these cases a formula-based workflow is simpler:

```python
from py_parsnip.models.rand_forest import rand_forest

wf_simple = workflow().add_formula("gas_demand ~ temperature + wind_speed").add_model(rand_forest(trees=100))
print(type(wf_simple.fit(train)).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">WorkflowFit</div>

Use recipes when they add value. Do not add preprocessing steps "just in case": each step is a potential source of bugs if misconfigured, and the four hazards above are all steps that looked reasonable.

## Arrange rows, then drop a correlated column

`step_arrange` sorts during `prep` and again on whatever frame `bake` receives. It does not store a permutation of the training rows. `ascending=False` sorts every key descending; `desc("column")` marks one key.

`step_corr` is `recipes::step_corr`. For each pair whose absolute correlation is above `threshold` (default 0.9), it removes the column with the higher mean absolute correlation. On a tie, including two identical predictors, it removes the earlier column. The outcome is not an argument.

`step_select_corr(outcome)` is the supervised filter. `method="multicollinearity"` drops the predictor less correlated with the outcome and, on a tie, the later column. `method="outcome"` keeps predictors correlated with the outcome. The Studio palette name `step_corr` is still mapped onto this supervised step by the dashboard executor. In the library the two methods are distinct, and both are in the generated catalog. See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_recipes import recipe

frame = pd.DataFrame({
    "x": [3.0, 1.0, 2.0],
    "x_copy": [3.0, 1.0, 2.0],
    "y": [0.0, 5.0, 1.0],
})
arranged = recipe(frame, "y ~ .").step_arrange("x").prep(frame).bake(frame)
print(arranged["x"].tolist())
unsupervised = recipe(frame, "y ~ .").step_corr(threshold=0.5).prep(frame).bake(frame)
supervised = (
    recipe(frame, "y ~ .")
    .step_select_corr("y", threshold=0.9, method="multicollinearity")
    .prep(frame)
    .bake(frame)
)
print(list(unsupervised.columns))
print(list(supervised.columns))
```

`x` comes back as `[1.0, 2.0, 3.0]`. `step_corr` keeps `x_copy` and `y` (the earlier of the identical pair is removed). `step_select_corr` keeps `x` and `y` (the later of the identical pair is removed).

## Summary

Recipes are multi-step preprocessing pipelines that learn parameters from training data and apply them consistently to new data. The prep/bake cycle prevents preprocessing leakage by design, but it cannot protect you from a pipeline that changes the outcome, mixes series, shortens the scored window, or uses information that will not exist at forecast time. Each of those was measured here with the same folds and model: the first changed the error from 10,199 to 10,648 or, on the wrong scale, to 47,372; the second moved the panel error between 7,646 and 5,840; the third made a gain look larger than it was; and the fourth is invisible in the metric on this series, so it has to be checked by construction.

## Exercises

1. **Step Exploration**: Create a recipe with `step_normalize()` and `step_dummy()`. Prep it on training data and bake both training and test data. What are the means and standard deviations of the normalized columns in each, and why do they differ?

2. **Imputation Comparison**: Blank out 5 percent of `temperature` in the training data and compare `step_impute_median()` with `step_impute_knn()` against the true values you removed.

3. **PCA Recipe**: Normalize `temperature`, `wind_speed` and `doy_sin`, then apply PCA with 2 components. How does the cross-validated RMSE compare with the original predictors?

4. **Hazard 1 on a Different Scale**: Repeat the log-outcome experiment with `step_sqrt(inplace=True)`. Is the reported error on the right scale? What does the back-transformed error look like?

5. **Hazard 3 with a Longer Window**: Change the rolling window from 28 to 90 days. How many assessment days are lost per fold, and what happens to the gap between the headline and like-for-like comparisons?

6. **Hazard 4**: Choose a horizon of 14 days and rebuild the lag table. Which lags are allowed?
