# Chapter 6: Fitting Models with parsnip

![Part II opener: a recipe card, a model cube and a workflow pipe snapping together, with a night owl watching.](../images/art/art-part02-building-a-model.jpg)

## Learning Objectives

- Create model specifications using the `ModelSpec` pattern
- Understand the role of engines and how to swap between them
- Set model modes for regression versus classification
- Fit models using formulas and extract predictions
- Swap models in a pipeline without changing any other code

## The ModelSpec Pattern

In py-tidymodels, you never instantiate a scikit-learn estimator or a statsmodels model directly. Instead, you create a **model specification** --- an immutable description of the model type, its hyperparameters, its engine, and its mode:

![Style A: a frozen ModelSpec well, then engine / set_engine, then a mint ModelFit. fit() returns a new object. Never mutate a spec in place.](../images/style-a/sa_ch06_modelspec.png)

![ModelSpec is a frozen description: linear_reg() then set_engine() then set_mode() then fit(data, formula) returns a new ModelFit. Never mutate a spec in place.](../images/ch06_modelspec_contract.png)

```python title="Create an immutable linear_reg spec"
from py_parsnip.models.linear_reg import linear_reg

spec = linear_reg()
```

```python
import numpy as np
import pandas as pd
from py_rsample.initial_split import initial_time_split

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month

split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
print(len(train), len(test))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">3214 804</div>

This single line creates a specification for linear regression with default hyperparameters and the default engine (scikit-learn). No model has been fitted yet --- this is a *description*, not a computation.

### Hyperparameters

Pass hyperparameters as constructor arguments:

```python
from py_parsnip.models.rand_forest import rand_forest

# Random forest with specific hyperparameters
spec = rand_forest(trees=500, min_n=5)
```

Only **model-level** hyperparameters are set here --- parameters that control the structure of the model itself. Engine-specific parameters (like `n_jobs` for parallel fitting within scikit-learn) are passed separately.

**Tree-ensemble parallelism.** `rand_forest(engine="sklearn")`, `extra_trees()` and `bag_tree()` fit on one thread by default. A lone fit on at least 8,000 rows switches to every core (`n_jobs=-1`). Inside an outer `fit_resamples()` or `tune_grid()` worker the forest stays on one thread, so process pools do not nest. Override per spec with `.set_inner_n_jobs(n)`; an explicit value always wins. Sources: `py_parsnip/utils/inner_parallel.py` (`LARGE_FIT_MIN_ROWS = 8000`, `resolve_ensemble_n_jobs`), `py_parsnip/engine_registry.py` (`apply_ensemble_n_jobs`), `py_parsnip/model_spec.py` (`set_inner_n_jobs`, line 312).

Hyperparameters that are not specified use the engine's defaults. For `rand_forest`, the default `trees` is 100 (scikit-learn's default), and `min_n` is `None` (no minimum). You only need to specify parameters you want to change.

The specification is lazy --- no validation happens until `fit()` is called. If you pass an invalid hyperparameter name, the error will occur at fit time when the engine rejects it. This allows you to define specifications before having data available.

### Available Models

![Model categories: the model specifications grouped by family, including Baseline, Linear/GLM, Tree-Based, Boosting, SVM, Time Series, Hybrid TS, and more, backed by registered engine implementations](../images/ch06_model_categories.png)

py-tidymodels provides 78 model specification files (77 active plus the deprecated `sarimax_reg`) organized by category:

**Regression workhorses:**
```python
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.decision_tree import decision_tree
from py_parsnip.models.svm_rbf import svm_rbf
from py_parsnip.models.nearest_neighbor import nearest_neighbor
from py_parsnip.models.mars import mars
from py_parsnip.models.mlp import mlp
```

**Time series:**
```python
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.prophet_reg import prophet_reg
from py_parsnip.models.exp_smoothing import exp_smoothing
```

**Ensembles and specialized:**
```python
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.bag_tree import bag_tree
from py_parsnip.models.rule_fit import rule_fit
from py_parsnip.models.pls import pls
```

## Engines: The Backend

```mermaid
graph TD
    subgraph "User API"
        MS[ModelSpec<br/>boost_tree, trees=500]
    end
    subgraph "Engine Layer"
        E[Engine Registry<br/>@register_engine]
    end
    subgraph "Backend Libraries"
        X[XGBoost]
        L[LightGBM]
        C[CatBoost]
    end
    MS --> E
    E --> X
    E --> L
    E --> C
    style MS fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style E fill:#3D3018,stroke:#FFB454,color:#E6EDF7
```

An **engine** is the library that actually performs the computation. The same model specification can be backed by different engines:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

# XGBoost engine (default for boost_tree)
model_xgb = boost_tree(trees=500, engine="xgboost")

# LightGBM engine
model_lgb = boost_tree(trees=500, engine="lightgbm")

# CatBoost engine
model_cat = boost_tree(trees=500, engine="catboost")
```

All three produce gradient boosted trees. The engine choice affects:

- **Speed**: LightGBM is typically fastest for large datasets
- **Feature handling**: CatBoost handles categoricals natively
- **Available parameters**: Some engine-specific options differ
- **Output details**: Feature importance naming may vary

But the py-tidymodels API remains identical. You call `fit()`, `predict()`, and `extract_outputs()` the same way regardless of engine.

### Default Engines

Each model type has a sensible default engine:

| Model | Default Engine |
|-------|---------------|
| `linear_reg` | sklearn |
| `rand_forest` | sklearn |
| `boost_tree` | xgboost |
| `decision_tree` | sklearn |
| `arima_reg` | statsmodels |
| `prophet_reg` | prophet |
| `exp_smoothing` | statsmodels |
| `svm_rbf` | sklearn |

You only need to specify the engine when you want a non-default backend.

To see the full list of models and their engines, consult the CLAUDE.md reference at the project root. The model-engine mapping is long, but the exact count you get back from `list_engines()` depends on what has actually been imported into the process: the engine registry is populated by the `@register_engine` decorator running as an import-time side effect, so a package's engines only show up once that package has been imported at least once.

```python
# noout
from py_parsnip.engine_registry import list_engines
import py_parsnip

df = list_engines()
print(len(df), df["model_type"].nunique(), df["engine"].nunique())

import py_bayes.engines  # registers pymc / pymc_hierarchical engines

df2 = list_engines()
print(len(df2), df2["model_type"].nunique(), df2["engine"].nunique())
```

```text
99 76 47
103 78 48
```

With only `py_parsnip` imported you get 99 registered (model type, engine) rows spanning 76 model types and 47 distinct engine names (scikit-learn, statsmodels, XGBoost, LightGBM, CatBoost, Prophet, statsforecast, pygam, econml, skforecast, and more). Importing `py_bayes.engines` adds the `pymc`/`pymc_hierarchical` engines --- including for two model types (`poisson_bayes`, `logistic_bayes`) that have no engine at all until that import happens --- bringing the total to 103 rows across 78 model types and 48 engine names. That 103 is the full registered-engine count.

**Pitfall:** `list_engines()` is a live view of the registry that changes with each import. A script or notebook that only runs `import py_parsnip` will silently under-report the true engine count by exactly the packages it never imported --- `py_bayes` most commonly, since it isn't a dependency of `py_parsnip` and has to be imported explicitly. If you need the authoritative total, `import py_bayes.engines` before calling `list_engines()`.

> **Coming from R?** This is exactly like R's `set_engine()`. In Python, the engine is set in the constructor: `linear_reg(engine="statsmodels")` instead of `linear_reg() %>% set_engine("lm")`.

## Modes: Regression vs. Classification

Some models can operate in both regression and classification modes. The **mode** determines the type of predictions:

```python
from py_parsnip.models.rand_forest import rand_forest

# Regression is the factory default; classification is a new spec via set_mode
reg_spec = rand_forest().set_mode("regression")
clf_spec = rand_forest().set_mode("classification")
```

`rand_forest()` does not take a `mode=` constructor argument; `set_mode` returns a new frozen spec (Chapter 7).

Models that only support one mode (like `linear_reg` for regression or `naive_bayes` for classification) set the mode automatically.

For classification models, the prediction type controls what is returned:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

# Classification example: will demand be above its training median?
from py_parsnip.models.rand_forest import rand_forest
train_c = train.assign(high_demand=(train["gas_demand"] > train["gas_demand"].median()).map({True: "high", False: "low"}))
test_c = test.assign(high_demand=(test["gas_demand"] > train["gas_demand"].median()).map({True: "high", False: "low"}))
clf_fit = rand_forest(trees=100).set_mode("classification").fit(train_c, "high_demand ~ temperature + wind_speed + month")

# Predicted class labels
preds = clf_fit.predict(test_c, type="class")   # DataFrame with ".pred_class" column
print(preds.head(3))

# Predicted probabilities per class
probs = clf_fit.predict(test_c, type="prob")    # DataFrame with ".pred_<classname>" columns
print(probs.head(3).round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  .pred_class
0         low
1         low
2         low
   .pred_high  .pred_low
0       0.042      0.958
1       0.085      0.915
2       0.251      0.749</div>

## Fitting a Model

To fit a model, call `.fit()` with a formula and training data:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

from py_parsnip.models.linear_reg import linear_reg

spec = linear_reg()
fit = spec.fit(train, "gas_demand ~ temperature + wind_speed + month")
print(type(fit).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ModelFit</div>

The `fit()` method:
1. Parses the formula using `mold()` to create a model matrix and Blueprint
2. Passes the model matrix to the engine for fitting
3. Returns a `ModelFit` object wrapping the fitted engine and Blueprint

### The ModelFit Object

A `ModelFit` holds everything needed for prediction and inspection:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

# The blueprint for preprocessing new data
print(type(fit.blueprint).__name__)

# The original model specification
print(fit.spec.model_type, fit.spec.engine)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Blueprint
linear_reg sklearn</div>

## Making Predictions

Call `.predict()` on a `ModelFit` with new data:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

predictions = fit.predict(test)
print(predictions.head())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          .pred
0  29693.378109
1  36612.768821
2  40815.438264
3  39847.577079
4  41118.133364</div>


![Prediction output formats: regression returns a .pred column with point predictions, classification returns .pred_class for labels and .pred_High/.pred_Low for probabilities](../images/ch06_prediction_output.png)

The result is always a DataFrame with a `.pred` column for regression. The Blueprint inside the `ModelFit` ensures that the test data is preprocessed identically to the training data.

The returned DataFrame always has the same number of rows as the input test data. If the model cannot produce predictions for some rows (e.g., due to missing predictor values), a warning is issued. This row-alignment guarantee simplifies downstream analysis --- you can always concatenate predictions with the original test data by index.

### Prediction Types

For regression models, the default prediction type is `"numeric"`, returning point predictions. Some models support additional types:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

# Point predictions (default)
preds = fit.predict(test, type="numeric")

# Confidence intervals (where supported: the statsmodels engine, not the default sklearn one)
ci_fit = linear_reg(engine="statsmodels").fit(train, "gas_demand ~ temperature + wind_speed + month")
ci = ci_fit.predict(test, type="conf_int")
print(ci.head(3).round(0))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     .pred  .pred_lower  .pred_upper
0  22863.0      21993.0      23732.0
1  28396.0      27057.0      29734.0
2  31737.0      30820.0      32655.0</div>

## Extracting Results

The `extract_outputs()` method returns the three-DataFrame pattern:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

fit = fit.evaluate(test)   # score the held-out days too
outputs, coefficients, stats = fit.extract_outputs()
print(outputs.shape, coefficients.shape, stats.shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(4018, 12) (3, 11) (31, 6)</div>

For a linear regression:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

# Coefficients with inference
print(coefficients[["variable", "coefficient", "std_error", "p_value"]].round(3))

# Model-level statistics
print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]].round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      variable  coefficient  std_error  p_value
0    Intercept    46865.955    646.583      0.0
1  temperature    -1361.156     29.942      0.0
2   wind_speed      145.505     39.585      0.0
    split     metric         value
1   train       rmse  12171.585616
2   train        mae   9946.283156
5   train  r_squared      0.410579
8    test       rmse  13990.545798
9    test        mae  11008.929565
12   test  r_squared      0.321609</div>


For a random forest, `coefficients` contains feature importances instead of regression coefficients. For SVMs and neural networks, the coefficients DataFrame may be empty or limited, since these models do not have easily interpretable parameters.

The uniformity of `extract_outputs()` means your downstream analysis code does not need to know which model produced the results. Whether you are processing a simple linear regression or a 500-tree XGBoost ensemble, the three-DataFrame structure is identical.

## Swapping Models

![Bar chart of test RMSE on Germany's gas demand for null_model (17,472), linear_reg (11,980), a ridge fit (11,980), rand_forest (10,295) and boost_tree (10,926).](../images/ch06_gas_model_comparison.png)

*Test RMSE of five specs fitted with `gas_demand ~ temperature + wind_speed + month` on the first 80% of Germany's days and scored on the last 20% (bundled CSV).*

The specification pattern makes model swapping a one-line change. Change one line, and the rest of your code remains identical:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

from py_parsnip.models.boost_tree import boost_tree

formula = "gas_demand ~ temperature + wind_speed + month"

# Compare three models with identical code
for name, spec in [("linear_reg", linear_reg()), ("rand_forest", rand_forest(trees=100)), ("boost_tree", boost_tree(trees=100))]:
    fit = spec.fit(train, formula).evaluate(test)
    outputs, coefs, stats = fit.extract_outputs()
    test_rmse = stats[(stats["metric"] == "rmse") & (stats["split"] == "test")]["value"].iloc[0]
    print(f"{name}: test RMSE = {test_rmse:.0f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">linear_reg: test RMSE = 11980
rand_forest: test RMSE = 10295
boost_tree: test RMSE = 10926</div>


This loop works because every model type follows the same `fit()` / `predict()` / `extract_outputs()` interface.

## Regularized Linear Regression

![Three panels of coefficient paths against a log penalty for ridge, elastic net and lasso on eight standardised gas-demand features. Ridge shrinks every path smoothly, lasso sets the weak ones exactly to zero first.](../images/ch06_gas_regularization_paths.png)

*Coefficients of `linear_reg(penalty=, mixture=)` on Germany's training days, with temperature, wind, two seasonal harmonics, two interaction terms and two pure-noise columns, all standardised.*

`linear_reg` supports Ridge, Lasso, and ElasticNet regression through the `penalty` and `mixture` parameters:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

# Ridge regression (L2 penalty only)
ridge = linear_reg(penalty=0.1, mixture=0.0)

# Lasso regression (L1 penalty only)
lasso = linear_reg(penalty=0.1, mixture=1.0)

# ElasticNet (blend of L1 and L2)
elastic = linear_reg(penalty=0.1, mixture=0.5)
```

The `mixture` parameter controls the blend: 0.0 is pure Ridge, 1.0 is pure Lasso, and values in between are ElasticNet.

## Time Series Models

Time series models use the **raw path** --- they receive the full DataFrame rather than a model matrix, because they need datetime indices and temporal ordering:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

from py_parsnip.models.arima_reg import arima_reg

# ARIMA(1,0,1) with a weekly seasonal period. The factory takes the orders as separate arguments.
spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=1, seasonal_period=7)
ts_train = train[["date", "gas_demand", "temperature"]]
ts_test = test[["date", "temperature"]].head(14)
fit = spec.fit(ts_train, "gas_demand ~ temperature")
preds = fit.predict(ts_test)
print(preds.head(3).round(0))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">              .pred
date               
2021-10-20  32291.0
2021-10-21  25681.0
2021-10-22  19408.0</div>

The formula still declares the outcome and predictors, but the engine handles datetime columns and temporal structure internally. The orders are factory arguments: `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma` and `seasonal_period`. There is no `order=(p, d, q)` tuple.

> **py-tidymodels Extra:** The dual-path architecture (standard vs. raw) is transparent to users. You use the same `fit()` and `predict()` API regardless of whether the model is cross-sectional or time series. The engine advertises which path it needs, and py-tidymodels routes accordingly.

## Null and Baseline Models

Before fitting a sophisticated model, always establish a baseline. The `null_model` predicts the training set mean for every observation:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

from py_parsnip.models.null_model import null_model

baseline = null_model()
baseline_fit = baseline.fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
baseline_preds = baseline_fit.predict(test)
b_stats = baseline_fit.extract_outputs()[2]
print(b_stats[(b_stats["metric"] == "rmse")][["split", "metric", "value"]].round(0))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   split metric         value
0  train   rmse  15853.835745
7   test   rmse  17472.259505</div>

Any real model should beat the null model. If it does not, something is wrong with your features or preprocessing.

For time series, the `naive_reg` model provides a more appropriate baseline:

```python
import pandas as pd
from py_rsample.initial_split import initial_time_split
from py_parsnip.models.naive_reg import naive_reg

# Reloads the Germany split. The block above is a different process.
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train[["date", "gas_demand"]]
ts_test = test[["date"]].head(14)

# Random walk baseline (predict the last observed value)
naive = naive_reg()
naive_fit = naive.fit(ts_train, "gas_demand ~ 1")

# Seasonal naive baseline (predict the value from one season ago)
seasonal = naive_reg(seasonal_period=7)  # Weekly seasonality
seasonal_fit = seasonal.fit(ts_train, "gas_demand ~ 1")
print(naive_fit.predict(ts_test[["date"]]).head(2).round(0).to_dict("list"))
print(seasonal_fit.predict(ts_test[["date"]]).head(2).round(0).to_dict("list"))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'.pred': [16316.0, 16316.0]}
{'.pred': [26826.0, 27540.0]}</div>

Always compare your model's metrics to the baseline. A MASE value above 1.0 means your model is worse than the naive forecast.

## Practical Example: Germany Gas Demand

Putting it all together on the Germany series:

```python
# standalone setup so this block runs alone
import pandas as pd
import numpy as np
from py_rsample.initial_split import initial_time_split
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
import warnings
warnings.filterwarnings("ignore")
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month.astype(int)
split = initial_time_split(de, prop=0.8)
train, test = split.training(), split.testing()
ts_train = train
fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
outputs, coefficients, stats = fit.extract_outputs()
predictions = fit.predict(test)

formula = "gas_demand ~ temperature + wind_speed + month"

# Fit and compare models on the held-out days
results = []
for name, spec in [
    ("Null", null_model()),
    ("Linear", linear_reg()),
    ("Ridge", linear_reg(penalty=0.01, mixture=0.0)),
    ("Forest", rand_forest(trees=200)),
    ("Boost", boost_tree(trees=200, tree_depth=6)),
]:
    fit = spec.fit(train, formula).evaluate(test)
    outputs, coefs, stats = fit.extract_outputs()
    test_rmse = stats[(stats["metric"] == "rmse") & (stats["split"] == "test")]["value"].iloc[0]
    results.append({"model": name, "test_rmse": test_rmse})

comparison = pd.DataFrame(results).sort_values("test_rmse")
print(comparison.round(0))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    model  test_rmse
3  Forest    10281.0
4   Boost    11259.0
2   Ridge    11980.0
1  Linear    11980.0
0    Null    17472.0</div>


## Glance and augment

`glance` returns one row of model-level statistics. `augment` returns the rows it scored with `.pred` and `.resid` added. Omit `new_data` and it scores the training frame stored on the fit. The input frame is not modified. Both functions accept a `ModelFit` or a `WorkflowFit`. See [Parity API homes](../parity-homes.md).

<!-- wave-e-example -->
```python
import pandas as pd
from py_parsnip import augment, glance, linear_reg

frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 3.0, 5.0, 7.0]})
fit = linear_reg().fit(frame, "y ~ x")
print(glance(fit)[["r.squared", "nobs"]].round(3).to_string(index=False))
print(augment(fit)[[".pred", ".resid"]].round(2).to_string(index=False))
print(augment(fit, frame.iloc[:2])[".pred"].round(2).tolist())
```

The printed `r.squared` is 0.98 on 4 observations. In-sample `.pred` is 1.7, 3.4, 5.1, 6.8. The two-row call returns the first two of those fitted values.

A Chronos fit stores no finite in-sample reconstruction. `augment` on that training frame leaves `.pred` and `.resid` missing instead of forecasting the context. Any other window still goes through `predict`. [Chapter 35](21-time-series-forecasting.md#chronos-2-optional-extra) builds the spec.

## Summary

Model specifications in py-parsnip are immutable descriptions of model type, hyperparameters, engine, and mode. The engine abstraction lets you swap computation backends (scikit-learn, XGBoost, LightGBM, statsmodels, Prophet) without changing your pipeline code. Fitting uses `spec.fit(train, formula)` (data first), predictions use `fit.predict(test)`, and results use `fit.extract_outputs()`. The same interface works across all 65 model types and every registered engine --- 71 by default, 75 once `py_bayes.engines` is imported (see "Available Models" above for why the count is import-order-sensitive).

## Exercises

1. **Engine Swap**: Fit a `boost_tree()` model using the `"xgboost"` engine and then the `"lightgbm"` engine on the same formula and data. Compare RMSE and training time. Are the predictions similar?

2. **Regularization Sweep**: Fit `linear_reg()` with `penalty` values of 0.001, 0.01, 0.1, and 1.0 (all with `mixture=0.0` for Ridge). Plot RMSE vs. penalty. What value gives the best performance?

3. **Model Coefficients**: Fit both `linear_reg()` and `rand_forest()` on the Germany training days. Compare the `coefficients` DataFrame from each. What does "variable importance" mean for a random forest, and how does it relate to regression coefficients?

4. **Classification Mode**: Using `rand_forest(...).set_mode("classification")`, fit a model that predicts a binary outcome (e.g., whether demand is above its training median, as in the classification example above). Extract predictions with `type="class"` and `type="prob"`. What is the structure of each output? Chapter 7 is the full classification workflow (live yardstick names `f_meas` / `roc_auc`).

5. **Immutability Test**: Create a model specification and try to modify one of its attributes after creation. What happens? Why is this behavior desirable?
