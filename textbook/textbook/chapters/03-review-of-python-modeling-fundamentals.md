# Chapter 3: Review of Python Modeling Fundamentals

## Learning Objectives

- Write formulas using the `"y ~ x1 + x2"` syntax for specifying model relationships
- Understand the mold/forge preprocessing pipeline that converts formulas into model matrices
- Use `extract_outputs()` to retrieve the standardized three-DataFrame output pattern
- Compare the scikit-learn and statsmodels modeling APIs and how py-tidymodels unifies them

![Style A: mold() learns a Blueprint on train; forge(new_data, blueprint) applies it. Arg order is new_data first.](../images/style-a/sa_ch03_mold_forge.png)

## Formulas: Declaring Model Relationships

In py-tidymodels, a **formula** declares the relationship between a target variable (outcome) and predictor variables. Formulas are strings that follow R-style syntax:

```python
import pandas as pd
import numpy as np

gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)

formulas = {
    "explicit": "gas_demand ~ temperature + wind_speed",
    "dot": "gas_demand ~ .",                                   # all columns except the target (and datetime columns)
    "interaction": "gas_demand ~ temperature + wind_speed + I(temperature*wind_speed)",
    "polynomial": "gas_demand ~ temperature + I(temperature**2)",
    "arithmetic": "gas_demand ~ I(temperature + wind_speed)",
}
for name, f in formulas.items():
    print(f"{name:12s} {f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">explicit     gas_demand ~ temperature + wind_speed
dot          gas_demand ~ .
interaction  gas_demand ~ temperature + wind_speed + I(temperature*wind_speed)
polynomial   gas_demand ~ temperature + I(temperature**2)
arithmetic   gas_demand ~ I(temperature + wind_speed)</div>

The formula serves two purposes. First, it **declares** which column is the outcome and which are predictors. Second, it **drives preprocessing**: categorical columns are automatically dummy-encoded, and the dot notation automatically excludes datetime columns.

### The `~` Operator

The tilde (`~`) separates the outcome (left side) from the predictors (right side). The `+` operator adds terms. The `.` on the right side means "all other columns":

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

from py_hardhat.mold import mold
from py_rsample.initial_split import initial_time_split

split = initial_time_split(de, prop=0.8)   # first 80 percent of days train, the last 20 percent test
train, test = split.training(), split.testing()

# Explicit formula
molded = mold("gas_demand ~ temperature + wind_speed", data=train)
print(molded.predictors.columns.tolist())

# Dot notation --- all columns except gas_demand (`- country` removes the label; the date column is excluded automatically)
molded_dot = mold("gas_demand ~ . - country", data=train)
print(molded_dot.predictors.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['Intercept', 'temperature', 'wind_speed']
['Intercept', 'temperature', 'wind_speed']</div>

### The `I()` Wrapper

For inline transformations, wrap expressions in `I()`:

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

for f in ["gas_demand ~ temperature + I(temperature**2)",       # Quadratic term
          "gas_demand ~ I(temperature * wind_speed)",            # Interaction product
          "gas_demand ~ I(temperature + wind_speed)"]:           # Sum of two columns
    cols = mold(f, data=train).predictors.columns.tolist()
    print(f, "->", cols)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">gas_demand ~ temperature + I(temperature**2) -&gt; ['Intercept', 'temperature', 'I(temperature ** 2)']
gas_demand ~ I(temperature * wind_speed) -&gt; ['Intercept', 'I(temperature * wind_speed)']
gas_demand ~ I(temperature + wind_speed) -&gt; ['Intercept', 'I(temperature + wind_speed)']</div>

Without `I()`, Python's operators (`*`, `**`, `+`) would be interpreted as formula operators rather than arithmetic.

> **Coming from R?** The formula syntax is nearly identical to R. `y ~ .` works the same way. `I()` serves the same purpose as in R formulas. The implementation uses the `formulaic` library, which provides R-compatible formula parsing.

## What `mold()` will evaluate

![Style A: a formula passes check_formula_expressions, then mold() builds the blueprint. A column method such as x.shift(1) is refused.](../images/style-a/sa_ch03_formula_guard.png)

*Look at the middle box. `mold()` runs that check before formulaic evaluates anything.*

`mold()`, and therefore `ModelSpec.fit` and `Workflow.fit`, call `check_formula_expressions()` first. Columns, numbers, arithmetic, formulaic transforms (`I()`, `log()`, `C()`) and `np.log` go through. A method on a column does not.

```python
import pandas as pd
from py_hardhat.mold import mold
from py_hardhat.formula_safety import UnsafeFormulaError

df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 4.0, 8.0]})
print(list(mold("y ~ np.log(x)", data=df).predictors.columns))
try:
    mold("y ~ x.shift(1)", data=df)
except UnsafeFormulaError as exc:
    print(type(exc).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['Intercept', 'np.log(x)']
UnsafeFormulaError</div>

`UnsafeFormulaError` is a `ValueError`, so an existing `except ValueError` around `fit()` still catches it.

A formula you wrote yourself can skip the check on the current thread. `allow_unsafe_formulas()` is a context variable. Other threads and loky workers do not see it, so keep `n_jobs=1` inside the block.

```python
import warnings
import pandas as pd
from py_hardhat.mold import mold
from py_hardhat.formula_safety import allow_unsafe_formulas, validate_formula

warnings.filterwarnings("ignore", category=UserWarning)
df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 4.0, 8.0]})
try:
    validate_formula("y ~ I(x**2)", ["y", "x"])
except ValueError:
    print("validate_formula refuses I()")
with allow_unsafe_formulas():
    cols = list(mold("y ~ x.shift(1)", data=df).predictors.columns)
print(cols)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">validate_formula refuses I()
['Intercept', 'x.shift(1)']</div>

Dashboard and MCP input use `validate_formula()` (and `check_formula()`). That allow-list also refuses `I()`, which `check_formula_expressions()` still permits. Use the strict pair on a formula that came from a user. Use `check_formula_expressions()` for a formula in your own script.

## The Mold/Forge Pipeline

```mermaid
graph LR
    subgraph "Training Phase"
        T[Training Data] --> M[mold]
        M --> BP[Blueprint]
        M --> MD[Model Matrix]
    end
    subgraph "Prediction Phase"
        N[New Data] --> F[forge]
        BP --> F
        F --> PM[Preprocessed Matrix]
    end
    style BP fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style M fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style F fill:#16304D,stroke:#59A8F0,color:#E6EDF7
```

Under the hood, every py-tidymodels workflow uses a two-phase preprocessing pipeline:

1. **mold()** (training phase): Parses the formula, converts the training data into a model matrix, and creates a **Blueprint** --- an immutable record of how the transformation was done.
2. **forge()** (prediction phase): Applies the same Blueprint to new data, ensuring column alignment, encoding consistency, and proper handling of unseen categorical levels.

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

from py_hardhat.forge import forge

# Three countries give us a categorical predictor to look at
three = gas[gas["country"].isin(["Germany", "France", "Italy"])]

# Training phase: create the model matrix and blueprint
molded = mold("gas_demand ~ temperature + country", data=three)
print(molded.predictors.columns.tolist())   # country is dummy-encoded; one level is the reference
print(molded.predictors.shape, molded.outcomes.shape)

# Prediction phase: apply the same transformation to new data
new = gas[gas["country"].isin(["Germany", "Italy"])].head(4)
forged = forge(new, blueprint=molded.blueprint)
print(forged.predictors.columns.tolist() == molded.predictors.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['Intercept', 'temperature', 'country[T.Germany]', 'country[T.Italy]']
(12054, 4) (12054, 1)
True</div>

![Blueprint contents: an immutable record storing formula, factor levels, column order, outcome column, and column types](../images/ch03_blueprint_contents.png)

### Why Blueprints Matter

The Blueprint ensures that test data is transformed *exactly* like training data:

- If `country` had values `["France", "Germany", "Italy"]` in training, the Blueprint creates dummy columns for exactly those levels. The example above forges rows for Germany and Italy only, yet the output still has the same columns as training.
- Column order is preserved identically between train and test.
- Numeric columns that were present in training must be present in test data.

This eliminates an entire class of bugs where train and test data have mismatched columns.

### When You Do Not Call Mold/Forge Directly

In practice, you rarely call `mold()` and `forge()` yourself. The `Workflow` class calls them internally when you use `add_formula()`:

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

from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

wf = (
    workflow()
    .add_formula("gas_demand ~ temperature + wind_speed")
    .add_model(linear_reg())
)

wf_fit = wf.fit(train)         # Calls mold() internally
preds = wf_fit.predict(test)   # Calls forge() internally
print(preds.head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          .pred
0  29693.378109
1  36612.768821
2  40815.438264</div>

You only need `mold()` and `forge()` directly when working with raw `ModelSpec` objects outside a workflow.

## Fitting Models Directly

Before introducing workflows (Chapter 8), let us see how to fit a model using py-parsnip's `ModelSpec` directly:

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

# Step 1: Specify the model
spec = linear_reg()

# Step 2: Fit with a formula and data
fit = spec.fit(train, "gas_demand ~ temperature + wind_speed")

# Step 3: Predict on new data
predictions = fit.predict(test)   # a DataFrame with a ".pred" column
print(predictions.head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          .pred
0  29693.378109
1  36612.768821
2  40815.438264</div>

The `fit()` method calls `mold()` internally, creating the model matrix and storing the Blueprint. The `predict()` method calls `forge()` on the new data before passing it to the engine.

### The ModelFit Object

After fitting, you get a `ModelFit` object that wraps the fitted engine, the blueprint, and metadata:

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

# The model specification that created this fit
print(fit.spec.model_type, fit.spec.engine)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Blueprint
linear_reg sklearn</div>

## The Three-DataFrame Output Pattern

![The three-DataFrame output pattern: outputs (observation-level actuals, forecast, residuals), coefficients (variable, coefficient, std_error, p_value), and stats (metric, value)](../images/ch03_three_dataframe_output.png)

Every fitted model in py-tidymodels returns results in a standardized three-DataFrame format via `extract_outputs()`:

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

fit = fit.evaluate(test)   # also score the held-out days
outputs, coefficients, stats = fit.extract_outputs()
print(outputs.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'actuals', 'fitted', 'forecast', 'residuals', 'split', 'model', 'model_group_name', 'group', 'leverage', 'cooks_d', 'student_resid']</div>

**1. Outputs** --- observation-level data:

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

print(outputs[["date", "actuals", "fitted", "forecast", "residuals", "split"]].iloc[[0, 1, -1]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">           date       actuals        fitted      forecast     residuals  split
0    2013-01-01  53125.284431  42761.411949  53125.284431  10363.872482  train
1    2013-01-02  47852.935343  44361.469729  47852.935343   3491.465614  train
4017 2024-01-01  68189.913498  42400.945508  68189.913498  25788.967990   test</div>

- `actuals`: true values
- `fitted`: the model's prediction for every row, train and test
- `forecast`: the actual where one exists, the prediction where it does not (so it equals `actuals` on every row above, and only differs on future dates with no actual); plot this one as a single continuous line
- `leverage`, `cooks_d`, `student_resid`: influence diagnostics, added to the end of the `linear_reg` output
- `residuals`: actuals minus prediction
- `split`: "train" or "test"

**2. Coefficients** --- model parameters:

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

print(coefficients[["variable", "coefficient", "std_error", "p_value"]].round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      variable  coefficient  std_error  p_value
0    Intercept    46865.955    646.583      0.0
1  temperature    -1361.156     29.942      0.0
2   wind_speed      145.505     39.585      0.0</div>

For models with inference (linear regression, ARIMA), this includes standard errors, p-values, and confidence intervals. Temperature has a negative coefficient: each extra degree lowers German demand. For tree-based models, it contains feature importances.

**3. Stats** --- model-level summary metrics:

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

print(stats[stats["metric"].isin(["rmse", "mae", "r_squared"])][["split", "metric", "value"]].round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    split     metric         value
1   train       rmse  12171.585616
2   train        mae   9946.283156
5   train  r_squared      0.410579
8    test       rmse  13990.545798
9    test        mae  11008.929565
12   test  r_squared      0.321609</div>

> **py-tidymodels Extra:** The three-DataFrame pattern is unique to py-tidymodels. Neither scikit-learn nor R's tidymodels has a standardized extraction interface. This makes it trivial to compare outputs across different model types.

## Two Modeling Ecosystems Unified

![py-tidymodels unifies scikit-learn and statsmodels under one consistent API: spec.fit(data, formula), fit.predict(test), fit.extract_outputs()](../images/ch03_unified_api.png)

Python has two major modeling ecosystems with fundamentally different APIs. py-tidymodels wraps both.

### scikit-learn

scikit-learn uses an object-oriented API with `fit()` and `predict()` methods on estimator objects:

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

# Raw scikit-learn
from sklearn.linear_model import LinearRegression

X_train, y_train = train[["temperature", "wind_speed"]], train["gas_demand"]
X_test = test[["temperature", "wind_speed"]]
model = LinearRegression()
model.fit(X_train, y_train)          # X and y are separate
sk_predictions = model.predict(X_test)  # Returns numpy array
print(type(sk_predictions).__name__, sk_predictions[:2].round(1))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ndarray [29693.4 36612.8]</div>

Key characteristics: separate X and y, numpy arrays, no formula support, no automatic categorical encoding.

### statsmodels

statsmodels uses a formula-based API inspired by R:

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

# Raw statsmodels
import statsmodels.api as sm

sm_model = sm.OLS.from_formula("gas_demand ~ temperature + wind_speed", data=train)
result = sm_model.fit()
sm_predictions = result.predict(test)   # Returns pandas Series
print(type(sm_predictions).__name__, sm_predictions.iloc[:2].round(1).tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Series [29693.4, 36612.8]</div>

Key characteristics: formula support, pandas integration, inference statistics (p-values, CIs), but different API for each model type.

### The py-tidymodels Unification

py-tidymodels provides one interface for both ecosystems:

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

from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.arima_reg import arima_reg

# All three use the same API, regardless of the underlying engine
specs = {
    "linear_reg": linear_reg(),
    "rand_forest": rand_forest(trees=100),
    "arima_reg": arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=1),
}
for name, spec in specs.items():
    f = spec.fit(train[["date", "gas_demand", "temperature", "wind_speed"]], "gas_demand ~ temperature + wind_speed")
    p = f.predict(test[["date", "temperature", "wind_speed"]])
    outputs, coefs, stats = f.extract_outputs()
    print(name, p.shape, outputs.shape, stats.shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">linear_reg (804, 1) (3214, 12) (25, 6)
rand_forest (804, 1) (3214, 9) (22, 6)
arima_reg (804, 1) (3214, 9) (24, 6)</div>

The same `fit()`, `predict()`, and `extract_outputs()` calls work whether the engine is scikit-learn, statsmodels, XGBoost, Prophet, or any other supported backend.

### Why Unification Matters

Without py-tidymodels, comparing a linear regression (statsmodels) to a random forest (scikit-learn) to an ARIMA (statsmodels) requires three different APIs, three different ways to extract coefficients, three different prediction call signatures, and three different approaches to handling categorical variables. The cognitive overhead grows linearly with the number of models you want to compare.

With py-tidymodels, you write the comparison loop once. The loop over `specs` above is not a simplification for the textbook --- it is how you actually work. The abstraction pays for itself the moment you compare two models.

## Evaluating a Fit

After fitting, you can evaluate predictions against actual values using py-yardstick metrics:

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

from py_yardstick.metrics import rmse, mae, r_squared, metric_set

# Single metric
print(rmse(test["gas_demand"], predictions[".pred"]))

# Multiple metrics at once
metrics = metric_set(rmse, mae, r_squared)
results = metrics(test["gas_demand"], predictions[".pred"])   # DataFrame with columns: metric, value
print(results.round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  metric         value
0   rmse  13990.545798
      metric      value
0       rmse  13990.546
1        mae  11008.930
2  r_squared      0.322</div>

Or use the `evaluate()` method on a `ModelFit`:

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

eval_fit = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed").evaluate(test)
print(eval_fit.extract_outputs()[2][["split", "metric", "value"]].round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    split                metric                                  value
0           inference_available                                   True
1   train                  rmse                           12171.585616
2   train                   mae                            9946.283156
3   train                  mape                              35.449914
4   train                 smape                              30.462903
5   train             r_squared                               0.410579
6   train                   mda                              53.314659
7   train         adj_r_squared                               0.410212
8    test                  rmse                           13990.545798
9    test                   mae                           11008.929565
10   test                  mape                               30.93533
11   test                 smape                              30.266631
12   test             r_squared                               0.321609
13   test                   mda                              54.296389
14  train         durbin_watson                               0.821967
15  train     shapiro_wilk_stat                               0.983478
16  train        shapiro_wilk_p                                    0.0
17  train        ljung_box_stat                           10418.679358
18  train           ljung_box_p                                    0.0
19  train    breusch_pagan_stat                               75.72605
20  train       breusch_pagan_p                                    0.0
21  train            white_stat                             152.917963
22  train               white_p                                    0.0
23  train  goldfeld_quandt_stat                               1.147586
24  train     goldfeld_quandt_p                               0.002933
25                      formula  gas_demand ~ temperature + wind_speed
26                   model_type                             linear_reg
27                  model_class                       LinearRegression
28  train           n_obs_train                                   3214
29  train      train_start_date          2013-01-01T00:00:00.000000000
30  train        train_end_date          2021-10-19T00:00:00.000000000</div>

## A Note on Categorical Variables in Formulas

When a formula includes a categorical column (dtype `object` or `category`), `mold()` automatically creates dummy (one-hot) variables. If `country` has levels `["France", "Germany", "Italy"]`, the model matrix contains columns `country[T.Germany]` and `country[T.Italy]` (see the `mold()` output above). One level, France, is dropped as the reference category to avoid perfect multicollinearity.

This is important because it means you do not need to manually call `pd.get_dummies()` or `OneHotEncoder` before modeling. The formula handles it. And because the Blueprint records which levels were present in training, prediction on new data with unseen levels is handled gracefully.

**Datetime columns** are automatically excluded from formulas when you use dot notation (`"y ~ ."`). This prevents the formula parser from attempting to encode a datetime as a numeric or categorical variable. To extract features from datetime columns, use recipe steps like `step_date()`, `step_fourier()`, or `step_holiday()`.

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

# Datetime columns are excluded from "." automatically: date is not a predictor here
m = mold("gas_demand ~ . - country", data=train)
print("date" in m.predictors.columns, m.predictors.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">False ['Intercept', 'temperature', 'wind_speed', 'month']</div>

## Dual-Path Architecture

```mermaid
graph TD
    subgraph "Standard Path"
        direction LR
        S1[mold] --> S2[fit] --> S3[forge] --> S4[predict]
    end
    subgraph "Raw Path &#40;Time Series&#41;"
        direction LR
        R1[fit_raw] --> R2[predict_raw]
    end
    style S1 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style S2 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style S3 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style S4 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style R1 fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
    style R2 fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
```

py-tidymodels uses two internal paths for fitting models:

1. **Standard path** (mold/forge): For cross-sectional models (linear regression, random forest, etc.). The formula creates a model matrix, and the engine receives numpy arrays.

2. **Raw path** (fit_raw/predict_raw): For time series models (ARIMA, Prophet, ETS, etc.). The engine receives the full DataFrame including datetime indices, because time series models need temporal structure that model matrices destroy.

You do not choose the path --- it is selected automatically based on the engine. When an engine implements `fit_raw()`, the raw path is used. Otherwise, the standard path applies.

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

# Standard path (automatic)
fit_lr = linear_reg().fit(train, "gas_demand ~ temperature + wind_speed")

# Raw path (automatic for time series): the engine sees the date column
fit_arima = arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=1).fit(
    train[["date", "gas_demand"]], "gas_demand ~ 1"
)
print(fit_lr.predict(test).shape, fit_arima.predict(test[["date"]]).shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(804, 1) (804, 1)</div>

> **Coming from R?** R's parsnip does not have a formal dual-path architecture. Time series models in R's modeltime use a different set of functions entirely. py-tidymodels unifies both under the same `fit()` / `predict()` API, with path selection happening internally.

## Putting It Together: A Complete Example

Here is a complete modeling workflow using only the fundamentals from this chapter. It uses the core `ModelSpec` and formula-based fitting, with no recipes and no workflows:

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

from py_rsample.initial_split import initial_time_split
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest

# Load data
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
de = gas[gas["country"] == "Germany"].sort_values("date").reset_index(drop=True)
de["month"] = de["date"].dt.month

# Split: the last 20 percent of days are the test set
split = initial_time_split(de, prop=0.8)
train = split.training()
test = split.testing()

# Formula
formula = "gas_demand ~ temperature + wind_speed + month"

# Fit two models (data first, formula second)
lr_fit = linear_reg().fit(train, formula).evaluate(test)
rf_fit = rand_forest(trees=200).fit(train, formula).evaluate(test)

# Compare via extract_outputs
for name, fit in [("Linear", lr_fit), ("Forest", rf_fit)]:
    outputs, coefs, stats = fit.extract_outputs()
    print(f"\n{name}:")
    print(stats[stats["metric"].isin(["rmse", "r_squared"])][["split", "metric", "value"]].round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">
Linear:
    split     metric        value
1   train       rmse  9816.591345
5   train  r_squared     0.616599
8    test       rmse  11979.79356
12   test  r_squared     0.502596

Forest:
    split     metric         value
0   train       rmse   4864.688323
4   train  r_squared      0.905845
7    test       rmse  10281.389319
11   test  r_squared      0.633635</div>



This pattern --- specify, fit, extract --- is the foundation that workflows, recipes, and tuning all build upon. Understanding it makes the rest of the book easier to follow.

## Summary

Formulas declare model relationships with the `"y ~ x1 + x2"` syntax. The mold/forge pipeline converts formulas into model matrices with consistent columns. The three-DataFrame output pattern (`extract_outputs()`) provides a standardized interface for extracting observation-level results, model parameters, and summary statistics from any fitted model. py-tidymodels unifies scikit-learn's array-based API and statsmodels' formula-based API behind a single, consistent interface.

## Exercises

1. **Formula Practice**: Write formulas for the following relationships: (a) gas demand as a function of all available predictors, (b) gas demand as a function of temperature and its square, (c) gas demand as a function of temperature, wind speed, and their interaction.

2. **Mold/Forge**: Use `mold()` on the three-country panel to create a model matrix from a formula with `country` as the categorical variable. Inspect the resulting `molded.predictors` to see the dummy-encoded columns. Then use `forge()` on new data and verify the columns match.

3. **Three-DataFrame Pattern**: Fit a `linear_reg()` model on Germany's training days. Call `extract_outputs()` and examine all three DataFrames. What information is in each? How do the `outputs` change when you pass test data via `evaluate()`?

4. **Model Comparison**: Fit both `linear_reg()` and `rand_forest()` on the same formula and data. Extract the `stats` DataFrame from each. Which model has lower RMSE? Which has a `coefficients` DataFrame with more interpretable content?
