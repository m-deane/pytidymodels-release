# Core Concepts

## Architecture Overview

py-tidymodels follows a layered architecture inspired by R's tidymodels ecosystem:

*[Figure not in source tree: architecture.png]*
!!! note

    Architecture diagram coming soon. See **index** for the full package reference.
### Layer 1: py-hardhat

**Purpose**: Low-level data preprocessing abstraction

**Key Components**:

* **Blueprint**: Immutable preprocessing metadata (formula, factor levels, column order)
* **MoldedData**: Preprocessed data ready for modeling (predictors, outcomes, extras)
* **mold()**: Formula → model matrix conversion (training phase)
* **forge()**: Apply blueprint to new data (prediction phase)

**Why It Matters**: Ensures consistent transformations between training and prediction. The same categorical encodings, column order, and transformations are applied to test data.

### Layer 2: py-parsnip

**Purpose**: Unified model specification interface

**Key Design Patterns**:

1. **Immutable Specifications**: ModelSpec is a frozen dataclass
2. **Registry-Based Engines**: Decorator pattern for engine registration
3. **Dual-Path Preprocessing**: Standard vs Raw data handling
4. **Standardized Outputs**: Three-DataFrame pattern

**Models Available**: 53 production-ready models across 15 categories

### Layer 3: py-rsample

**Purpose**: Train/test splitting and cross-validation

**Features**:

* Time series splits with period parsing
* K-fold cross-validation with stratification
* Rolling and expanding window CV
* Explicit date range support

### Layer 4-8: Higher-Level Tools

* **py-workflows**: Compose preprocessing + model + postprocessing
* **py-recipes**: 138 preprocessing steps across 70 step files for feature engineering
* **py-yardstick**: 25 predictive metrics plus 4 diagnostic tests
* **py-tune**: 7 hyperparameter optimization methods (grid, random, racing, simulated annealing, Bayesian)
* **py-workflowsets**: Multi-model comparison

### Additional Packages

* **py-visualize**: Interactive Plotly visualizations
* **py-stacks**: Model ensembling via stacking
* **py-bayes**: Bayesian modeling with PyMC (linear, hierarchical, Poisson, logistic)
* **py-interpret**: SHAP-based model interpretability
* **py-backtest**: Vintage data backtesting and point-in-time CV
* **py-mlflow**: MLflow experiment tracking, model registry, and deployment
* **py-story**: Model storytelling and stakeholder-friendly reporting
* **py-reconcile**: Hierarchical time series reconciliation (5 methods)
* **py-causal**: Causal inference with causal forest (econml)
* **py-mcp**: Model Context Protocol server for AI tool integration

## Key Design Principles

### Immutability

Model specifications are immutable to prevent side effects:

```python
from py_parsnip import linear_reg

spec = linear_reg(penalty=0.1)

# Create new spec instead of modifying
new_spec = spec.set_args(penalty=0.2)

# Original spec unchanged
assert spec.args["penalty"] == 0.1
assert new_spec.args["penalty"] == 0.2
print(spec.args["penalty"], new_spec.args["penalty"])
```

### Composability

Components can be combined in flexible ways:

```python
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())

rec = recipe().step_normalize().step_dummy(["category"])
wf = workflow().add_recipe(rec).add_model(linear_reg())
print(wf)
```

### Method Chaining

Fluent interfaces enable readable pipelines:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 30
train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
train["y"] = train["x1"] + 0.4 * train["x2"] + rng.normal(scale=0.1, size=n)
test = train.copy()
test["y"] = test["x1"] + 0.4 * test["x2"] + rng.normal(scale=0.1, size=n)

outputs, coefs, stats = (
    workflow()
    .add_formula("y ~ .")
    .add_model(linear_reg())
    .fit(train)
    .evaluate(test, inplace=True)
    .extract_outputs()
)
print(outputs.shape, stats.loc[stats["metric"] == "rmse", "value"].tolist())
```

### Standardized Outputs

All models return three DataFrames:

1. **Outputs**: Observation-level results (actuals, fitted, residuals)
2. **Coefficients**: Model parameters with statistical inference
3. **Stats**: Model-level metrics and diagnostics

This consistency makes it easy to compare models and visualize results.

## Data Flow

### Training Flow

```text
Raw Data → mold() → MoldedData → Engine.fit() → ModelFit
             ↓
         Blueprint (saved for prediction)
```

### Prediction Flow

```text
New Data → forge(blueprint) → Transformed Data → Engine.predict() → Predictions
```

The blueprint ensures test data gets the same transformations as training data.

## Working with Formulas

### Basic Formulas

```python
# Simple formula
"y ~ x1 + x2"

# All predictors
"y ~ ."

# Interactions
"y ~ x1 + x2 + I(x1*x2)"

# Polynomials
"y ~ x1 + I(x1**2) + I(x1**3)"
```

### Categorical Variables

Automatically one-hot encoded:

```python
import numpy as np
import pandas as pd
from py_hardhat import mold

rng = np.random.default_rng(0)
data = pd.DataFrame(
    {
        "category": np.array(["A", "B", "C"] * 8),
        "y": rng.normal(size=24),
    }
)
molded = mold("y ~ category", data)
print(molded.predictors.columns.tolist())
```

## Working with Recipes

### Recipe Workflow

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 24
train = pd.DataFrame(
    {
        "x1": rng.normal(size=n),
        "cat": np.array(["A", "B"] * (n // 2)),
        "y": rng.normal(size=n),
    }
)
test = train.copy()
rec = recipe("y ~ .", train).step_normalize(["x1"]).step_dummy(["cat"])
rec_prepped = rec.prep(train)
train_processed = rec_prepped.bake(train)
test_processed = rec_prepped.bake(test)
print(train_processed.shape, test_processed.shape)
```

### Why prep/bake?

* **prep()**: Learns parameters from training data (means, std devs, factor levels)
* **bake()**: Applies learned parameters to any data (train or test)
* This prevents data leakage - test data never influences preprocessing parameters

## Time Series Considerations

### Date Column Handling

Time series models need special handling:

```python
from py_parsnip import prophet_reg

spec = prophet_reg()
spec = spec.set_args(date_col="date")
print(spec.model_type, spec.date_col)
```

### Raw vs Standard Path

* **Standard Path**: Uses mold/forge (linear models, tree models)
* **Raw Path**: Bypasses mold/forge (Prophet, ARIMA)

Raw path is needed when datetime columns cause issues with formulaic's categorical encoding.

## Panel/Grouped Modeling

### Nested Approach

Fit separate model per group:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 32
data = pd.DataFrame(
    {
        "x": rng.normal(size=n),
        "store_id": ["A"] * 16 + ["B"] * 16,
    }
)
data["y"] = data["x"] + np.where(data["store_id"] == "A", 1.0, -1.0)
wf = workflow().add_formula("y ~ x").add_model(linear_reg())
nested_fit = wf.fit_nested(data, group_col="store_id", min_group_size=12)
print(sorted(nested_fit.group_fits))
```

### Global Approach

Single model with group as feature:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 32
data = pd.DataFrame(
    {
        "x": rng.normal(size=n),
        "store_id": ["A"] * 16 + ["B"] * 16,
    }
)
data["y"] = data["x"] + rng.normal(scale=0.1, size=n)
wf = workflow().add_formula("y ~ x").add_model(linear_reg())
global_fit = wf.fit_global(data, group_col="store_id")
print(type(global_fit).__name__)
```

### When to Use Each

* **Nested**: Groups have different patterns (e.g., premium vs budget stores)
* **Global**: Groups share patterns, or limited data per group

## Conformal Prediction

Distribution-free prediction intervals with finite-sample coverage guarantees:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 36
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
data["y"] = data["x1"] + 0.3 * data["x2"] + rng.normal(scale=0.1, size=n)
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)

# alpha=0.2 keeps the calibration set above mapie's sample floor on this short frame.
# The same call accepts alpha=0.05 when the calibration set is longer than 1/alpha.
conformal_preds = fit.conformal_predict(data, alpha=0.2, method="split")
print(conformal_preds.columns.tolist())
outputs, coefs, stats = fit.extract_outputs()
print(stats.loc[stats["metric"] == "rmse", "value"].tolist())
```

## Bayesian Modeling

PyMC integration for probabilistic inference:

```python
import py_bayes  # registers the PyMC engines (needs the [bayes] extra)
from py_parsnip import linear_reg
# Priors are string specs parsed by py_bayes.priors.parse_prior, e.g. "normal(0, 10)"

# Bayesian linear regression with custom priors
spec = linear_reg().set_engine("pymc",
    prior_intercept="normal(0, 10)",
    prior_coefs="student_t(3, 0, 2.5)",
    prior_sigma="half_cauchy(5)"
)

# Hierarchical models with partial pooling
hier_spec = linear_reg().set_engine("pymc_hierarchical", group_col='store_id')
```

## Model Interpretability

SHAP-based model explanations:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(0)
n = 30
data = pd.DataFrame(
    {
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    }
)
data["y"] = data["x1"] + 0.2 * data["x2"] + rng.normal(scale=0.1, size=n)
fit = linear_reg().fit(data, "y ~ x1 + x2")
try:
    shap_values = fit.explain(data)
    print(shap_values.head())
    fit.explain_plot(data, plot_type="summary", max_display=5)
    fit.explain_plot(data, plot_type="waterfall", observation_id=0)
    fit.explain_plot(data, plot_type="force", observation_id=0)
    fit.explain_plot(data, plot_type="dependence", feature="x1")
    fit.explain_plot(data, plot_type="temporal", show=False)
except ImportError as exc:
    print(exc)
```

## Next Steps

* [recipes](recipes.md) - Master feature engineering
* [time series](time_series.md) - Deep dive into time series
* [workflows](workflows.md) - Build complex pipelines
* [bayesian](bayesian.md) - Bayesian modeling with PyMC
* [interpretability](interpretability.md) - Model explanations with SHAP
* [conformal](conformal.md) - Conformal prediction intervals
* [parsnip](../api/parsnip.md) - 78 model spec files (77 active, and the deprecated sarimax_reg)
