# Complete py_tune Hyperparameter Tuning Reference

**py-tidymodels Hyperparameter Optimization Guide**

*Last Updated: 2026-12-04 | Library Version: v1.1.0 — 1028 test files under `tests/`, 78 model specs, 99 engines, 184 recipe step methods*

---

## Table of Contents

1. [Overview](#overview)
2. [Core Classes and Functions](#core-classes-and-functions)
3. [Parameter Marking](#parameter-marking)
4. [Grid Generation](#grid-generation)
5. [Tuning Functions](#tuning-functions)
   - [tune_grid()](#tune_grid---grid-search-with-cross-validation)
   - [fit_resamples()](#fit_resamples---evaluate-without-tuning)
   - [tune_random()](#tune_random---random-search)
   - [tune_race_anova()](#tune_race_anova---racing-with-anova)
   - [tune_race_win_loss()](#tune_race_win_loss---racing-with-bradley-terry)
   - [tune_sim_anneal()](#tune_sim_anneal---simulated-annealing)
   - [tune_bayes()](#tune_bayes---bayesian-optimization)
6. [Control Objects](#control-objects)
   - [RaceControl](#racecontrol)
   - [SimAnnealControl](#simannealcontrol)
   - [BayesControl](#bayescontrol)
7. [Parallel Processing](#parallel-processing)
8. [Results Analysis](#results-analysis)
9. [WorkflowSet Integration](#workflowset-integration)
10. [Complete Workflow Examples](#complete-workflow-examples)
11. [Best Practices](#best-practices)
12. [Troubleshooting](#troubleshooting)

---

## Overview

The `py_tune` module provides tidymodels-style hyperparameter optimization with 8 tuning methods ranging from exhaustive grid search to advanced Bayesian optimization. It enables:

- **Parameter marking** with `tune()` function
- **Grid generation** (regular and random)
- **8 Tuning Methods:**
  - `tune_grid()` - Exhaustive grid search
  - `fit_resamples()` - Evaluate without tuning
  - `tune_random()` - Convenient random search (wraps `grid_random()` + `tune_grid()`)
  - `tune_race_anova()` - Statistical racing with ANOVA elimination
  - `tune_race_win_loss()` - Bradley-Terry racing model
  - `tune_sim_anneal()` - Simulated annealing optimization
  - `tune_bayes()` - Gaussian Process Bayesian optimization
- **Parallel processing** with `n_jobs` parameter
- **Results analysis** with multiple selection strategies

**Key Design Philosophy:**
- Declarative parameter marking
- Flexible grid generation
- Multiple optimization strategies for different use cases
- Comprehensive result analysis
- Full parallel processing support
- Integration with py_workflows and py_rsample

![Eight py_tune methods: grid, random, fit_resamples, race ANOVA, race win-loss, simulated annealing, Bayes, genetic. Mark holes with tune().](../images/quickstart/qs_tune_eight.png)

![Style A: tune() is a hole in the spec; resample; select_best() then finalize.](../images/style-a/sa_ch12_tune_path.png)

---

## Core Classes and Functions

### Quick Reference

```python title="Eight py_tune methods from one import block"
# Core Imports
from py_tune import (
    tune,                    # Mark parameters for tuning
    TuneParameter,          # Parameter marker class
    grid_regular,           # Regular grid generation
    grid_random,            # Random grid generation
    tune_grid,              # Grid search with CV
    tune_random,            # Random search (convenience wrapper)
    fit_resamples,          # Evaluate without tuning
    finalize_workflow,      # Apply best parameters
    TuneResults            # Results container class
)

# Advanced Tuning Methods
from py_tune import (
    tune_race_anova,        # Racing with ANOVA elimination
    tune_race_win_loss,     # Racing with Bradley-Terry model
    tune_sim_anneal,        # Simulated annealing optimization
    tune_bayes,             # Bayesian optimization (Gaussian Process)
)

# Control Objects
from py_tune import (
    control_race,           # Factory for RaceControl (racing methods)
    RaceControl,            # Control for tune_race_anova/tune_race_win_loss
    control_sim_anneal,     # Factory for SimAnnealControl
    SimAnnealControl,       # Control for tune_sim_anneal
    control_bayes,          # Factory for BayesControl
    BayesControl,           # Control for tune_bayes
)
```

---

## Parameter Marking

### `tune()` Function

Mark a model parameter for hyperparameter tuning.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune(id: Optional[str] = None) -> TuneParameter
```

**Parameters:**
- `id` (Optional[str], default=None): Optional identifier for the parameter
  - If None, auto-generates unique ID like `"tune_140234567890"`
  - If provided, uses custom ID (useful for clarity and debugging)

**Returns:**
- `TuneParameter`: Marker object indicating parameter should be tuned

**Examples:**

```python
from py_parsnip import linear_reg
from py_tune import tune

# Basic usage - auto-generated IDs
spec = linear_reg(penalty=tune(), mixture=tune())

# With custom IDs (recommended for clarity)
spec = linear_reg(
    penalty=tune(id='penalty'),
    mixture=tune(id='mixture')
)

# Multiple model types
from py_parsnip import rand_forest, boost_tree

# Random forest tuning
rf_spec = rand_forest(
    trees=tune(id='trees'),
    
    min_n=tune(id='min_samples')
)

# Boosting tuning
boost_spec = boost_tree(
    trees=tune(id='trees'),
    tree_depth=tune(id='depth'),
    learn_rate=tune(id='learning_rate')
)
```

### `TuneParameter` Class

**Class Definition:**
```python title="Illustrative: NameError. NameError: name 'Optional' is not defined"
class TuneParameter:
    """Marker for parameters to be tuned."""

    def __init__(self, id: Optional[str] = None):
        if id is None:
            self.id = f"tune_{id(self)}"
        else:
            self.id = id

    def __repr__(self):
        return f"tune(id='{self.id}')"
```

**Attributes:**
- `id` (str): Unique identifier for the parameter

**Notes:**
- Each `tune()` call without ID creates unique marker
- Multiple `tune()` calls have different IDs
- Use explicit IDs for better debugging

---

## Grid Generation

### `grid_regular()` - Regular Grid

Create an evenly-spaced grid of parameter combinations.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def grid_regular(
    param_info: Dict[str, Dict[str, Any]],
    levels: int = 3
) -> pd.DataFrame
```

**Parameters:**

- `param_info` (Dict[str, Dict[str, Any]], required): Parameter specifications

  **For each parameter, specify either:**

  **A) Range-based specification:**
  ```python
  {
      'parameter_name': {
          'range': (min_value, max_value),  # Required: tuple of (min, max)
          'trans': 'identity' or 'log',      # Optional: transformation
          'type': 'auto', 'int', or 'float'  # Optional: value type
      }
  }
  ```

  **B) Explicit values:**
  ```python
  {
      'parameter_name': {
          'values': [val1, val2, val3, ...]  # Explicit list of values
      }
  }
  ```

- `levels` (int, default=3): Number of levels for each parameter
  - Ignored if 'values' is specified
  - Total grid size = levels^(number of parameters)

**Parameter Specification Keys:**

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `range` | tuple | Yes (if no values) | (min, max) bounds for parameter |
| `values` | list | Yes (if no range) | Explicit parameter values |
| `trans` | str | No (default='identity') | Transformation: 'identity' or 'log' |
| `type` | str | No (default='auto') | Type conversion: 'auto', 'int', or 'float' |

**Type Handling:**
- `'auto'`: Auto-detects integers via the shared `INT_PARAMS` set (40 parameters), including:
  - **Tree/ensemble:** `trees`, `tree_depth`, `min_n`, `stop_iter`, `mtry`, `neighbors`, `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `n_neighbors`
  - **Neural/MLP:** `epochs`, `hidden_units`, `num_hidden_layers`, `d_hidden`, `batch_size`
  - **ARIMA orders:** `non_seasonal_ar`, `non_seasonal_differences`, `non_seasonal_ma`, `seasonal_ar`, `seasonal_differences`, `seasonal_ma`
  - **Time series:** `seasonal_period`, `n_changepoints`, `window_size`, `n_lags`, `lags`, `differentiation`, `min_periods`
  - **STL LOESS degrees:** `trend_deg`, `seasonal_deg`, `low_pass_deg`
  - **Other:** `max_rules`, `num_comp`, `num_terms`, `prod_degree`, `degree`, `n_splines`, `chains`, `draws`
  - This auto-detection is used in `grid_regular()`, `grid_random()`, `tune_sim_anneal()`, and `tune_bayes()`
- `'int'`: Forces integer conversion with rounding
- `'float'`: Keeps as floating point

**Transformation Details:**
- `'identity'`: Linear spacing using `np.linspace(min, max, levels)`
- `'log'`: Log spacing using `np.logspace(log10(min), log10(max), levels)`
  - Ideal for penalty, learn_rate, and other exponential-scale parameters

**Returns:**
- `pd.DataFrame`: Grid with columns for each parameter plus `.config` column
  - Config names: `"config_001"`, `"config_002"`, etc.

**Examples:**

```python
from py_tune import grid_regular

# Example 1: Basic linear spacing
param_info = {
    'penalty': {'range': (0.001, 1.0)},
    'mixture': {'range': (0, 1)}
}
grid = grid_regular(param_info, levels=3)
# Output: 9 rows (3 x 3)
#    penalty  mixture  .config
# 0  0.001    0.0      config_001
# 1  0.001    0.5      config_002
# 2  0.001    1.0      config_003
# 3  0.5005   0.0      config_004
# ...

# Example 2: Log transformation for penalty-like parameters
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}
grid = grid_regular(param_info, levels=3)
# Penalty values: [0.001, 0.0316, 1.0] (log-spaced)

# Example 3: Integer parameters
param_info = {
    'trees': {'range': (50, 200), 'type': 'int'},
    'tree_depth': {'range': (3, 10), 'type': 'int'}
}
grid = grid_regular(param_info, levels=4)
# Output: 16 rows (4 x 4) with integer values

# Example 4: Explicit values
param_info = {
    'mtry': {'values': [2, 4, 6, 8]},
    'trees': {'values': [100, 500, 1000]}
}
grid = grid_regular(param_info)
# Output: 12 rows (4 x 3), levels parameter ignored

# Example 5: Mixed specification
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'values': [0, 0.5, 1.0]},
    'trees': {'range': (100, 1000), 'type': 'int'}
}
grid = grid_regular(param_info, levels=3)
# Output: 27 rows (3 penalty × 3 mixture × 3 trees)

# Example 6: Single parameter tuning
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'}
}
grid = grid_regular(param_info, levels=10)
# Output: 10 rows with single parameter varied
```

**Common Parameter Patterns:**

```python
# Regularization parameters (log scale)
{
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}  # elastic net mixing
}

# Tree-based models (integers)
{
    'trees': {'range': (50, 1000), 'type': 'int'},
    'tree_depth': {'range': (3, 15), 'type': 'int'},
    'min_n': {'range': (2, 20), 'type': 'int'}
}

# Neural networks (log scale for learning rate)
{
    'epochs': {'range': (10, 100), 'type': 'int'},
    'learn_rate': {'range': (0.0001, 0.1), 'trans': 'log'},
    'hidden_units': {'values': [32, 64, 128, 256]}
}

# Boosting models (mixed types)
{
    'trees': {'range': (100, 1000), 'type': 'int'},
    'tree_depth': {'range': (3, 10), 'type': 'int'},
    'learn_rate': {'range': (0.001, 0.3), 'trans': 'log'},
    'min_n': {'range': (5, 30), 'type': 'int'}
}
```

---

### `grid_random()` - Random Grid

Create a random grid of parameter combinations.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def grid_random(
    param_info: Dict[str, Dict[str, Any]],
    size: int = 10,
    seed: Optional[int] = None
) -> pd.DataFrame
```

**Parameters:**

- `param_info` (Dict[str, Dict[str, Any]], required): Parameter specifications

  **Structure (similar to grid_regular but requires 'range'):**
  ```python
  {
      'parameter_name': {
          'range': (min_value, max_value),   # Required for random sampling
          'trans': 'identity' or 'log',       # Optional: sampling distribution
          'type': 'float' or 'int'            # Optional: type conversion
      }
  }
  ```

- `size` (int, default=10): Number of random parameter combinations to generate
  - Unlike grid_regular, total combinations = size (not exponential)

- `seed` (Optional[int], default=None): Random seed for reproducibility
  - If None, results differ each run
  - If set, same grid generated for same seed

**Sampling Distributions:**
- `trans='identity'`: Uniform sampling using `np.random.uniform(min, max, size)`
- `trans='log'`: Log-uniform sampling using `np.exp(np.random.uniform(log(min), log(max), size))`
  - Ideal for parameters with exponential scale (penalty, learn_rate)

**Type Handling:**
- `'auto'` (default): Auto-detects integers via the shared `INT_PARAMS` set (same 40 parameters as `grid_regular()`)
- `'float'`: Keep as floating point
- `'int'`: Round to nearest integer

**Returns:**
- `pd.DataFrame`: Grid with columns for each parameter plus `.config` column

**Examples:**

```python
from py_tune import grid_random

# Example 1: Basic random sampling
param_info = {
    'penalty': {'range': (0.001, 1.0)},
    'mixture': {'range': (0, 1)}
}
grid = grid_random(param_info, size=20, seed=42)
# Output: 20 rows with random uniform samples

# Example 2: Log-uniform sampling (better for wide ranges)
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'}
}
grid = grid_random(param_info, size=50, seed=42)
# More samples near lower values (0.001) than upper (1.0)

# Example 3: Integer parameters
param_info = {
    'trees': {'range': (10, 1000), 'type': 'int'},
    'tree_depth': {'range': (3, 20), 'type': 'int'}
}
grid = grid_random(param_info, size=30, seed=42)
# All values rounded to integers

# Example 4: Mixed types (neural network)
param_info = {
    'hidden_units': {'range': (32, 512), 'type': 'int'},
    'learn_rate': {'range': (0.0001, 0.1), 'trans': 'log'},
    'dropout': {'range': (0, 0.5)}
}
grid = grid_random(param_info, size=25, seed=123)

# Example 5: Reproducibility
grid1 = grid_random(param_info, size=10, seed=42)
grid2 = grid_random(param_info, size=10, seed=42)
assert grid1.equals(grid2)  # Identical grids

# Example 6: Large random search (efficient for many parameters)
param_info = {
    'param1': {'range': (0, 1)},
    'param2': {'range': (0, 100)},
    'param3': {'range': (0.001, 10), 'trans': 'log'},
    'param4': {'range': (5, 50), 'type': 'int'}
}
# Regular grid with 4 params × 3 levels = 81 combinations
# Random grid can sample just 30 combinations
grid = grid_random(param_info, size=30, seed=42)
```

**When to Use Random vs Regular Grid:**

| Situation | Recommended Grid | Reason |
|-----------|------------------|--------|
| 1-2 parameters | Regular | Full coverage with few combinations |
| 3+ parameters | Random | Exponential explosion of regular grid |
| Wide parameter ranges | Random with log | Better sampling across scales |
| Integer parameters | Regular | Discrete values benefit from full coverage |
| Limited compute budget | Random | Control exact number of fits |
| Initial exploration | Random (large) | Quick broad search |
| Fine-tuning | Regular (narrow range) | Thorough local search |

---

## Tuning Functions

### `tune_grid()` - Grid Search with Cross-Validation

Perform hyperparameter tuning via grid search with cross-validation.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune_grid(
    workflow,
    resamples,
    grid: Optional[Union[int, pd.DataFrame]] = None,
    metrics = None,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    control: Optional[Dict[str, Any]] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    suppress_warnings: bool = False,
    mlflow_tracking: bool = False,
    mlflow_experiment_name: Optional[str] = None
) -> TuneResults
```

**Parameters:**

- `workflow` (Workflow, required): Workflow object with `tune()` parameter markers
  - Must have parameters marked with `tune()` in model spec
  - Example: `workflow().add_formula("y ~ x").add_model(linear_reg(penalty=tune()))`

- `resamples` (resampling object, required): Cross-validation folds from `py_rsample`
  - From `vfold_cv()`, `time_series_cv()`, or other resampling functions
  - Each fold used to evaluate each parameter combination

- `grid` (Optional[Union[int, pd.DataFrame]], default=None): Grid specification
  - **If int**: Number of levels for `grid_regular()` (requires `param_info`)
  - **If DataFrame**: Pre-generated grid (from `grid_regular()` or `grid_random()`)
  - **If None**: Uses 3 levels with `grid_regular()` (requires `param_info`)

- `metrics` (optional, default=None): Metric set or list of metric functions
  - From `py_yardstick`: `metric_set(rmse, mae, r_squared)`
  - Or list: `[rmse, mae, r_squared]`
  - If None, uses default: `metric_set(rmse, mae, r_squared)` for regression

- `param_info` (Optional[Dict[str, Dict[str, Any]]], default=None): Parameter specifications
  - **Required when** `grid` is int or None
  - Same format as `grid_regular()` and `grid_random()`
  - Not needed if `grid` is pre-generated DataFrame

- `control` (Optional[Dict[str, Any]], default=None): Control parameters
  - **Keys:**
    - `'save_pred'` (bool, default=False): Whether to save predictions for each fold

- `n_jobs` (Optional[int], default=None): Number of parallel jobs
  - `None` or `1`: Sequential execution (default)
  - `-1`: Use all available CPU cores
  - `-2`: Use all cores minus 1
  - `N > 1`: Use exactly N workers
  - Uses loky backend for true multiprocessing (3-6x speedup)

- `verbose` (bool, default=False): If True, display progress messages

- `suppress_warnings` (bool, default=False): If True, suppress warnings during fitting

- `mlflow_tracking` (bool, default=False): If True, enable MLflow auto-logging for each configuration

- `mlflow_experiment_name` (Optional[str], default=None): MLflow experiment name (used only when `mlflow_tracking=True`)

**Returns:**
- `TuneResults`: Object containing metrics, predictions, and grid information
  - See [TuneResults Class](#tuneresults-class) for details

**Process Flow:**
1. Generate or validate parameter grid
2. For each parameter combination:
   - Update workflow with current parameters
   - For each CV fold:
     - Fit workflow on training data
     - Predict on test data
     - Calculate metrics
3. Combine all metrics and predictions
4. Return TuneResults object

**Examples:**

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_tune import tune, tune_grid, grid_regular, grid_random
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# Example 1: Basic grid search with integer levels
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)

param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

folds = vfold_cv(train_data, v=5)
results = tune_grid(wf, folds, grid=3, param_info=param_info)
# Grid: 3 × 3 = 9 configurations
# Total fits: 9 configs × 5 folds = 45 models

# Example 2: Pre-generated regular grid
grid_df = grid_regular(param_info, levels=5)
results = tune_grid(wf, folds, grid=grid_df)
# Grid: 5 × 5 = 25 configurations
# Total fits: 25 configs × 5 folds = 125 models

# Example 3: Random grid for efficiency
grid_df = grid_random(param_info, size=20, seed=42)
results = tune_grid(wf, folds, grid=grid_df)
# Grid: 20 random configurations
# Total fits: 20 configs × 5 folds = 100 models

# Example 4: Custom metrics
my_metrics = metric_set(rmse, mae, r_squared)
results = tune_grid(wf, folds, grid=3, param_info=param_info, metrics=my_metrics)

# Example 5: Save predictions
control = {'save_pred': True}
results = tune_grid(wf, folds, grid=3, param_info=param_info, control=control)
# Access predictions: results.collect_predictions()

# Example 6: Boosting model tuning
from py_parsnip import boost_tree

spec = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune()
).set_engine('xgboost')

param_info = {
    'trees': {'range': (100, 1000), 'type': 'int'},
    'tree_depth': {'range': (3, 10), 'type': 'int'},
    'learn_rate': {'range': (0.001, 0.3), 'trans': 'log'}
}

wf = workflow().add_formula("target ~ .").add_model(spec)
results = tune_grid(wf, folds, grid=4, param_info=param_info)
# Grid: 4 × 4 × 4 = 64 configurations (full factorial)

# Example 7: Large parameter space with random grid
grid_df = grid_random(param_info, size=30, seed=42)
results = tune_grid(wf, folds, grid=grid_df)
# Only 30 configurations instead of 64 (more efficient)

# Example 8: Time series cross-validation
from py_rsample import time_series_cv

ts_folds = time_series_cv(
    data,
    date_column='date',
    initial='2 years',
    assess='3 months',
    skip='1 month',
    cumulative=True
)

spec = linear_reg(penalty=tune())
wf = workflow().add_formula("sales ~ .").add_model(spec)

param_info = {'penalty': {'range': (0.001, 1.0), 'trans': 'log'}}
results = tune_grid(wf, ts_folds, grid=10, param_info=param_info)
```

**Performance Considerations:**

Total number of model fits = `(grid size) × (number of folds)`

| Grid Size | Folds | Total Fits | Estimated Time* |
|-----------|-------|------------|-----------------|
| 9 (3×3) | 5 | 45 | 1-5 minutes |
| 25 (5×5) | 5 | 125 | 3-15 minutes |
| 64 (4×4×4) | 5 | 320 | 10-40 minutes |
| 100 (random) | 10 | 1000 | 30-120 minutes |

*Depends on model complexity, data size, and hardware

---

### `fit_resamples()` - Evaluate Without Tuning

Evaluate a single workflow configuration across cross-validation folds without hyperparameter tuning.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def fit_resamples(
    workflow,
    resamples,
    metrics = None,
    control: Optional[Dict[str, Any]] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    suppress_warnings: bool = False,
    mlflow_tracking: bool = False,
    mlflow_experiment_name: Optional[str] = None
) -> TuneResults
```

**Parameters:**

- `workflow` (Workflow, required): Workflow with fixed parameters
  - Should NOT have `tune()` markers (or they'll be ignored)
  - Evaluates the workflow as-is across folds

- `resamples` (resampling object, required): Cross-validation folds

- `metrics` (optional, default=None): Metric set or list of metrics
  - If None, uses default regression metrics

- `control` (Optional[Dict[str, Any]], default=None): Control parameters
  - `'save_pred'` (bool): Save predictions from each fold

- `n_jobs` (Optional[int], default=None): Number of parallel jobs
  - `None` or `1`: Sequential execution (default)
  - `-1`: Use all available CPU cores
  - `-2`: Use all cores minus 1
  - `N > 1`: Use exactly N workers

- `verbose` (bool, default=False): If True, display progress messages

**Returns:**
- `TuneResults`: Object with metrics across folds (single configuration)

**Use Cases:**
- Estimate model performance without tuning
- Compare different model types at default parameters
- Baseline performance assessment
- Quick CV evaluation

**Examples:**

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_tune import fit_resamples
from py_workflows import workflow
from py_parsnip import linear_reg, rand_forest
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae

# Example 1: Basic evaluation
wf = workflow().add_formula("y ~ .").add_model(linear_reg())
folds = vfold_cv(data, v=5)
results = fit_resamples(wf, folds)

# Check performance
metrics_df = results.collect_metrics()
print(metrics_df.groupby('metric')['value'].mean())

# Example 2: Compare multiple models
models = {
    'linear': linear_reg(),
    'ridge': linear_reg(penalty=0.1, mixture=0),
    'lasso': linear_reg(penalty=0.1, mixture=1),
    'rf': rand_forest(trees=100).set_mode('regression')
}

results = {}
for name, model in models.items():
    wf = workflow().add_formula("y ~ .").add_model(model)
    results[name] = fit_resamples(wf, folds)

# Compare
for name, res in results.items():
    metrics = res.collect_metrics()
    mean_rmse = metrics[metrics['metric'] == 'rmse']['value'].mean()
    print(f"{name}: RMSE = {mean_rmse:.4f}")

# Example 3: Custom metrics
my_metrics = metric_set(rmse, mae)
results = fit_resamples(wf, folds, metrics=my_metrics)

# Example 4: Save predictions for analysis
control = {'save_pred': True}
results = fit_resamples(wf, folds, control=control)
preds = results.collect_predictions()

# Analyze prediction errors
import matplotlib.pyplot as plt
plt.scatter(preds['.pred'], preds['y'])
plt.xlabel('Predicted')
plt.ylabel('Actual')

# Example 5: Parallel execution
results = fit_resamples(wf, folds, n_jobs=-1)  # Use all CPU cores
```

---

### `tune_random()` - Random Search

Convenient single-call random search. Internally generates a random parameter grid via `grid_random()` and runs `tune_grid()`. Use this when grid search over an explicit `grid_regular()` is too slow and you want a clean, concise API.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune_random(
    workflow,
    resamples,
    param_info: Dict[str, Any],
    size: int = 20,
    metrics = None,
    n_jobs: Optional[int] = 1,
    seed: Optional[int] = None,
    verbose: bool = False,
    suppress_warnings: bool = False
) -> TuneResults
```

**Parameters:**

- `workflow` (Workflow, required): Workflow object with `tune()` parameter markers
  - Must have parameters marked with `tune()` in model spec

- `resamples` (resampling object, required): Cross-validation folds from `py_rsample`

- `param_info` (Dict[str, Any], required): Parameter specifications
  - Dict of `param_name → {"type": "int"/"float", "min": ..., "max": ..., "scale": "log"/"linear"}` for range-based sampling
  - Or `param_name → {"range": (min, max), "trans": "log"/"identity", "type": "int"/"float"}` (same format as `grid_random()`)
  - Or `param_name → [v1, v2, v3]` for categorical choices (sampled uniformly)

- `size` (int, default=20): Number of random parameter candidates to evaluate
  - Unlike regular grid, total fits = `size × n_folds` (not exponential)
  - Recommended: 20-50 for quick exploration, 100+ for thorough search

- `metrics` (optional, default=None): Metric set or list of metrics
  - From `py_yardstick`: `metric_set(rmse, mae, r_squared)`
  - If None, uses default regression metrics

- `n_jobs` (Optional[int], default=1): Number of parallel jobs
  - `1` or `None`: Sequential execution
  - `-1`: Use all available CPU cores
  - `N > 1`: Use exactly N workers

- `seed` (Optional[int], default=None): Random seed for reproducible grid generation
  - Controls which random parameter combinations are sampled

- `verbose` (bool, default=False): If True, display progress messages

- `suppress_warnings` (bool, default=False): If True, suppress warnings during fitting

**Returns:**
- `TuneResults`: Identical to `tune_grid()` output. `results.method == "random"` identifies the search strategy.

**Process Flow:**
1. Call `grid_random(param_info, size=size, seed=seed)` to generate random candidates
2. Pass generated grid to `tune_grid()` for CV evaluation
3. Return `TuneResults` with all metrics and grid information

**Examples:**

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_tune import tune, tune_random
from py_workflows import workflow
from py_parsnip import boost_tree, rand_forest, linear_reg
from py_rsample import vfold_cv, time_series_cv
from py_yardstick import metric_set, rmse, mae

# Example 1: Basic random search (replaces grid_random() + tune_grid())
spec = linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")
wf = workflow().add_formula("y ~ .").add_model(spec)
folds = vfold_cv(train_data, v=5)

results = tune_random(
    wf,
    folds,
    param_info={
        "penalty": {"range": (0.001, 1.0), "trans": "log"},
        "mixture": {"range": (0, 1)},
    },
    size=20,
    metrics=metric_set(rmse, mae),
    seed=42,
)

# Analyse results — same API as tune_grid()
results.show_best(metric="rmse")
best = results.select_best(metric="rmse")

# Example 2: Random forest with integer parameters
spec = rand_forest(trees=tune(), min_n=tune(), mtry=tune()).set_mode("regression")
wf = workflow().add_formula("y ~ .").add_model(spec)

results = tune_random(
    wf,
    folds,
    param_info={
        "trees": {"range": (50, 500), "type": "int"},
        "min_n": {"range": (2, 20), "type": "int"},
        "mtry": {"range": (1, 10), "type": "int"},
    },
    size=30,
    n_jobs=-1,   # Parallel across CPU cores
    seed=42,
)

# Example 3: Gradient boosting — many params, random search is ideal
spec = boost_tree(
    trees=tune(), tree_depth=tune(), learn_rate=tune(), min_n=tune()
).set_engine("xgboost")
wf = workflow().add_formula("target ~ .").add_model(spec)

results = tune_random(
    wf,
    folds,
    param_info={
        "trees":      {"range": (100, 1000), "type": "int"},
        "tree_depth": {"range": (3, 10),     "type": "int"},
        "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
        "min_n":      {"range": (5, 30),      "type": "int"},
    },
    size=40,
    metrics=metric_set(rmse, mae),
    n_jobs=4,
    seed=123,
)

# Example 4: Time series cross-validation
ts_folds = time_series_cv(
    data,
    date_column="date",
    initial="2 years",
    assess="3 months",
    skip="1 month",
    cumulative=True,
)

results = tune_random(
    wf,
    ts_folds,
    param_info={
        "penalty": {"range": (0.001, 1.0), "trans": "log"},
        "mixture": {"range": (0, 1)},
    },
    size=25,
    seed=42,
)
```

**When to Use Random Search vs Other Methods:**

| Situation | Recommended Method | Reason |
|-----------|-------------------|--------|
| 1-2 parameters, small range | `tune_grid()` | Full coverage, few combinations |
| 3+ parameters | `tune_random()` | Avoids exponential grid explosion |
| Limited compute budget | `tune_random(size=20)` | Exact control over fit count |
| Large grid, many folds | `tune_race_anova()` | Early elimination of poor configs |
| Expensive evaluations | `tune_bayes()` | Intelligent sequential search |
| Quick initial exploration | `tune_random(size=20)` | Fast broad coverage |

**Equivalent Manual Approach:**
```python title="Illustrative: NameError. NameError: name 'param_info' is not defined"
# tune_random() is shorthand for this two-step pattern:
from py_tune import grid_random, tune_grid

grid_df = grid_random(param_info, size=20, seed=42)
results  = tune_grid(wf, folds, grid=grid_df, metrics=metrics, n_jobs=n_jobs)
```

---

### `tune_race_anova()` - Racing with ANOVA

Efficient grid search via racing with ANOVA statistical tests. Racing methods evaluate all parameter configurations on an initial set of resamples (burn-in period), then use repeated measures ANOVA to identify and eliminate configurations that are statistically worse than the best.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune_race_anova(
    workflow,
    resamples,
    grid: Optional[Union[int, pd.DataFrame]] = None,
    metrics: Optional[Callable] = None,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    eval_time: Optional[float] = None,
    control: Optional[RaceControl] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False
) -> TuneResults
```

**Parameters:**

- `workflow` (Workflow, required): Workflow object with `tune()` parameters
- `resamples` (resampling object, required): Cross-validation resamples (from py_rsample)
- `grid` (Optional[Union[int, pd.DataFrame]], default=None): Grid size (int) or explicit grid (DataFrame)
- `metrics` (optional, default=None): Metric set or list of metrics (from py_yardstick)
- `param_info` (Optional[Dict[str, Dict[str, Any]]], default=None): Parameter specifications (required if grid is int)
- `eval_time` (Optional[float], default=None): Evaluation time for dynamic metrics
- `control` (Optional[RaceControl], default=None): Racing control parameters (see [RaceControl](#racecontrol))
- `n_jobs` (Optional[int], default=None): Number of parallel jobs (same semantics as `tune_grid()`)
- `verbose` (bool, default=False): If True, display progress messages

**Returns:**
- `TuneResults`: Object with metrics and elimination history

**Algorithm:**
1. Evaluate all configs on burn_in resamples (e.g., first 3 CV folds)
2. Fit ANOVA model: metric ~ config + (1|resample)
3. Eliminate configs with p-value <= alpha (significantly worse than best)
4. Evaluate remaining configs on next resample
5. Repeat steps 2-4 until one config remains or all resamples used

**Examples:**

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_tune import tune, tune_race_anova, control_race
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae

# Create workflow with tunable parameters
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)

# Define parameter space
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

# Create resamples (need enough for racing)
folds = vfold_cv(train_data, v=10)

# Configure racing
ctrl = control_race(
    burn_in=3,           # Initial burn-in resamples
    alpha=0.05,          # Significance level for elimination
    verbose_elim=True    # Show elimination progress
)

# Run racing ANOVA
results = tune_race_anova(
    wf, folds,
    param_info=param_info,
    grid=20,
    metrics=metric_set(rmse, mae),
    control=ctrl
)

# View best configurations (only fully evaluated ones)
print(results.show_best('rmse', n=5, maximize=False))

# Select best parameters
best = results.select_best('rmse', maximize=False)
```

**When to Use:**
- Large parameter grids (>20 configurations)
- Sufficient CV folds (>= burn_in + 3, typically 10 folds)
- When many configurations are clearly inferior
- Computational budget constraints

---

### `tune_race_win_loss()` - Racing with Bradley-Terry

Efficient grid search via racing with Bradley-Terry win/loss models. Uses pairwise comparisons and the Bradley-Terry model to estimate the "winning ability" of each configuration.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune_race_win_loss(
    workflow,
    resamples,
    grid: Optional[Union[int, pd.DataFrame]] = None,
    metrics: Optional[Callable] = None,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    eval_time: Optional[float] = None,
    control: Optional[RaceControl] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False
) -> TuneResults
```

**Parameters:**

- `workflow` (Workflow, required): Workflow object with `tune()` parameters
- `resamples` (resampling object, required): Cross-validation resamples
- `grid` (Optional[Union[int, pd.DataFrame]], default=None): Grid size or explicit grid
- `metrics` (optional, default=None): Metric set or list of metrics
- `param_info` (Optional[Dict[str, Dict[str, Any]]], default=None): Parameter specifications
- `eval_time` (Optional[float], default=None): Evaluation time for dynamic metrics
- `control` (Optional[RaceControl], default=None): Racing control parameters (see [RaceControl](#racecontrol))
- `n_jobs` (Optional[int], default=None): Number of parallel jobs (same semantics as `tune_grid()`)
- `verbose` (bool, default=False): If True, display progress messages

**Returns:**
- `TuneResults`: Object with metrics and elimination history

**Algorithm:**
1. Evaluate all configs on burn_in resamples
2. Compute pairwise win/loss records across resamples
3. Fit Bradley-Terry model to estimate winning abilities: P(i beats j) = ability_i / (ability_i + ability_j)
4. Eliminate configs whose confidence interval indicates poor performance
5. Evaluate remaining configs on next resample
6. Repeat steps 2-5 until one config remains or all resamples used

**Examples:**

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_tune import tune, tune_race_win_loss, control_race

# Create tunable workflow
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)

param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

folds = vfold_cv(train_data, v=10)

# Configure racing with Bradley-Terry
ctrl = control_race(
    burn_in=3,
    alpha=0.05,
    verbose_elim=True,
    num_ties=2  # Max ties before forcing tie-break
)

# Run racing with win/loss
results = tune_race_win_loss(
    wf, folds,
    param_info=param_info,
    grid=20,
    metrics=metric_set(rmse, mae),
    control=ctrl
)

print(results.show_best('rmse', n=5, maximize=False))
```

**When to Use:**
- Same scenarios as tune_race_anova()
- Alternative statistical test when ANOVA assumptions may not hold
- Robust to tied performance values

---

### `tune_sim_anneal()` - Simulated Annealing

Hyperparameter tuning via simulated annealing. Sequential optimization that explores parameter space using simulated annealing, accepting better configurations and occasionally worse configurations (with decreasing probability) to escape local minima.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune_sim_anneal(
    workflow: Any,
    resamples: Any,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    initial: Optional[Dict[str, Any]] = None,
    metrics: Optional[Callable] = None,
    control: Optional[SimAnnealControl] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False
) -> TuneResults
```

**Parameters:**

- `workflow` (Workflow, required): Workflow object to tune
- `resamples` (resampling object, required): Resampling object (e.g., vfold_cv, time_series_cv)
- `param_info` (Dict[str, Dict[str, Any]], required): Parameter information with ranges and transformations
- `initial` (Optional[Dict[str, Any]], default=None): Initial parameter configuration (default: random)
- `metrics` (optional, default=None): Metric function or metric_set (default: rmse)
- `control` (Optional[SimAnnealControl], default=None): Control parameters (see [SimAnnealControl](#simannealcontrol))
- `n_jobs` (Optional[int], default=None): Number of parallel jobs for internal CV evaluation
- `verbose` (bool, default=False): If True, display progress messages

**Returns:**
- `TuneResults`: Results object with method='sim_anneal'

**Algorithm:**
1. Start from initial configuration (random if not provided)
2. Generate neighbor by perturbing a randomly selected parameter
3. Evaluate neighbor configuration
4. Accept if better, or accept worse with probability based on temperature: P(accept) = exp(-delta/temperature)
5. Cool temperature according to schedule
6. Repeat until max iterations or no improvement threshold

**Examples:**

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_tune import tune_sim_anneal, control_sim_anneal
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv

# Create workflow
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
folds = vfold_cv(data, v=5)

# Configure simulated annealing
ctrl = control_sim_anneal(
    initial_temp=2.0,           # Starting temperature
    cooling_schedule='exponential',  # 'exponential', 'linear', 'logarithmic'
    cooling_rate=0.95,          # T = T0 * 0.95^iteration
    max_iter=100,               # Maximum iterations
    no_improve=20,              # Stop if no improvement for 20 iterations
    restart_after=None,         # Optional: restart from best after N no-improve
    verbose=True                # Show progress
)

# Run optimization
results = tune_sim_anneal(
    wf, folds,
    param_info={
        'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
        'mixture': {'range': (0, 1)}
    },
    control=ctrl
)

# Get best configuration
best = results.select_best('rmse', maximize=False)
print(f"Best parameters: {best}")
```

**When to Use:**
- Continuous parameter spaces
- When grid search is too expensive
- Complex parameter landscapes with local minima
- Exploration of non-convex objective functions

---

### `tune_bayes()` - Bayesian Optimization

Hyperparameter tuning via Bayesian optimization using Gaussian Process surrogate models. Efficiently explores parameter space by balancing exploration (uncertain regions) and exploitation (promising regions).

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune_bayes(
    workflow: Any,
    resamples: Any,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    metrics: Optional[Callable] = None,
    control: Optional[BayesControl] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False
) -> TuneResults
```

**Parameters:**

- `workflow` (Workflow, required): Workflow object to tune
- `resamples` (resampling object, required): Resampling object (e.g., vfold_cv, time_series_cv)
- `param_info` (Dict[str, Dict[str, Any]], required): Parameter information with ranges and transformations
- `metrics` (optional, default=None): Metric function or metric_set (default: rmse)
- `control` (Optional[BayesControl], default=None): Control parameters (see [BayesControl](#bayescontrol))
- `n_jobs` (Optional[int], default=None): Number of parallel jobs for internal CV evaluation
- `verbose` (bool, default=False): If True, display progress messages

**Returns:**
- `TuneResults`: Results object with method='bayes'

**Algorithm:**
1. **Phase 1 (Initial Sampling):** Evaluate n_initial random configurations
2. **Phase 2 (Bayesian Optimization):** For each iteration:
   - Fit Gaussian Process surrogate model to observed data
   - Optimize acquisition function to propose next point
   - Evaluate proposed configuration
   - Update observations
3. Stop after n_iter iterations or no improvement threshold

**Acquisition Functions:**
- `'ei'` (Expected Improvement): Balance between exploitation and exploration
- `'pi'` (Probability of Improvement): Focus on probability of beating current best
- `'ucb'` (Upper Confidence Bound): Explicit exploration-exploitation trade-off via kappa

**Examples:**

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_tune import tune_bayes, control_bayes
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv

# Create workflow
wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
folds = vfold_cv(data, v=5)

# Configure Bayesian optimization
ctrl = control_bayes(
    n_initial=10,           # Initial random samples
    n_iter=40,              # Bayesian optimization iterations
    acquisition='ei',       # 'ei', 'pi', or 'ucb'
    kappa=2.576,            # UCB exploration (99% confidence)
    xi=0.01,                # EI/PI exploration parameter
    no_improve=10,          # Stop if no improvement for 10 iterations
    verbose=True            # Show progress
)

# Run optimization
results = tune_bayes(
    wf, folds,
    param_info={
        'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
        'mixture': {'range': (0, 1)}
    },
    control=ctrl
)

# Get best configuration
best = results.select_best('rmse', maximize=False)
print(f"Best parameters: {best}")

# Example: Multi-parameter Bayesian optimization
from py_parsnip import boost_tree

spec = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune()
).set_engine('xgboost')

wf_boost = workflow().add_formula("target ~ .").add_model(spec)

results_boost = tune_bayes(
    wf_boost, folds,
    param_info={
        'trees': {'range': (100, 1000), 'type': 'int'},
        'tree_depth': {'range': (3, 10), 'type': 'int'},
        'learn_rate': {'range': (0.001, 0.3), 'trans': 'log'}
    },
    control=control_bayes(n_initial=15, n_iter=50, verbose=True)
)
```

**When to Use:**
- Expensive model evaluations (each fit takes significant time)
- Smooth objective functions
- Moderate number of parameters (1-10)
- When efficiency matters more than exhaustive search

---

### `finalize_workflow()` - Apply Best Parameters

Create a finalized workflow with the best hyperparameters.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def finalize_workflow(
    workflow,
    best_params: Dict[str, Any]
) -> Workflow
```

**Parameters:**

- `workflow` (Workflow, required): Original workflow with `tune()` markers

- `best_params` (Dict[str, Any], required): Dictionary of best parameter values
  - Usually from `TuneResults.select_best()` or `select_by_one_std_err()`
  - Keys must match tuned parameter names
  - Values replace `tune()` markers

**Returns:**
- `Workflow`: New workflow with parameters finalized (ready for fitting)

**Process:**
1. Takes original workflow (immutable)
2. Replaces `tune()` markers with actual values from `best_params`
3. Returns new workflow (original unchanged)

**Examples:**

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_tune import tune, tune_grid, finalize_workflow

# Example 1: Basic finalization
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)

# Tune
results = tune_grid(wf, folds, grid=grid)

# Get best parameters
best = results.select_best('rmse', maximize=False)
# best = {'penalty': 0.0316, 'mixture': 0.5}

# Finalize
final_wf = finalize_workflow(wf, best)

# Fit on full training data
final_fit = final_wf.fit(train_data)

# Predict on test data
test_preds = final_fit.predict(test_data)

# Example 2: One-standard-error rule (simpler model)
best_simple = results.select_by_one_std_err('rmse', maximize=False)
final_wf_simple = finalize_workflow(wf, best_simple)

# Example 3: Manual parameter selection
custom_params = {'penalty': 0.1, 'mixture': 0.8}
final_wf_custom = finalize_workflow(wf, custom_params)

# Example 4: Full tuning workflow
from py_parsnip import boost_tree
from py_rsample import vfold_cv

# Step 1: Define tunable model
spec = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune()
).set_engine('xgboost')

wf = workflow().add_formula("target ~ .").add_model(spec)

# Step 2: Create grid
param_info = {
    'trees': {'range': (100, 1000), 'type': 'int'},
    'tree_depth': {'range': (3, 10), 'type': 'int'},
    'learn_rate': {'range': (0.001, 0.3), 'trans': 'log'}
}
grid = grid_random(param_info, size=30, seed=42)

# Step 3: Tune
folds = vfold_cv(train_data, v=5)
results = tune_grid(wf, folds, grid=grid)

# Step 4: Select best
best = results.select_best('rmse', maximize=False)

# Step 5: Finalize
final_wf = finalize_workflow(wf, best)

# Step 6: Fit and evaluate
final_fit = final_wf.fit(train_data)
test_preds = final_fit.predict(test_data)

# Step 7: Calculate test performance
from py_yardstick import rmse, mae
test_rmse = rmse(test_data['target'], test_preds['.pred'])
test_mae = mae(test_data['target'], test_preds['.pred'])
```

---

## Control Objects

Control objects configure the behavior of advanced tuning methods. Each control class has a corresponding factory function for convenient creation with validation.

### RaceControl

Control parameters for racing methods (`tune_race_anova()` and `tune_race_win_loss()`).

**Class Definition:**
```python title="Illustrative: NameError. NameError: name 'dataclass' is not defined"
@dataclass
class RaceControl:
    burn_in: int = 3                # Number of initial resamples before elimination
    alpha: float = 0.05             # Significance level for statistical tests (0.05 = 5%)
    randomize: bool = True          # Whether to randomize resample order
    verbose_elim: bool = False      # Whether to log elimination messages
    num_ties: int = 2               # Maximum number of ties before forcing tie-break
    parallel_over: str = "resamples"  # Parallelization strategy ('resamples' or 'everything')
    save_pred: bool = False         # Whether to save out-of-sample predictions
    save_workflow: bool = False     # Whether to save fitted workflows
```

**Factory Function:**
```python
from py_tune import control_race

ctrl = control_race(
    burn_in=3,           # Evaluate all configs on first 3 resamples
    alpha=0.05,          # Eliminate configs with p-value <= 0.05
    randomize=True,      # Randomize resample order to reduce bias
    verbose_elim=True,   # Print elimination progress
    num_ties=2,          # Allow 2 tied iterations before forcing tie-break
    save_pred=False      # Don't save predictions
)
```

**Parameter Details:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `burn_in` | 3 | Number of initial resamples to evaluate before elimination starts. Must be >= 1. |
| `alpha` | 0.05 | Significance level for statistical tests (0.01 = more conservative, 0.1 = more aggressive). |
| `randomize` | True | Randomize resample order to avoid bias from fold ordering. |
| `verbose_elim` | False | Print messages when configurations are eliminated. |
| `num_ties` | 2 | Stop racing if 2 configs tied for too long; evaluate both fully. |
| `parallel_over` | "resamples" | Parallelization strategy (future feature). |
| `save_pred` | False | Save out-of-sample predictions for analysis. |
| `save_workflow` | False | Save fitted workflow objects. |

---

### SimAnnealControl

Control parameters for simulated annealing (`tune_sim_anneal()`).

**Class Definition:**
```python title="Illustrative: NameError. NameError: name 'dataclass' is not defined"
@dataclass
class SimAnnealControl:
    initial_temp: float = 1.0          # Starting temperature
    cooling_schedule: str = 'exponential'  # 'exponential', 'linear', 'logarithmic'
    cooling_rate: float = 0.95         # Rate parameter for cooling schedule
    max_iter: int = 50                 # Maximum number of iterations
    restart_after: Optional[int] = None  # Restart from best after N no-improve iterations
    no_improve: int = 20               # Stop if no improvement after N iterations
    verbose: bool = False              # Print progress messages
    save_pred: bool = False            # Save predictions
    save_workflow: bool = False        # Save workflow
```

**Factory Function:**
```python
from py_tune import control_sim_anneal

ctrl = control_sim_anneal(
    initial_temp=2.0,           # Higher temp = more exploration initially
    cooling_schedule='exponential',  # T = T0 * cooling_rate^iteration
    cooling_rate=0.95,          # Cool by 5% each iteration
    max_iter=100,               # Run for up to 100 iterations
    restart_after=15,           # Restart from best if stuck for 15 iterations
    no_improve=20,              # Early stopping after 20 no-improve
    verbose=True                # Show progress
)
```

**Cooling Schedules:**

| Schedule | Formula | Description |
|----------|---------|-------------|
| `'exponential'` | T = T0 * rate^iteration | Most common; fast initial cooling, slows over time |
| `'linear'` | T = T0 - rate * iteration | Constant cooling rate |
| `'logarithmic'` | T = T0 / (1 + rate * log(1 + iteration)) | Very slow cooling; theoretically optimal |

**Parameter Details:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `initial_temp` | 1.0 | Starting temperature. Higher = more initial exploration. |
| `cooling_schedule` | 'exponential' | How temperature decreases over iterations. |
| `cooling_rate` | 0.95 | Rate parameter (0.9-0.99 typical for exponential). |
| `max_iter` | 50 | Maximum iterations before stopping. |
| `restart_after` | None | Restart from best config after N no-improve iterations (optional). |
| `no_improve` | 20 | Stop early if no improvement for this many iterations. |
| `verbose` | False | Print iteration progress and best values. |

---

### BayesControl

Control parameters for Bayesian optimization (`tune_bayes()`).

**Class Definition:**
```python title="Illustrative: NameError. NameError: name 'dataclass' is not defined"
@dataclass
class BayesControl:
    n_initial: int = 5             # Number of initial random samples
    n_iter: int = 25               # Number of Bayesian optimization iterations
    acquisition: str = 'ei'        # Acquisition function: 'ei', 'pi', 'ucb'
    kappa: float = 2.576           # Exploration parameter for UCB (99% confidence)
    xi: float = 0.01               # Exploration parameter for EI/PI
    no_improve: int = 10           # Stop if no improvement after N iterations
    verbose: bool = False          # Print progress messages
    save_pred: bool = False        # Save predictions
    save_workflow: bool = False    # Save workflow
```

**Factory Function:**
```python
from py_tune import control_bayes

ctrl = control_bayes(
    n_initial=10,           # 10 random samples to initialize GP
    n_iter=50,              # 50 Bayesian optimization iterations
    acquisition='ei',       # Expected Improvement acquisition
    kappa=2.576,            # UCB exploration (99% CI)
    xi=0.01,                # Small exploration bonus for EI/PI
    no_improve=15,          # Stop if no improvement for 15 iterations
    verbose=True            # Show progress
)
```

**Acquisition Functions:**

| Function | Name | Description |
|----------|------|-------------|
| `'ei'` | Expected Improvement | Balances exploitation (predicted value) and exploration (uncertainty). Most commonly used. |
| `'pi'` | Probability of Improvement | Focuses on probability of beating current best. More exploitative. |
| `'ucb'` | Upper Confidence Bound | Explicit trade-off via kappa: mu + kappa * sigma. Higher kappa = more exploration. |

**Parameter Details:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_initial` | 5 | Initial random samples to fit GP. More = better initial model. |
| `n_iter` | 25 | Bayesian optimization iterations after initial sampling. |
| `acquisition` | 'ei' | Acquisition function for selecting next point. |
| `kappa` | 2.576 | UCB exploration parameter (2.576 = 99% confidence interval). |
| `xi` | 0.01 | EI/PI exploration parameter (0.01 = slight exploration bonus). |
| `no_improve` | 10 | Early stopping threshold. |
| `verbose` | False | Print best values at each iteration. |

---

## Parallel Processing

All 8 tuning functions support parallel execution via the `n_jobs` parameter: `tune_grid()`, `fit_resamples()`, `tune_random()`, `tune_race_anova()`, `tune_race_win_loss()`, `tune_sim_anneal()`, `tune_bayes()`, and `tune_genetic()`.

### n_jobs Parameter

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
# Sequential execution (default)
results = tune_grid(wf, folds, grid=grid, n_jobs=1)

# Use all available CPU cores
results = tune_grid(wf, folds, grid=grid, n_jobs=-1)

# Use all cores minus 1 (leave one for system)
results = tune_grid(wf, folds, grid=grid, n_jobs=-2)

# Use exactly 4 workers
results = tune_grid(wf, folds, grid=grid, n_jobs=4)
```

**n_jobs Values:**

| Value | Behavior |
|-------|----------|
| `None` or `1` | Sequential execution (default) |
| `-1` | Use all available CPU cores |
| `-2` | Use all cores minus 1 |
| `N > 1` | Use exactly N workers |

### Performance Impact

Parallel processing provides significant speedup for CPU-bound tuning tasks:

| Grid Size | Folds | Sequential | Parallel (4 cores) | Speedup |
|-----------|-------|------------|-------------------|---------|
| 25 configs | 5 | ~125 fits | ~32 fits/worker | ~3-4x |
| 50 configs | 10 | ~500 fits | ~125 fits/worker | ~3-4x |
| 100 configs | 10 | ~1000 fits | ~250 fits/worker | ~3-4x |

**Implementation Details:**
- Uses loky backend (true multiprocessing, not threading)
- Enabled by formulaic's picklable ModelSpec
- Formula preprocessing happens once, shared across workers
- Each worker fits independent configurations/folds

### Best Practices

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
# 1. Use parallel for large grid searches
results = tune_grid(wf, folds, grid=50, param_info=param_info, n_jobs=-1)

# 2. Use parallel for fit_resamples with many folds
results = fit_resamples(wf, folds, n_jobs=-1)

# 3. Leave one core free for interactive work
results = tune_grid(wf, folds, grid=grid, n_jobs=-2)

# 4. Combine with progress monitoring
results = tune_grid(wf, folds, grid=grid, n_jobs=-1, verbose=True)
```

**Note:** Advanced tuning methods (`tune_race_anova`, `tune_race_win_loss`, `tune_sim_anneal`, `tune_bayes`) are inherently sequential in their outer iteration loop due to their iterative nature, but all accept the `n_jobs` parameter to parallelize the internal CV evaluation within each iteration.

**Warning:** Avoid `n_jobs=-1` when fitting models with 120+ groups (e.g., in nested/grouped workflows). The combined memory usage can cause OS-level OOM kills. Use `n_jobs=-2` (all cores minus one) or a fixed number of workers instead.

---

## Results Analysis

### `TuneResults` Class

Container class for hyperparameter tuning results.

**Class Definition:**
```python title="Illustrative: NameError. NameError: name 'dataclass' is not defined"
@dataclass
class TuneResults:
    """Results from hyperparameter tuning."""

    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    workflow: Any = None
    resamples: Any = None
    grid: pd.DataFrame = field(default_factory=pd.DataFrame)
```

**Attributes:**

- `metrics` (pd.DataFrame): Metrics for each configuration and fold
  - Columns: `.config`, `.resample`, `metric`, `value` (long format)
  - Or: `.config`, `.resample`, metric columns (wide format)

- `predictions` (pd.DataFrame): Predictions from each configuration/fold
  - Only populated if `control={'save_pred': True}`
  - Columns: `.config`, `.resample`, `.row`, `.pred`

- `workflow` (Workflow): Original workflow object

- `resamples` (resampling object): Cross-validation folds used

- `grid` (pd.DataFrame): Parameter grid used
  - Columns: parameter names + `.config`

**Methods:**

---

### `collect_metrics()` - Get All Metrics

Retrieve all metrics from tuning.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def collect_metrics(self) -> pd.DataFrame
```

**Returns:**
- `pd.DataFrame`: Copy of metrics DataFrame

**Example:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid=grid)
all_metrics = results.collect_metrics()

# Long format (default)
#    .config    .resample  metric     value
# 0  config_001 Fold01     rmse       0.523
# 1  config_001 Fold01     mae        0.412
# 2  config_001 Fold02     rmse       0.561
# ...

# Summarize by metric
summary = all_metrics.groupby('metric')['value'].agg(['mean', 'std'])
```

---

### `collect_predictions()` - Get All Predictions

Retrieve all predictions from tuning.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def collect_predictions(self) -> pd.DataFrame
```

**Returns:**
- `pd.DataFrame`: Copy of predictions DataFrame (empty if `save_pred=False`)

**Example:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
control = {'save_pred': True}
results = tune_grid(wf, folds, grid=grid, control=control)

all_preds = results.collect_predictions()
#    .config    .resample  .row  .pred
# 0  config_001 Fold01     15    2.34
# 1  config_001 Fold01     23    3.12
# ...

# Analyze by configuration
config_001_preds = all_preds[all_preds['.config'] == 'config_001']
```

---

### `show_best()` - Top Configurations

Show the best n parameter configurations ranked by a metric.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def show_best(
    self,
    metric: str,
    n: int = 5,
    maximize: bool = True
) -> pd.DataFrame
```

**Parameters:**

- `metric` (str, required): Metric name to rank by
  - Must be in metrics DataFrame (e.g., 'rmse', 'mae', 'r_squared')

- `n` (int, default=5): Number of top configurations to return

- `maximize` (bool, default=True): Whether to maximize the metric
  - `True`: Higher values are better (accuracy, r_squared)
  - `False`: Lower values are better (rmse, mae)

**Returns:**
- `pd.DataFrame`: Top n configurations with:
  - `.config`: Configuration ID
  - `mean`: Mean metric value across folds
  - Parameter columns from grid

**Process:**
1. Calculate mean metric value for each configuration across folds
2. Sort by mean (ascending if minimize, descending if maximize)
3. Return top n with merged parameter values

**Examples:**

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid=grid)

# Example 1: Show best for RMSE (minimize)
top_5 = results.show_best('rmse', n=5, maximize=False)
#    .config    mean    penalty  mixture
# 0  config_015 0.423   0.0316   0.5
# 1  config_023 0.431   0.1      0.3
# 2  config_008 0.445   0.01     0.7
# ...

# Example 2: Show best for R² (maximize)
top_3 = results.show_best('r_squared', n=3, maximize=True)

# Example 3: Show all configurations
all_configs = results.show_best('rmse', n=len(results.grid), maximize=False)

# Example 4: Visual comparison
import matplotlib.pyplot as plt
top_10 = results.show_best('rmse', n=10, maximize=False)
plt.barh(range(len(top_10)), top_10['mean'])
plt.yticks(range(len(top_10)), top_10['.config'])
plt.xlabel('RMSE')
plt.title('Top 10 Configurations')
```

---

### `select_best()` - Best Parameters

Select the single best parameter configuration.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def select_best(
    self,
    metric: str,
    maximize: bool = True
) -> Dict[str, Any]
```

**Parameters:**

- `metric` (str, required): Metric name to rank by

- `maximize` (bool, default=True): Whether to maximize the metric

**Returns:**
- `Dict[str, Any]`: Dictionary of best parameter values
  - Keys: parameter names
  - Values: best parameter values
  - Ready for `finalize_workflow()`

**Examples:**

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid=grid)

# Example 1: Select best RMSE
best_rmse = results.select_best('rmse', maximize=False)
# {'penalty': 0.0316, 'mixture': 0.5}

# Example 2: Select best R²
best_r2 = results.select_best('r_squared', maximize=True)

# Example 3: Use with finalize_workflow
best = results.select_best('rmse', maximize=False)
final_wf = finalize_workflow(wf, best)

# Example 4: Multiple metrics
best_rmse = results.select_best('rmse', maximize=False)
best_mae = results.select_best('mae', maximize=False)

print(f"Best for RMSE: {best_rmse}")
print(f"Best for MAE: {best_mae}")

# Example 5: Compare to show_best
top_config = results.show_best('rmse', n=1, maximize=False)
best_params = results.select_best('rmse', maximize=False)

# top_config has .config and mean columns
# best_params is just the parameter dict
```

---

### `select_by_one_std_err()` - One-Standard-Error Rule

Select the simplest model within one standard error of the best performance.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def select_by_one_std_err(
    self,
    metric: str,
    maximize: bool = True
) -> Dict[str, Any]
```

**Parameters:**

- `metric` (str, required): Metric name to rank by

- `maximize` (bool, default=True): Whether to maximize the metric

**Returns:**
- `Dict[str, Any]`: Dictionary of selected parameter values (simpler model)

**Algorithm:**
1. Find best mean metric value and its standard error
2. Calculate threshold: `best_mean ± std_error`
3. Find all configurations within threshold (candidate set)
4. Among candidates, select simplest model (lowest value of first parameter)

**Rationale:**
- Prefer simpler models when performance is similar
- Reduces overfitting risk
- Improves interpretability and generalization
- From Breiman et al. (1984) CART methodology

**Simplicity Assumption:**
- Assumes first parameter represents model complexity
- Lower values = simpler models
- Examples:
  - `penalty`: Higher penalty = simpler (more regularization)
  - `trees`: Fewer trees = simpler
  - `tree_depth`: Shallower = simpler

**Examples:**

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid=grid)

# Example 1: Select simpler model (one-SE rule)
best_complex = results.select_best('rmse', maximize=False)
best_simple = results.select_by_one_std_err('rmse', maximize=False)

print(f"Complex model: {best_complex}")  # {'penalty': 0.0316, 'mixture': 0.5}
print(f"Simple model: {best_simple}")    # {'penalty': 0.1, 'mixture': 0.5}

# Example 2: Comparison
final_wf_complex = finalize_workflow(wf, best_complex)
final_wf_simple = finalize_workflow(wf, best_simple)

fit_complex = final_wf_complex.fit(train_data)
fit_simple = final_wf_simple.fit(train_data)

# Evaluate on test
preds_complex = fit_complex.predict(test_data)
preds_simple = fit_simple.predict(test_data)

# Example 3: Visualize one-SE threshold
import matplotlib.pyplot as plt

all_results = results.show_best('rmse', n=len(results.grid), maximize=False)
best_mean = all_results['mean'].min()

# Calculate std error for best config (approximation)
best_config = all_results.iloc[0]['.config']
best_values = results.metrics[
    (results.metrics['.config'] == best_config) &
    (results.metrics['metric'] == 'rmse')
]['value']
best_std = best_values.std()
threshold = best_mean + best_std

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(range(len(all_results)), all_results['mean'])
plt.axhline(best_mean, color='g', linestyle='--', label='Best')
plt.axhline(threshold, color='r', linestyle='--', label='Threshold (1 SE)')
plt.xlabel('Configuration')
plt.ylabel('RMSE')
plt.legend()

# Example 4: When simplicity matters
# Tree models: prefer fewer trees if performance similar
spec = boost_tree(trees=tune(), tree_depth=tune()).set_engine('xgboost')
wf = workflow().add_formula("y ~ .").add_model(spec)

param_info = {
    'trees': {'range': (100, 1000), 'type': 'int'},
    'tree_depth': {'range': (3, 10), 'type': 'int'}
}

results = tune_grid(wf, folds, grid=5, param_info=param_info)

# One-SE rule favors fewer trees (faster inference)
best_simple = results.select_by_one_std_err('rmse', maximize=False)
```

**When to Use:**

| Use select_best() | Use select_by_one_std_err() |
|-------------------|----------------------------|
| Maximum performance critical | Prefer simpler models |
| Small performance differences matter | Risk of overfitting high |
| Production latency not a concern | Production speed matters |
| Interpretability not required | Interpretability important |
| Training data representative | Training data noisy |

---

## Complete Workflow Examples

### Example 1: Linear Regression Tuning (Basic)

```python title="Illustrative: fail. FileNotFoundError: [Errno 2] No such file or directory: 'data.csv'"
import pandas as pd
from py_tune import tune, tune_grid, grid_regular, finalize_workflow
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# Load data
data = pd.read_csv('data.csv')
train_data = data[:800]
test_data = data[800:]

# Step 1: Define tunable model
spec = linear_reg(penalty=tune(id='penalty'), mixture=tune(id='mixture'))
wf = workflow().add_formula("target ~ .").add_model(spec)

# Step 2: Define parameter space
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

# Step 3: Create cross-validation folds
folds = vfold_cv(train_data, v=5, seed=42)

# Step 4: Define metrics
my_metrics = metric_set(rmse, mae, r_squared)

# Step 5: Tune
results = tune_grid(wf, folds, grid=5, param_info=param_info, metrics=my_metrics)

# Step 6: Analyze results
print("Top 5 configurations:")
print(results.show_best('rmse', n=5, maximize=False))

# Step 7: Select best parameters
best = results.select_best('rmse', maximize=False)
print(f"\nBest parameters: {best}")

# Step 8: Finalize workflow
final_wf = finalize_workflow(wf, best)

# Step 9: Fit on all training data
final_fit = final_wf.fit(train_data)

# Step 10: Evaluate on test set
test_preds = final_fit.predict(test_data)
test_rmse = rmse(test_data['target'], test_preds['.pred']).iloc[0]['value']
print(f"\nTest RMSE: {test_rmse:.4f}")
```

---

### Example 2: Random Forest Tuning (Intermediate)

```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
from py_tune import tune, tune_grid, grid_random, finalize_workflow
from py_parsnip import rand_forest
from py_rsample import vfold_cv

# Large parameter space - use random grid
spec = rand_forest(
    trees=tune(id='trees'),
    
    min_n=tune(id='min_samples'),
    mtry=tune(id='features')
).set_mode('regression')

wf = workflow().add_formula("sales ~ .").add_model(spec)

# Define parameter ranges
param_info = {
    'trees': {'range': (100, 1000), 'type': 'int'},
    'tree_depth': {'range': (5, 30), 'type': 'int'},
    'min_n': {'range': (2, 20), 'type': 'int'},
    'mtry': {'range': (2, 10), 'type': 'int'}
}

# Random grid (4^4 = 256 combinations, sample only 50)
grid = grid_random(param_info, size=50, seed=123)

# Tune
folds = vfold_cv(train_data, v=5, seed=123)
results = tune_grid(wf, folds, grid=grid)

# Analyze
top_10 = results.show_best('rmse', n=10, maximize=False)

# One-SE rule for simpler model
best_simple = results.select_by_one_std_err('rmse', maximize=False)
final_wf = finalize_workflow(wf, best_simple)

# Fit and evaluate
final_fit = final_wf.fit(train_data)
test_preds = final_fit.predict(test_data)
```

---

### Example 3: XGBoost Tuning (Advanced)

```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
from py_tune import tune, tune_grid, grid_random, finalize_workflow
from py_parsnip import boost_tree
from py_rsample import vfold_cv

# Multi-stage tuning strategy

# Stage 1: Coarse grid search (find general region)
spec_coarse = boost_tree(
    trees=tune(),
    tree_depth=tune(),
    learn_rate=tune(),
    min_n=tune()
).set_engine('xgboost')

wf = workflow().add_formula("target ~ .").add_model(spec_coarse)

param_info_coarse = {
    'trees': {'range': (100, 1000), 'type': 'int'},
    'tree_depth': {'range': (3, 10), 'type': 'int'},
    'learn_rate': {'range': (0.001, 0.3), 'trans': 'log'},
    'min_n': {'range': (5, 50), 'type': 'int'}
}

grid_coarse = grid_random(param_info_coarse, size=30, seed=42)
folds = vfold_cv(train_data, v=5, seed=42)

results_coarse = tune_grid(wf, folds, grid=grid_coarse)
best_coarse = results_coarse.select_best('rmse', maximize=False)
print("Coarse search best:", best_coarse)

# Stage 2: Fine grid search (refine around best region)
spec_fine = boost_tree(
    trees=tune(),
    tree_depth=best_coarse['tree_depth'],  # Fix from stage 1
    learn_rate=tune(),
    min_n=best_coarse['min_n']  # Fix from stage 1
).set_engine('xgboost')

wf_fine = workflow().add_formula("target ~ .").add_model(spec_fine)

# Narrow ranges around coarse best
param_info_fine = {
    'trees': {
        'range': (
            max(100, int(best_coarse['trees'] * 0.7)),
            int(best_coarse['trees'] * 1.3)
        ),
        'type': 'int'
    },
    'learn_rate': {
        'range': (
            best_coarse['learn_rate'] * 0.5,
            best_coarse['learn_rate'] * 2.0
        ),
        'trans': 'log'
    }
}

grid_fine = grid_regular(param_info_fine, levels=7)
results_fine = tune_grid(wf_fine, folds, grid=grid_fine)

best_fine = results_fine.select_best('rmse', maximize=False)
print("Fine search best:", best_fine)

# Finalize with best from fine search
final_params = {
    'trees': best_fine['trees'],
    'tree_depth': best_coarse['tree_depth'],
    'learn_rate': best_fine['learn_rate'],
    'min_n': best_coarse['min_n']
}

# Rebuild workflow with all parameters
spec_final = boost_tree(
    trees=final_params['trees'],
    tree_depth=final_params['tree_depth'],
    learn_rate=final_params['learn_rate'],
    min_n=final_params['min_n']
).set_engine('xgboost')

wf_final = workflow().add_formula("target ~ .").add_model(spec_final)
final_fit = wf_final.fit(train_data)
```

---

### Example 4: Time Series Tuning

```python title="Illustrative: NameError. NameError: name 'pd' is not defined. Did you mean: 'id'?"
from py_tune import tune, tune_grid, grid_regular, finalize_workflow
from py_parsnip import linear_reg
from py_rsample import time_series_cv

# Time series data
ts_data = pd.DataFrame({
    'date': pd.date_range('2018-01-01', periods=1000, freq='D'),
    'sales': np.random.randn(1000).cumsum() + 100,
    'trend': range(1000),
    'day_of_week': (pd.date_range('2018-01-01', periods=1000, freq='D').dayofweek)
})

# Time series CV (expanding window)
ts_folds = time_series_cv(
    ts_data,
    date_column='date',
    initial='1 year',
    assess='1 month',
    skip='15 days',
    cumulative=True
)

# Tune model
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("sales ~ trend + day_of_week").add_model(spec)

param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

results = tune_grid(wf, ts_folds, grid=5, param_info=param_info)

# Select best
best = results.select_best('rmse', maximize=False)
final_wf = finalize_workflow(wf, best)

# Fit and forecast
final_fit = final_wf.fit(ts_data[:900])
forecast = final_fit.predict(ts_data[900:])
```

---

### Example 5: Model Comparison with fit_resamples()

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
from py_tune import fit_resamples
from py_parsnip import linear_reg, rand_forest, boost_tree

# Define multiple model types
models = {
    'linear': linear_reg(),
    'ridge': linear_reg(penalty=0.1, mixture=0),
    'lasso': linear_reg(penalty=0.1, mixture=1),
    'elastic_net': linear_reg(penalty=0.1, mixture=0.5),
    'random_forest': rand_forest(trees=500).set_mode('regression'),
    'xgboost': boost_tree(trees=500, tree_depth=6).set_engine('xgboost')
}

# Evaluate each model
folds = vfold_cv(train_data, v=10, seed=42)
results = {}

for name, model in models.items():
    print(f"Evaluating {name}...")
    wf = workflow().add_formula("target ~ .").add_model(model)
    results[name] = fit_resamples(wf, folds)

# Compare performance
comparison = []
for name, res in results.items():
    metrics = res.collect_metrics()
    rmse_values = metrics[metrics['metric'] == 'rmse']['value']
    comparison.append({
        'model': name,
        'mean_rmse': rmse_values.mean(),
        'std_rmse': rmse_values.std()
    })

comparison_df = pd.DataFrame(comparison).sort_values('mean_rmse')
print(comparison_df)

# Select best model type for further tuning
best_model_name = comparison_df.iloc[0]['model']
print(f"\nBest model: {best_model_name}")
```

---

## Best Practices

### 1. Parameter Grid Design

**Regular vs Random Grids:**

```python title="Illustrative: NameError. NameError: name 'grid_regular' is not defined"
# Use REGULAR grid when:
# - 1-2 parameters (full coverage feasible)
# - Narrow, well-understood range
# - Discrete parameter choices

param_info = {
    'penalty': {'values': [0.001, 0.01, 0.1, 1.0]},
    'mixture': {'values': [0, 0.5, 1.0]}
}
grid = grid_regular(param_info)  # 4 × 3 = 12 configs

# Use RANDOM grid when:
# - 3+ parameters (exponential explosion)
# - Wide parameter ranges
# - Initial exploration phase

param_info = {
    'param1': {'range': (0, 1)},
    'param2': {'range': (0, 100)},
    'param3': {'range': (0.001, 10), 'trans': 'log'},
    'param4': {'range': (5, 50), 'type': 'int'}
}
# Regular: 3^4 = 81 configs
# Random: control exact number
grid = grid_random(param_info, size=30, seed=42)
```

---

### 2. Transformation Choice

**Use log transformation for exponential-scale parameters:**

```python
# Penalty, learning rate (log scale)
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'learn_rate': {'range': (0.0001, 0.1), 'trans': 'log'}
}

# Linear parameters (identity scale)
param_info = {
    'mixture': {'range': (0, 1)},  # Alpha in elastic net
    'dropout': {'range': (0, 0.5)}  # Dropout rate
}

# Tree depth, number of samples (identity scale for small ranges)
param_info = {
    'tree_depth': {'range': (3, 15)},
    'min_n': {'range': (5, 50)}
}

# Number of trees (log or identity depending on range)
param_info = {
    'trees': {'range': (100, 1000), 'type': 'int'}  # Log might help
}
```

---

### 3. Multi-Stage Tuning Strategy

**For complex models with many parameters:**

```python title="Illustrative: NameError. NameError: name 'grid_random' is not defined"
# Stage 1: Coarse search (all parameters, wide range)
param_info_stage1 = {
    'param1': {'range': (0.001, 1), 'trans': 'log'},
    'param2': {'range': (10, 1000), 'type': 'int'},
    'param3': {'range': (0, 1)}
}
grid1 = grid_random(param_info_stage1, size=50, seed=42)
results1 = tune_grid(wf, folds, grid=grid1)
best1 = results1.select_best('rmse', maximize=False)

# Stage 2: Fine search (narrow range around best)
param_info_stage2 = {
    'param1': {
        'range': (best1['param1'] * 0.5, best1['param1'] * 2.0),
        'trans': 'log'
    },
    'param2': {
        'range': (best1['param2'] - 100, best1['param2'] + 100),
        'type': 'int'
    }
}
grid2 = grid_regular(param_info_stage2, levels=7)
results2 = tune_grid(wf, folds, grid=grid2)
best2 = results2.select_best('rmse', maximize=False)
```

---

### 4. Cross-Validation Strategy

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Standard data: k-fold CV
folds = vfold_cv(data, v=10, seed=42)

# Time series: expanding window
ts_folds = time_series_cv(
    data,
    date_column='date',
    initial='2 years',
    assess='3 months',
    skip='1 month',
    cumulative=True
)

# Small data: repeated CV
from py_rsample import vfold_cv
folds = vfold_cv(data, v=5, repeats=3, seed=42)

# Stratified for classification
folds = vfold_cv(data, v=5, strata='class_column', seed=42)
```

---

### 5. Quantile Regression with Gradient Boosting

XGBoost and LightGBM engines support quantile regression via the `quantile_alpha` parameter. This is useful for prediction intervals and probabilistic forecasting. **Note:** CatBoost does not support quantile regression.

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
from py_parsnip import boost_tree

# Single quantile
spec = boost_tree(trees=500, quantile=0.9).set_engine('xgboost')

# Multiple quantiles (prediction intervals)
spec = boost_tree(trees=500, quantiles=[0.1, 0.5, 0.9]).set_engine('xgboost')

# Evaluate with pinball_loss metric
from py_yardstick import metric_set, pinball_loss
my_metrics = metric_set(pinball_loss)
results = tune_grid(wf, folds, grid=grid, metrics=my_metrics)
```

---

### 6. Row-Aligned CV Metrics

When recipes remove rows (e.g., `step_naomit()` after `step_lag()`), CV metrics are calculated on the baked data to ensure truth/prediction alignment. The alignment uses `iloc[-len:]` (not `iloc[:len]`) to correctly handle time series data where leading rows may be dropped.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Recipe that removes rows
rec = (recipe()
    .step_lag(['sales'], lags=[1, 2, 3])
    .step_naomit())  # Removes first 3 rows (NaN from lags)

# CV metrics will correctly align on remaining rows
results = tune_grid(wf, folds, grid=grid, metrics=my_metrics)
# No manual row alignment needed - handled automatically
```

---

### 7. Metric Selection

```python title="Illustrative: NameError. NameError: name 'metric_set' is not defined"
# Regression: primary metric + diagnostics
my_metrics = metric_set(
    rmse,        # Primary: overall error
    mae,         # Robust to outliers
    r_squared    # Variance explained
)

# Probabilistic forecasting: use CRPS or pinball_loss
from py_yardstick import crps, pinball_loss
prob_metrics = metric_set(crps)  # For probabilistic models

# Compare models across multiple metrics
results = tune_grid(wf, folds, grid=grid, metrics=my_metrics)

# Rank by primary
best_rmse = results.select_best('rmse', maximize=False)

# Check other metrics for best config
best_config = results.show_best('rmse', n=1, maximize=False).iloc[0]['.config']
all_metrics = results.collect_metrics()
config_metrics = all_metrics[all_metrics['.config'] == best_config]
print(config_metrics.groupby('metric')['value'].mean())
```

---

### 8. Computational Budget Management

```python title="Illustrative: NameError. NameError: name 'grid' is not defined"
# Calculate expected runtime
n_configs = len(grid)
n_folds = len(folds)
total_fits = n_configs * n_folds

# Example: 50 configs × 5 folds = 250 fits
# If each fit takes 10 seconds = 2500 seconds = 42 minutes (sequential)
# With 4 cores: ~625 seconds = 10 minutes (parallel)

# Strategies for large budgets:
# 1. Use parallel processing (recommended)
results = tune_grid(wf, folds, grid=grid, n_jobs=-1)  # Use all cores

# 2. Reduce folds (faster but less robust)
folds = vfold_cv(data, v=3, seed=42)  # Instead of 10

# 3. Use random grid with smaller size
grid = grid_random(param_info, size=20, seed=42)  # Instead of 50

# 4. Use racing methods for early elimination
from py_tune import tune_race_anova, control_race
ctrl = control_race(burn_in=3, alpha=0.05, verbose_elim=True)
results = tune_race_anova(wf, folds, grid=grid, control=ctrl)

# 5. Use Bayesian optimization for efficient search
from py_tune import tune_bayes, control_bayes
ctrl = control_bayes(n_initial=10, n_iter=30, verbose=True)
results = tune_bayes(wf, folds, param_info=param_info, control=ctrl)

# 6. Early stopping for iterative models
spec = boost_tree(
    trees=tune(),
    stop_iter=10  # Stop if no improvement for 10 iterations
).set_engine('xgboost')
```

---

### 9. Reproducibility

```python title="Illustrative: NameError. NameError: name 'grid_random' is not defined"
# Always set seeds for reproducibility

# Grid generation
grid = grid_random(param_info, size=30, seed=42)

# CV splits
folds = vfold_cv(data, v=5, seed=42)

# Time series CV
ts_folds = time_series_cv(
    data,
    date_column='date',
    initial='2 years',
    assess='3 months'
)  # time_series_cv has no seed argument: the split is deterministic

# Model-level randomness
spec = rand_forest(trees=500).set_mode('regression')
wf = workflow().add_formula("y ~ .").add_model(spec)

# rand_forest() takes mtry/trees/min_n/engine only, so it has no seed argument.
# The sklearn engine defaults random_state to 42 and lets a user override it
# (py_parsnip/engines/sklearn_rand_forest.py: model_args.setdefault("random_state", 42)).
spec = rand_forest(trees=500).set_mode('regression')
```

---

### 10. Overfitting Prevention

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# 1. Use one-standard-error rule
best_simple = results.select_by_one_std_err('rmse', maximize=False)

# 2. Regularization in parameter space
param_info = {
    'penalty': {'range': (0.01, 1.0), 'trans': 'log'},  # Exclude very small
    'trees': {'range': (100, 500)}  # Cap at moderate size
}

# 3. Monitor train vs validation gap
control = {'save_pred': True}
results = tune_grid(wf, folds, grid=grid, control=control)

# Calculate per-fold performance
all_metrics = results.collect_metrics()
fold_performance = all_metrics.groupby(['.config', '.resample'])['value'].mean()

# Check variance across folds (high variance = overfitting)
config_variance = all_metrics.groupby('.config')['value'].std()

# 4. Hold-out test set (separate from CV)
final_fit = final_wf.fit(train_data)
test_preds = final_fit.predict(test_data)
test_rmse = rmse(test_data['target'], test_preds['.pred'])

# Compare CV RMSE to test RMSE
cv_rmse = results.show_best('rmse', n=1, maximize=False).iloc[0]['mean']
print(f"CV RMSE: {cv_rmse:.4f}")
print(f"Test RMSE: {test_rmse.iloc[0]['value']:.4f}")
```

---

### 11. Debugging Failed Configurations

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
# tune_grid prints warnings for failed configs
# Example output:
# "Warning: Config config_015, Fold 3 failed: Invalid parameter combination"

# Investigate failed configs
results = tune_grid(wf, folds, grid=grid)

# Check which configs succeeded
successful_configs = results.metrics['.config'].unique()
all_configs = grid['.config'].tolist()
failed_configs = [c for c in all_configs if c not in successful_configs]

print(f"Failed configs: {failed_configs}")

# Get parameter values for failed configs
failed_params = grid[grid['.config'].isin(failed_configs)]
print(failed_params)

# Common failure reasons:
# - Invalid parameter combinations (e.g., min_n > n_samples)
# - Numerical issues (e.g., penalty too small)
# - Convergence failures

# Fix by adjusting parameter ranges
param_info = {
    'min_n': {'range': (5, 50), 'type': 'int'},  # Ensure min_n reasonable
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'}  # Avoid too small
}
```

---

### 12. Saving and Loading Results

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
import pickle

# Save results
with open('tune_results.pkl', 'wb') as f:
    pickle.dump(results, f)

# Load results
with open('tune_results.pkl', 'rb') as f:
    results = pickle.load(f)

# Re-analyze
best = results.select_best('rmse', maximize=False)
final_wf = finalize_workflow(wf, best)

# Save final model
with open('final_model.pkl', 'wb') as f:
    pickle.dump(final_fit, f)
```

---

## WorkflowSet Integration

**NEW (2025-11-11):** py_tune integrates seamlessly with WorkflowSet for multi-model comparison with hyperparameter tuning.

### Overview

WorkflowSet allows you to tune multiple workflows simultaneously:
- Test different preprocessing strategies
- Compare multiple model types
- Find best preprocessing + model + hyperparameters combination
- Efficient parallel evaluation

### Basic Usage

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest
from py_tune import tune, grid_regular
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# Define multiple formulas (preprocessing strategies)
formulas = [
    'y ~ x1 + x2',
    'y ~ x1 + x2 + x3',
    'y ~ x1 + x2 + I(x1*x2)',  # Interaction term
]

# Define tunable models
models = [
    linear_reg(penalty=tune(), mixture=tune()),
    rand_forest(trees=tune(), min_n=tune()).set_mode('regression')
]

# Create all combinations (3 formulas × 2 models = 6 workflows)
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Create CV folds
folds = vfold_cv(train_data, v=5)

# Define parameter grids per model
param_info_linear = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

param_info_rf = {
    'trees': {'range': (100, 500), 'type': 'int'},
    'min_n': {'range': (2, 10), 'type': 'int'}
}

# Note: Currently must tune each workflow manually
# Future: WorkflowSet may support automatic grid-based tuning
```

### Manual Multi-Workflow Tuning

Current best practice is to tune each workflow separately:

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
from py_tune import tune_grid

results_dict = {}

for wf_id in wf_set.workflow_ids:
    wf = wf_set[wf_id]

    # Get model type to select appropriate grid
    model_type = wf.extract_spec_parsnip().model_type

    if model_type == 'linear_reg':
        param_info = param_info_linear
        grid = grid_regular(param_info, levels=5)
    elif model_type == 'rand_forest':
        param_info = param_info_rf
        grid = grid_regular(param_info, levels=3)
    else:
        continue  # Skip models without tune() markers

    # Tune this workflow
    results = tune_grid(wf, folds, grid=grid, metrics=metric_set(rmse, mae))
    results_dict[wf_id] = results

    print(f"Tuned {wf_id}")

# Compare best configurations across all workflows
comparison = []
for wf_id, results in results_dict.items():
    best = results.select_best('rmse', maximize=False)
    best_metrics = results.show_best('rmse', n=1, maximize=False)

    comparison.append({
        'workflow': wf_id,
        'best_rmse': best_metrics.iloc[0]['mean'],
        'best_params': best
    })

comparison_df = pd.DataFrame(comparison).sort_values('best_rmse')
print("\nBest Tuned Workflows:")
print(comparison_df)

# Select overall best workflow
best_wf_id = comparison_df.iloc[0]['workflow']
best_params = comparison_df.iloc[0]['best_params']

# Finalize and fit
from py_tune import finalize_workflow
best_wf = wf_set[best_wf_id]
final_wf = finalize_workflow(best_wf, best_params)
final_fit = final_wf.fit(train_data)
```

### With Recipes

Tune recipe parameters alongside model parameters:

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_recipes import recipe
from py_tune import tune

# Define tunable recipe
rec = (
    recipe()
    .step_normalize()
    .step_pca(num_comp=tune(id='pca_components'))
)

# Define tunable model
spec = linear_reg(penalty=tune(id='penalty'))

# Create workflow
wf = workflow().add_recipe(rec).add_model(spec)

# Define parameter grid (includes both recipe and model params)
param_info = {
    'pca_components': {'range': (2, 10), 'type': 'int'},
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'}
}

# Tune (tunes both recipe and model together)
results = tune_grid(wf, folds, grid=4, param_info=param_info)
best = results.select_best('rmse', maximize=False)
# Returns: {'pca_components': 5, 'penalty': 0.0316}
```

### Grouped/Panel Data Tuning

Combine tuning with grouped modeling:

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_workflowsets import WorkflowSet
from py_tune import tune, tune_grid

# Define tunable model
spec = linear_reg(penalty=tune(), mixture=tune())

formulas = ['y ~ x1', 'y ~ x1 + x2']
wf_set = WorkflowSet.from_cross(preproc=formulas, models=[spec])

# Tune each workflow on full training data
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

tuned_workflows = {}
for wf_id in wf_set.workflow_ids:
    wf = wf_set[wf_id]
    results = tune_grid(wf, folds, grid=5, param_info=param_info)
    best = results.select_best('rmse', maximize=False)
    tuned_workflows[wf_id] = finalize_workflow(wf, best)

# Now fit each tuned workflow on grouped data
for wf_id, tuned_wf in tuned_workflows.items():
    nested_fit = tuned_wf.fit_nested(train_data, group_col='store_id')
    # Each store gets model with best hyperparameters
```

---

## Additional Parallel Processing Examples

### Parallel Grid Search

The `n_jobs` parameter enables built-in parallel processing:

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
# Standard sequential tuning
results = tune_grid(wf, folds, grid=grid)

# Parallel tuning with all cores (3-6x speedup)
results = tune_grid(wf, folds, grid=grid, n_jobs=-1)

# Parallel tuning with 4 cores
results = tune_grid(wf, folds, grid=grid, n_jobs=4)
```

### Combining with WorkflowSet

For maximum efficiency, combine parallel tuning with WorkflowSet:

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_workflowsets import WorkflowSet
from py_tune import tune_grid, grid_random

# Create workflow set
formulas = ['y ~ x1', 'y ~ x1 + x2', 'y ~ .']
models = [linear_reg(penalty=tune(), mixture=tune())]
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}
}

# Tune each workflow with parallel execution
results_dict = {}
for wf_id in wf_set.workflow_ids:
    wf = wf_set[wf_id]
    grid = grid_random(param_info, size=30, seed=42)
    results = tune_grid(wf, folds, grid=grid, n_jobs=-1)  # Parallel
    results_dict[wf_id] = results
```

### Performance Tips

**1. Use Random Grids for Large Parameter Spaces**

```python title="Illustrative: NameError. NameError: name 'grid_regular' is not defined"
# Instead of: 10 × 10 × 10 = 1000 configs
grid_full = grid_regular(param_info, levels=10)

# Use: 50 random samples
grid_rand = grid_random(param_info, size=50, seed=42)

# Reduction: 1000 → 50 configs (20× faster)
```

**2. Combine Parallel Processing with Fewer Folds**

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Large grid with parallel + reduced folds
folds = vfold_cv(data, v=5, seed=42)  # 5 folds
results = tune_grid(wf, folds, grid=100, param_info=param_info, n_jobs=-1)

# Total: 100 × 5 = 500 fits, parallelized across all cores
```

**3. Use Racing Methods for Early Elimination**

```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
from py_tune import tune_race_anova, control_race

# Racing eliminates poor configs early, saving computation
ctrl = control_race(burn_in=3, alpha=0.05, verbose_elim=True)
results = tune_race_anova(wf, folds, grid=50, param_info=param_info, control=ctrl)

# May evaluate only 20-30% of configurations fully
```

**4. Use Bayesian Optimization for Efficient Search**

```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
from py_tune import tune_bayes, control_bayes

# Bayesian optimization finds good configs with fewer evaluations
ctrl = control_bayes(n_initial=10, n_iter=30, verbose=True)
results = tune_bayes(wf, folds, param_info=param_info, control=ctrl)

# Only 40 configurations evaluated vs. potentially hundreds
```

**5. Tune on Sample, Finalize on Full Data**

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
# Tune on 20% sample
sample_data = train_data.sample(frac=0.2, random_state=42)
folds_sample = vfold_cv(sample_data, v=5)

results = tune_grid(wf, folds_sample, grid=grid, n_jobs=-1)
best = results.select_best('rmse', maximize=False)

# Finalize and fit on full data
final_wf = finalize_workflow(wf, best)
final_fit = final_wf.fit(train_data)  # Full data
```

**6. Profile Your Tuning Time**

```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
import time

start = time.time()
results = tune_grid(wf, folds, grid=grid, n_jobs=-1)
elapsed = time.time() - start

n_configs = len(results.grid)
n_folds = len(folds)
total_fits = n_configs * n_folds

print(f"Total time: {elapsed:.1f} seconds (parallel)")
print(f"Total fits: {total_fits}")
print(f"Effective time per fit: {elapsed / total_fits:.2f} seconds")
```

---

## Troubleshooting

### Issue 1: KeyError with Metric Names

**Problem:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid=grid)
top_5 = results.show_best('RMSE', n=5, maximize=False)
# KeyError: 'RMSE'
```

**Cause:** Metric names are case-sensitive and lowercase.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Correct metric names (all lowercase)
top_5 = results.show_best('rmse', n=5, maximize=False)  # ✓
top_5 = results.show_best('mae', n=5, maximize=False)   # ✓
top_5 = results.show_best('r_squared', n=5, maximize=False)  # ✓

# Wrong: capitalized
top_5 = results.show_best('RMSE', n=5, maximize=False)  # ✗
```

**Available Metrics:**
- Regression: `'rmse'`, `'mae'`, `'mape'`, `'smape'`, `'r_squared'`, `'adj_r_squared'`, `'rse'`, `'mda'`, `'mase'`
- Probabilistic: `'crps'` (Continuous Ranked Probability Score), `'pinball_loss'` (quantile regression)
- Classification: `'accuracy'`, `'precision'`, `'recall'`, `'f1'`, `'specificity'`

---

### Issue 2: Empty Grid DataFrame

**Problem:**
```python title="Illustrative: NameError. NameError: name 'grid_regular' is not defined"
grid = grid_regular(param_info, levels=5)
results = tune_grid(wf, folds, grid=grid)
# len(results.grid) == 0
```

**Cause:** `param_info` parameter names don't match `tune()` marker IDs.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Ensure parameter names match
spec = linear_reg(penalty=tune(id='penalty'), mixture=tune(id='mixture'))

# param_info keys must match tune IDs
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},  # ✓ Matches
    'mixture': {'range': (0, 1)}                         # ✓ Matches
}

# Wrong: mismatched names
param_info = {
    'alpha': {'range': (0.001, 1.0), 'trans': 'log'},   # ✗ No match
    'l1_ratio': {'range': (0, 1)}                       # ✗ No match
}
```

---

### Issue 3: tune_grid() Returns Constant Metrics

**Problem:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
results = tune_grid(wf, folds, grid=grid)
all_results = results.show_best('rmse', n=len(results.grid), maximize=False)
# All configs have same RMSE (0.523)
```

**Cause:** Workflow has no `tune()` markers, or grid doesn't vary the tuned parameters.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Check 1: Verify tune() markers exist
spec = linear_reg(penalty=tune(), mixture=tune())  # ✓ Has tune()

# Check 2: Verify grid has variation
grid = grid_regular(param_info, levels=5)
print(grid)
#    penalty  mixture
# 0  0.001    0.0
# 1  0.001    0.25
# 2  0.001    0.5
# ...  (should have different values)

# Check 3: Verify grid applied correctly
results = tune_grid(wf, folds, grid=grid)
print(results.grid)  # Should match input grid

# Common mistake: using fit_resamples() instead of tune_grid()
# fit_resamples() evaluates single config (no tuning)
```

---

### Issue 4: ValueError - Grid and tune() Mismatch

**Problem:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
spec = linear_reg(penalty=tune())  # Only 1 parameter
param_info = {
    'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
    'mixture': {'range': (0, 1)}  # Extra parameter
}
grid = grid_regular(param_info, levels=5)
results = tune_grid(wf, folds, grid=grid)
# ValueError or unexpected behavior
```

**Cause:** Grid includes parameters not marked with `tune()`.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Option 1: Add tune() for all grid parameters
spec = linear_reg(penalty=tune(), mixture=tune())  # ✓ Both tuned

# Option 2: Remove extra parameters from grid
param_info = {'penalty': {'range': (0.001, 1.0), 'trans': 'log'}}  # ✓ Only tuned param
```

---

### Issue 5: Memory Issues with Large Grids

**Problem:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
# 10 × 10 × 10 × 10 = 10,000 configs
results = tune_grid(wf, folds, grid=10, param_info=param_info_4d)
# MemoryError or very slow
```

**Cause:** Exponential growth of grid size with number of parameters.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'param_info_4d' is not defined"
# Use random grid instead
from py_tune import grid_random

# Only 100 random samples instead of 10,000
grid = grid_random(param_info_4d, size=100, seed=42)
results = tune_grid(wf, folds, grid=grid)

# Or reduce levels
grid = grid_regular(param_info_4d, levels=3)  # 3^4 = 81 configs
```

---

### Issue 6: Tuning Takes Too Long

**Problem:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
# Estimated 2 hours for tuning
results = tune_grid(wf, folds, grid=grid)
```

**Cause:** Large grid × many folds × complex model.

**Solutions:**

**1. Reduce grid size:**
```python title="Illustrative: NameError. NameError: name 'grid_random' is not defined"
# Use fewer levels or random grid
grid = grid_random(param_info, size=20, seed=42)  # Instead of 100
```

**2. Reduce number of folds:**
```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# 3 folds instead of 10
folds = vfold_cv(train_data, v=3)
```

**3. Tune on sample:**
```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
# Tune on 20% sample
sample = train_data.sample(frac=0.2, random_state=42)
folds_sample = vfold_cv(sample, v=5)
results = tune_grid(wf, folds_sample, grid=grid)

# Finalize and fit on full data
best = results.select_best('rmse', maximize=False)
final_wf = finalize_workflow(wf, best)
final_fit = final_wf.fit(train_data)  # Full data
```

**4. Use simpler model for initial tuning:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Start with linear model to find good preprocessing
spec_simple = linear_reg(penalty=tune())
wf_simple = workflow().add_formula("y ~ .").add_model(spec_simple)
results_simple = tune_grid(wf_simple, folds, grid=10)

# Then use complex model with narrowed search
spec_complex = boost_tree(trees=tune())
wf_complex = workflow().add_formula("y ~ .").add_model(spec_complex)
# Use insights from simple model to narrow grid
```

---

### Issue 7: Different Results Each Run

**Problem:**
```python title="Illustrative: NameError. NameError: name 'tune_grid' is not defined"
# Run 1
results1 = tune_grid(wf, folds, grid=grid_random(param_info, size=20))
best1 = results1.select_best('rmse', maximize=False)

# Run 2 (different results!)
results2 = tune_grid(wf, folds, grid=grid_random(param_info, size=20))
best2 = results2.select_best('rmse', maximize=False)

# best1 != best2
```

**Cause:** Random grid generation without seed.

**Solution:**
```python title="Illustrative: NameError. NameError: name 'grid_random' is not defined"
# Set seed for reproducibility
grid = grid_random(param_info, size=20, seed=42)  # ✓ Reproducible

# Also set seeds for CV folds and models if applicable
from py_rsample import vfold_cv
folds = vfold_cv(train_data, v=5, seed=42)

# For models with randomness (e.g., rand_forest)
import numpy as np
np.random.seed(42)
```

---

### Issue 8: select_by_one_std_err() Returns Same as select_best()

**Problem:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
best = results.select_best('rmse', maximize=False)
simple = results.select_by_one_std_err('rmse', maximize=False)
# best == simple (always)
```

**Cause:** All configurations have very different performance (large separation).

**Solution:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Check metric distribution
all_results = results.show_best('rmse', n=len(results.grid), maximize=False)
print(all_results['mean'].describe())

# If std is large relative to mean, one-SE rule has no effect
# This is expected when configurations are very different

# Interpretation: The best model is clearly best (not within 1 SE of others)
# Use select_best() in this case - simplicity doesn't trade off performance
```

---

### Issue 9: No Improvement Over Baseline

**Problem:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Baseline model (no tuning)
baseline = linear_reg().fit(train_data, "y ~ .")
baseline_rmse = 0.523

# Tuned model
results = tune_grid(wf, folds, grid=grid)
best = results.select_best('rmse', maximize=False)
final_wf = finalize_workflow(wf, best)
final_fit = final_wf.fit(train_data)
tuned_rmse = 0.522  # Barely better!
```

**Causes & Solutions:**

**1. Parameter ranges too narrow:**
```python
# Too narrow (little variation)
param_info = {'penalty': {'range': (0.09, 0.11), 'trans': 'log'}}

# Better (wide range)
param_info = {'penalty': {'range': (0.001, 1.0), 'trans': 'log'}}
```

**2. Model not sensitive to parameters:**
```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Some models don't benefit much from tuning (e.g., simple linear regression)
# Try different model types:
models = [linear_reg(), rand_forest(), boost_tree()]
```

**3. Need feature engineering, not just tuning:**
```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
# Add recipe preprocessing
from py_recipes import recipe

rec = (
    recipe()
    .step_normalize()
    .step_poly(degree=2, columns=['category'])  # Add polynomial features
    .step_interact(interactions=[('x1', 'x2')])      # Add interactions
)

wf = workflow().add_recipe(rec).add_model(spec)
```

---

### Common Patterns Cheat Sheet

### Pattern 1: Quick Tuning Pipeline

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_tune import tune, tune_grid, grid_regular, finalize_workflow
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv

# Define → Grid → Tune → Finalize → Fit
spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)
param_info = {'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
              'mixture': {'range': (0, 1)}}
folds = vfold_cv(train_data, v=5)
results = tune_grid(wf, folds, grid=5, param_info=param_info)
best = results.select_best('rmse', maximize=False)
final_wf = finalize_workflow(wf, best)
final_fit = final_wf.fit(train_data)
```

### Pattern 2: Model Comparison

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_tune import fit_resamples

models = {'linear': linear_reg(), 'rf': rand_forest().set_mode('regression')}
results = {name: fit_resamples(
    workflow().add_formula("y ~ .").add_model(model), folds
) for name, model in models.items()}
comparison = {name: res.collect_metrics().groupby('metric')['value'].mean()
              for name, res in results.items()}
```

### Pattern 3: Time Series Tuning

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import time_series_cv

ts_folds = time_series_cv(data, date_column='date', initial='2 years',
                          assess='3 months', cumulative=True)
results = tune_grid(wf, ts_folds, grid=grid)
```

---

## Summary Table

### Core Functions

| Function | Purpose | Returns |
|----------|---------|---------|
| `tune(id)` | Mark parameter for tuning | TuneParameter |
| `grid_regular(param_info, levels)` | Regular grid | DataFrame |
| `grid_random(param_info, size, seed)` | Random grid | DataFrame |
| `finalize_workflow(wf, params)` | Apply best params | Workflow |

### 8 Tuning Methods

| Function | Purpose | Returns |
|----------|---------|---------|
| `tune_grid(wf, resamples, grid, n_jobs, ...)` | Exhaustive grid search CV | TuneResults |
| `fit_resamples(wf, resamples, n_jobs, ...)` | Evaluate single config | TuneResults |
| `tune_random(wf, resamples, param_info, size, ...)` | Random search (wraps grid_random + tune_grid) | TuneResults |
| `tune_race_anova(wf, resamples, grid, control)` | Racing with ANOVA elimination | TuneResults |
| `tune_race_win_loss(wf, resamples, grid, control)` | Racing with Bradley-Terry model | TuneResults |
| `tune_sim_anneal(wf, resamples, param_info, control)` | Simulated annealing optimization | TuneResults |
| `tune_bayes(wf, resamples, param_info, control)` | Gaussian Process Bayesian optimization | TuneResults |

### Control Objects

| Class | Factory | Used By |
|-------|---------|---------|
| `RaceControl` | `control_race()` | `tune_race_anova()`, `tune_race_win_loss()` |
| `SimAnnealControl` | `control_sim_anneal()` | `tune_sim_anneal()` |
| `BayesControl` | `control_bayes()` | `tune_bayes()` |

### TuneResults Methods

| Method | Purpose | Returns |
|--------|---------|---------|
| `collect_metrics()` | Get all metrics | DataFrame |
| `collect_predictions()` | Get all predictions | DataFrame |
| `show_best(metric, n)` | Top n configs | DataFrame |
| `select_best(metric)` | Best params | Dict |
| `select_by_one_std_err(metric)` | Simpler model (1-SE rule) | Dict |

---

## Related Guides

**Core References:**
- [COMPLETE_MODEL_REFERENCE.md](./COMPLETE_MODEL_REFERENCE.md) - 78 model spec files, many support hyperparameter tuning
- [COMPLETE_WORKFLOW_REFERENCE.md](./COMPLETE_WORKFLOW_REFERENCE.md) - Workflow composition for tuning pipelines
- [COMPLETE_WORKFLOWSET_REFERENCE.md](./COMPLETE_WORKFLOWSET_REFERENCE.md) - Multi-model comparison framework
- [COMPLETE_RECIPE_REFERENCE.md](./COMPLETE_RECIPE_REFERENCE.md) - 184 recipe step methods (some tunable)

**Advanced Topics:**
- [COMPLETE_PANEL_GROUPED_GUIDE.md](./COMPLETE_PANEL_GROUPED_GUIDE.md) - Tuning with grouped/panel data
- [FORECASTING_GROUPED_ANALYSIS.md](./FORECASTING_GROUPED_ANALYSIS.md) - Time series tuning workflows

**Getting Started:**
- [REFERENCE_DOCUMENTATION_SUMMARY.md](./REFERENCE_DOCUMENTATION_SUMMARY.md) - Documentation index

**Example Notebooks:**
- `examples/10_tune_demo.ipynb` - Hyperparameter tuning demonstration
- `examples/11_workflowsets_demo.ipynb` - Multi-model comparison with tuning

---

## Summary Statistics

**Library Coverage:**
- 1028 test files under `tests/` (31 under `tests/test_tune/`)
- 77 active model specs and 99 engines (most support hyperparameter tuning)
- 8 tuning methods (grid, random, resamples, racing ANOVA, racing BT, simulated annealing, Bayesian, genetic)
- 3 control objects (RaceControl, SimAnnealControl, BayesControl)
- 2 grid generation strategies (regular and random)
- Full parallel processing support via `n_jobs` parameter
- 4 TuneResults selection methods

**Key Features:**
- Declarative parameter marking with `tune()`
- Regular and random grid generation
- 8 tuning methods for different use cases:
  - `tune_grid()` - Exhaustive grid search
  - `fit_resamples()` - Evaluate without tuning
  - `tune_random()` - Random search (convenience wrapper)
  - `tune_race_anova()` - Statistical racing with ANOVA
  - `tune_race_win_loss()` - Bradley-Terry racing
  - `tune_sim_anneal()` - Simulated annealing
  - `tune_bayes()` - Bayesian optimization
- `tune_genetic()` - Genetic algorithm optimization
- Parallel processing with `n_jobs` parameter (3-6x speedup)
- Three selection strategies: best, one-SE, custom
- Integration with WorkflowSet for multi-model tuning
- Comprehensive troubleshooting (9 common issues documented)

**Recent Features (v1.0.2):**
- INT_PARAMS auto-detection expanded to 40 parameters across all grid/optimization methods
- `n_jobs=-1` OOM warning for 120+ group counts (use `n_jobs=-2` instead)
- 57 models, 67 engines (added lm_gam model)

**Features (2026-02-23):**
- `tune_random()` — convenience function for random search (7th tuning method)
- Full documentation of all 8 tuning methods
- `n_jobs` parameter on all 8 tuning functions for parallel processing (loky backend)
- `mlflow_tracking` and `mlflow_experiment_name` parameters on `tune_grid()` and `fit_resamples()`
- CRPS and pinball_loss probabilistic metrics available for quantile/probabilistic models
- Quantile regression support via XGBoost and LightGBM engines (NOT CatBoost)
- Row-aligned CV metrics for recipes that remove rows (e.g., step_naomit after step_lag)
- Control objects documentation (RaceControl, SimAnnealControl, BayesControl)
- Racing methods with early elimination
- Simulated annealing with configurable cooling schedules
- Bayesian optimization with acquisition functions (EI, PI, UCB)

**Code References:**
- Parameter marking: `py_tune/tune.py:tune()`, `TuneParameter`
- Grid generation: `py_tune/tune.py:grid_regular()`, `grid_random()`
- Core tuning: `py_tune/tune.py:tune_grid()`, `fit_resamples()`
- Racing tuning: `py_tune/tune_race_anova.py`, `py_tune/tune_race_win_loss.py`
- Advanced tuning: `py_tune/sim_anneal.py:tune_sim_anneal()`, `py_tune/bayes.py:tune_bayes()`
- Control objects: `py_tune/racing.py:RaceControl`, `py_tune/sim_anneal.py:SimAnnealControl`, `py_tune/bayes.py:BayesControl`
- Results analysis: `py_tune/tune.py:TuneResults`
- Selection methods: `show_best()`, `select_best()`, `select_by_one_std_err()`
- Finalization: `py_tune/tune.py:finalize_workflow()`

---

**End of Guide** | *Complete Hyperparameter Tuning Reference* | py-tidymodels v1.1.0
