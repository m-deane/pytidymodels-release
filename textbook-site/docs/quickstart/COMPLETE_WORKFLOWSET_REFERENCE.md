# Complete py_workflowsets Reference

**Module:** `py_workflowsets`
**Purpose:** Multi-model comparison framework for efficiently evaluating multiple preprocessing strategies and model specifications
**Documentation Date:** 2026-03-16
**Version:** v1.1.0 (78 model spec files, 99 engines on the default import, 184 recipe step methods)
**Library Status:** 1028 test files under `tests/` | 55 workflowset test files | 4 classes | 3 generator modules documented

---

## Table of Contents

1. [Overview](#overview)
2. [WorkflowSet Class](#workflowset-class)
3. [Formula Generation Functions](#formula-generation-functions)
4. [Recipe Grid Generation](#recipe-grid-generation)
5. [WorkflowSetResults Class](#workflowsetresults-class)
6. [WorkflowSetNestedResults Class](#workflowsetnestedresults-class)
7. [WorkflowSetNestedResamples Class](#workflowsetnestedresamples-class)
8. [Parallel Processing](#parallel-processing)
9. [Complete Usage Patterns](#complete-usage-patterns)
10. [Integration with Other Modules](#integration-with-other-modules)
11. [Best Practices](#best-practices)
12. [Common Patterns](#common-patterns)

---

## Overview

The `py_workflowsets` module provides a framework for comparing multiple modeling workflows in a systematic and efficient manner. It allows you to:

- Create cross-products of preprocessors (formulas/recipes) and models
- Evaluate all workflow combinations across resampling folds
- Compare and rank workflows by performance metrics
- Visualize results with automatic plotting
- Integrate with `py_tune` for hyperparameter tuning

**Key Benefits:**
- Reduces boilerplate code for multi-model comparison
- Ensures consistent evaluation across all workflows
- Provides standardized result format for easy analysis
- Supports parallel evaluation (designed for extensibility)

---

**Related:** for multi-round formula × model search with shortlisting and
resume, see [`ITERATIVE_WORKFLOW_SEARCH.md`](./ITERATIVE_WORKFLOW_SEARCH.md)
(`py_workflowsets.iterative_search`; Studio Formula search calls the same helper via `/api/formula-search`).

![WorkflowSet.from_cross is a Cartesian product: 3 formulas × 3 models = 9 workflows, then fit_resamples / tune_* / rank / desirability / pareto.](../images/quickstart/qs_from_cross.png)

![Style A: from_cross enumerates every formula × model; from_variants names DatasetVariant stacks and crosses them the same way.](../images/style-a/sa_ch15_from_variants.png)

---

## WorkflowSet Class

### Class Definition

```python title="WorkflowSet holds workflows plus an info table"
@dataclass
class WorkflowSet:
    """
    Collection of workflows for multi-model comparison.

    Attributes:
        workflows: Dictionary mapping workflow IDs to Workflow objects
        info: Metadata DataFrame about each workflow
    """
    workflows: Dict[str, Any]
    info: pd.DataFrame
```

### Attributes

#### `workflows: Dict[str, Any]`
Dictionary mapping workflow IDs to Workflow objects.

**Structure:**
```python title="Illustrative: syntax. ':' expected after dictionary key"
{
    "workflow_id_1": Workflow(...),
    "workflow_id_2": Workflow(...),
    ...
}
```

**Access Pattern:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Get specific workflow
wf = wf_set["workflow_id_1"]
wf = wf_set.workflows["workflow_id_1"]  # Equivalent

# Iterate over workflow IDs
for wf_id in wf_set:
    print(wf_id)
```

#### `info: pd.DataFrame`
Metadata DataFrame containing information about each workflow.

**Columns:**
- `wflow_id` (str): Workflow identifier
- `info` (str): Combined preprocessor and model type (e.g., "formula_linear_reg")
- `option` (str): Preprocessor ID or option name
- `preprocessor` (str): Preprocessor type ("formula", "recipe", or "none")
- `model` (str): Model type (e.g., "linear_reg", "rand_forest")

**Example:**
```python title="Illustrative: syntax. unexpected indent"
   wflow_id                info       option preprocessor       model
0  minimal_linear_reg_1  formula_linear_reg  minimal      formula  linear_reg
1  minimal_linear_reg_2  formula_linear_reg  minimal      formula  linear_reg
```

---

### Class Methods

#### `from_workflows()`

Create WorkflowSet from an explicit list of workflows.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
@classmethod
def from_workflows(
    cls,
    workflows: List[Any],
    ids: Optional[List[str]] = None
) -> WorkflowSet
```

**Parameters:**
- **`workflows`** (List[Any]):
  - List of Workflow objects, OR
  - List of (id, workflow) tuples
- **`ids`** (Optional[List[str]]):
  - List of IDs for workflows
  - Auto-generated as `["workflow_1", "workflow_2", ...]` if None
  - Ignored if workflows is a list of tuples
  - Must match length of workflows

**Returns:**
- `WorkflowSet` instance

**Raises:**
- `ValueError`: If length of ids doesn't match length of workflows

**Examples:**

```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
# Method 1: Separate workflows and IDs
wf1 = workflow().add_formula("y ~ x1").add_model(linear_reg())
wf2 = workflow().add_formula("y ~ x1 + x2").add_model(rand_forest())

wf_set = WorkflowSet.from_workflows(
    [wf1, wf2],
    ids=["linear", "rf"]
)

# Method 2: List of tuples (id, workflow)
wf_set = WorkflowSet.from_workflows([
    ("linear", wf1),
    ("rf", wf2)
])

# Method 3: Auto-generated IDs
wf_set = WorkflowSet.from_workflows([wf1, wf2])
# Creates IDs: "workflow_1", "workflow_2"
```

---

#### `from_cross()`

Create WorkflowSet from cross-product of preprocessors and models.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
@classmethod
def from_cross(
    cls,
    preproc: List[Union[str, Any]],
    models: List[Any],
    ids: Optional[List[str]] = None
) -> WorkflowSet
```

**Parameters:**
- **`preproc`** (List[Union[str, Any]]):
  - List of formulas (strings) OR Recipe objects
  - Each preprocessor will be combined with each model
- **`models`** (List[Any]):
  - List of ModelSpec objects
  - Each model will be combined with each preprocessor
- **`ids`** (Optional[List[str]]):
  - List of ID prefixes for each preprocessor
  - Auto-generated as `["prep_1", "prep_2", ...]` if None
  - Must match length of preproc

**Returns:**
- `WorkflowSet` instance with len(preproc) × len(models) workflows

**Workflow ID Format:**
- `{preproc_id}_{model_type}_{model_index}`
- Example: `"minimal_linear_reg_1"`, `"full_rand_forest_2"`

**Examples:**

```python title="from_cross: formulas × models → one WorkflowSet"
# Example 1: Cross-product with formulas
formulas = [
    "y ~ x1",
    "y ~ x1 + x2",
    "y ~ x1 + x2 + x3"
]
models = [
    linear_reg(),
    rand_forest().set_mode('regression')
]

wf_set = WorkflowSet.from_cross(formulas, models)
# Creates 3 × 2 = 6 workflows
# IDs: prep_1_linear_reg_1, prep_1_rand_forest_2, ...

# Example 2: With custom IDs
wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["simple", "medium", "full"]
)
# IDs: simple_linear_reg_1, simple_rand_forest_2, ...

# Example 3: With recipes
from py_recipes import recipe, all_numeric, all_nominal

rec1 = recipe().step_normalize(all_numeric())
rec2 = (recipe()
    .step_normalize(all_numeric())
    .step_dummy(all_nominal()))

wf_set = WorkflowSet.from_cross(
    preproc=[rec1, rec2],
    models=[linear_reg(), svm_rbf()],
    ids=["normalized", "normalized_dummy"]
)
# Creates 2 × 2 = 4 workflows

# Example 4: Complex comparison
formulas = [
    "y ~ x1 + x2",                           # Baseline
    "y ~ x1 + x2 + x3",                      # More features
    "y ~ x1 + x2 + I(x1*x2)",                # Interaction
    "y ~ x1 + x2 + I(x1**2) + I(x2**2)"      # Polynomial
]
models = [
    linear_reg(),                            # OLS
    linear_reg(penalty=0.1, mixture=1.0),    # Lasso
    linear_reg(penalty=0.1, mixture=0.5),    # Elastic Net
]

wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["baseline", "extended", "interaction", "polynomial"]
)
# Creates 4 × 3 = 12 workflows
```

---

### Instance Methods

#### `__len__()`

Get number of workflows in the set.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def __len__(self) -> int
```

**Returns:**
- int: Number of workflows

**Example:**
```python title="Illustrative: NameError. NameError: name 'WorkflowSet' is not defined"
wf_set = WorkflowSet.from_cross(formulas, models)
n_workflows = len(wf_set)
print(f"Evaluating {n_workflows} workflows")
```

---

#### `__iter__()`

Iterate over workflow IDs.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def __iter__(self) -> Iterator[str]
```

**Returns:**
- Iterator over workflow IDs

**Example:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
for wf_id in wf_set:
    print(f"Workflow: {wf_id}")
    wf = wf_set[wf_id]
    # Process workflow...
```

---

#### `__getitem__()`

Get workflow by ID (indexing support).

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def __getitem__(self, key: str) -> Workflow
```

**Parameters:**
- **`key`** (str): Workflow ID

**Returns:**
- `Workflow` object

**Raises:**
- `KeyError`: If workflow ID not found

**Example:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Get specific workflow
best_wf = wf_set["minimal_linear_reg_1"]

# Fit on full data
fitted = best_wf.fit(train_data)

# Make predictions
predictions = fitted.predict(test_data)
```

---

#### `workflow_map()`

Apply a function to all workflows (unified interface).

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def workflow_map(
    self,
    fn: str,
    resamples: Any = None,
    metrics: Any = None,
    grid: Any = None,
    **kwargs
) -> WorkflowSetResults
```

**Parameters:**
- **`fn`** (str): Function name to apply
  - `"fit_resamples"`: Evaluate without tuning
  - `"tune_grid"`: Hyperparameter tuning
- **`resamples`** (Any): Resampling object (VFoldCV, TimeSeriesCV, etc.)
- **`metrics`** (Any): Metric set from `py_yardstick.metric_set()`
- **`grid`** (Any): Parameter grid (for tune_grid only)
- **`**kwargs`**: Additional arguments passed to the function

**Returns:**
- `WorkflowSetResults` object

**Raises:**
- `ValueError`: If unknown function name

**Examples:**

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Example 1: fit_resamples via workflow_map
results = wf_set.workflow_map(
    "fit_resamples",
    resamples=folds,
    metrics=metric_set(rmse, mae)
)

# Example 2: tune_grid via workflow_map
results = wf_set.workflow_map(
    "tune_grid",
    resamples=folds,
    grid=param_grid,
    metrics=metric_set(rmse, r_squared)
)

# Note: Direct methods are preferred over workflow_map
# results = wf_set.fit_resamples(folds, metrics)  # Preferred
```

---

#### `fit_resamples()`

Fit all workflows to all resamples and evaluate (no tuning).

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def fit_resamples(
    self,
    resamples: Any,
    metrics: Any = None,
    control: Optional[Dict[str, Any]] = None
) -> WorkflowSetResults
```

**Parameters:**
- **`resamples`** (Any): Resampling object
  - `VFoldCV` from `vfold_cv()`
  - `TimeSeriesCV` from `time_series_cv()`
  - `InitialSplit` from `initial_split()`
- **`metrics`** (Any): Metric set for evaluation
  - Created via `metric_set(metric1, metric2, ...)`
  - If None, uses default metrics
- **`control`** (Optional[Dict[str, Any]]): Control parameters
  - `{'save_pred': True}`: Save predictions for each resample
  - `{'verbose': True}`: Print progress (default behavior)

**Returns:**
- `WorkflowSetResults` containing metrics and predictions for all workflows

**Side Effects:**
- Prints progress messages: "Fitting {wf_id}..."

**Examples:**

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Example 1: Basic usage
folds = vfold_cv(data, v=5, seed=42)
metrics = metric_set(rmse, mae, r_squared)

results = wf_set.fit_resamples(
    resamples=folds,
    metrics=metrics
)

# Example 2: Save predictions
results = wf_set.fit_resamples(
    resamples=folds,
    metrics=metrics,
    control={'save_pred': True}
)
preds_df = results.collect_predictions()

# Example 3: Time series CV
ts_folds = time_series_cv(
    data,
    date_column="date",
    initial="1 year",
    assess="3 months",
    cumulative=True
)
results = wf_set.fit_resamples(ts_folds, metrics)

# Example 4: Different metrics for different tasks
# Regression metrics
reg_metrics = metric_set(rmse, mae, r_squared, mape)

# Classification metrics
clf_metrics = metric_set(accuracy, precision, recall, f1)

results = wf_set.fit_resamples(folds, reg_metrics)
```

---

#### `tune_grid()`

Tune all workflows over parameter grids with cross-validation.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def tune_grid(
    self,
    resamples: Any,
    grid: Any,
    metrics: Any = None,
    control: Optional[Dict[str, Any]] = None
) -> WorkflowSetResults
```

**Parameters:**
- **`resamples`** (Any): Resampling object (same as `fit_resamples`)
- **`grid`** (Any): Parameter grid specification
  - Single grid: Applied to all workflows
  - Dict of grids: `{wf_id: grid}` for per-workflow grids
  - Created via `grid_regular()` or `grid_random()`
- **`metrics`** (Any): Metric set for evaluation
- **`control`** (Optional[Dict[str, Any]]): Control parameters
  - Same as `fit_resamples`

**Returns:**
- `WorkflowSetResults` containing tuning results for all workflows

**Side Effects:**
- Prints progress messages: "Tuning {wf_id}..."

**Examples:**

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Example 1: Single grid for all workflows
from py_tune import grid_regular, tune

# Mark parameters for tuning
spec = linear_reg(penalty=tune(), mixture=tune())

# Create grid
grid = grid_regular(
    {"penalty": {"range": (0.001, 1.0), "trans": "log"},
     "mixture": {"range": (0, 1)}},
    levels=5
)

# Tune all workflows with same grid
results = wf_set.tune_grid(
    resamples=folds,
    grid=grid,
    metrics=metric_set(rmse, mae)
)

# Example 2: Per-workflow grids
wf_set = WorkflowSet.from_workflows([
    ("lasso", workflow().add_formula("y ~ .").add_model(
        linear_reg(penalty=tune(), mixture=1.0)
    )),
    ("ridge", workflow().add_formula("y ~ .").add_model(
        linear_reg(penalty=tune(), mixture=0.0)
    ))
])

# Different grids for different workflows
grids = {
    "lasso": grid_regular({"penalty": {"range": (0.001, 1.0)}}, levels=10),
    "ridge": grid_regular({"penalty": {"range": (0.01, 10.0)}}, levels=10)
}

results = wf_set.tune_grid(folds, grid=grids, metrics=metrics)

# Example 3: Random grid search
grid = grid_random(
    {"penalty": {"range": (0.001, 1.0), "trans": "log"},
     "mixture": {"range": (0, 1)}},
    size=20  # 20 random combinations
)

results = wf_set.tune_grid(folds, grid=grid, metrics=metrics)
```

---

## Formula Generation Functions

The `py_workflowsets` module provides powerful formula generation functions for systematic model exploration. These functions generate all possible formula combinations from predictor variables, supporting both traditional subset selection and sophisticated positional variable specification.

### `generate_formula_combinations()`

Main function for generating formula combinations. Supports **two modes**:

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def generate_formula_combinations(
    outcome: str,
    predictors: Optional[List[str]] = None,
    predictor_positions: Optional[Dict[int, List[str]]] = None,
    max_predictors: Optional[int] = None,
    min_predictors: int = 1,
    max_positions: Optional[int] = None,
    position_mode: str = 'sequential',
    include_interactions: bool = False,
    include_polynomials: bool = False,
    polynomial_degree: int = 2,
    interaction_depth: int = 2,
    deduplicate: bool = True
) -> List[str]
```

#### Mode 1: Combination Mode (using `predictors`)

Generates all possible combinations (subsets) of predictor variables.

**Parameters for Combination Mode:**
- **`outcome`** (str): The outcome variable name (e.g., "y", "sales", "target")
- **`predictors`** (List[str]): Flat list of all predictor variables
- **`max_predictors`** (int, optional): Maximum number of predictors per formula
- **`min_predictors`** (int, default=1): Minimum number of predictors per formula
- **`include_interactions`** (bool, default=False): Add 2-way interaction terms using `I(var1*var2)` syntax
- **`include_polynomials`** (bool, default=False): Add polynomial terms using `I(var**degree)` syntax
- **`polynomial_degree`** (int, default=2): Degree for polynomial terms (2=quadratic, 3=cubic)

**Examples - Combination Mode:**
```python
from py_workflowsets import generate_formula_combinations

# Generate all combinations of 3 predictors
formulas = generate_formula_combinations(
    outcome='sales',
    predictors=['price', 'promotion', 'temperature'],
    max_predictors=2
)
# Returns 6 formulas:
# 'sales ~ price'
# 'sales ~ promotion'
# 'sales ~ temperature'
# 'sales ~ price + promotion'
# 'sales ~ price + temperature'
# 'sales ~ promotion + temperature'

# With interactions and polynomials
formulas = generate_formula_combinations(
    outcome='y',
    predictors=['x1', 'x2'],
    include_interactions=True,
    include_polynomials=True
)
# Returns formulas including:
# 'y ~ x1'
# 'y ~ x2'
# 'y ~ x1 + x2'
# 'y ~ x1 + x2 + I(x1*x2)'
# 'y ~ x1 + I(x1**2)'
# 'y ~ x2 + I(x2**2)'
# 'y ~ x1 + x2 + I(x1*x2) + I(x1**2) + I(x2**2)'
```

#### Mode 2: Positional Mode (using `predictor_positions`)

Generates formulas from Cartesian product of position-specific candidate variables. This mode is useful when you have specific types of variables that should appear in specific positions.

**Parameters for Positional Mode:**
- **`outcome`** (str): The outcome variable name
- **`predictor_positions`** (Dict[int, List[str]]): Maps position number to list of candidate variables
  - Keys must be consecutive integers starting from 1
  - Example: `{1: ['price', 'cost'], 2: ['promo', 'discount'], 3: ['temp', 'humidity']}`
- **`max_positions`** (int, optional): Maximum position to include (e.g., 2 = use positions 1 and 2 only)
- **`position_mode`** (str, default='sequential'): How to combine positions
  - `'sequential'`: Always include position 1, then 1+2, then 1+2+3, etc.
  - `'cumulative'`: Same as sequential (alias)
- **`deduplicate`** (bool, default=True): Remove duplicate formulas when same variable appears in multiple positions

**Examples - Positional Mode:**
```python
from py_workflowsets import generate_formula_combinations

# Position 1: Price-related features
# Position 2: Marketing-related features
# Position 3: External factors
formulas = generate_formula_combinations(
    outcome='sales',
    predictor_positions={
        1: ['price', 'cost'],
        2: ['promotion', 'discount'],
        3: ['temperature', 'humidity']
    }
)
# Sequential mode generates:
# Position 1 only (2 formulas): 'sales ~ price', 'sales ~ cost'
# Positions 1+2 (4 formulas): 'sales ~ price + promotion', 'sales ~ price + discount', etc.
# Positions 1+2+3 (8 formulas): 'sales ~ price + promotion + temperature', etc.
# Total: 2 + 4 + 8 = 14 formulas

# Limit to 2 positions
formulas = generate_formula_combinations(
    outcome='sales',
    predictor_positions={
        1: ['price', 'cost'],
        2: ['promotion', 'discount']
    },
    max_positions=2,
    include_interactions=True
)
# Includes interaction terms like 'sales ~ price + promotion + I(price*promotion)'
```

**Use Cases for Positional Mode:**
- **Feature importance testing**: Position 1 = most important, Position 2 = second most important
- **Feature type grouping**: Position 1 = price features, Position 2 = marketing, Position 3 = external
- **Hierarchical feature selection**: Systematically explore adding feature groups

---

### `leave_out_formula_vars()`

Alias for `generate_formula_combinations()` in combination mode. Named to match R's tidymodels workflowsets functionality.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def leave_out_formula_vars(
    outcome: str,
    predictors: List[str],
    max_predictors: Optional[int] = None,
    min_predictors: int = 1,
    include_interactions: bool = False,
    include_polynomials: bool = False,
    polynomial_degree: int = 2
) -> List[str]
```

**Example:**
```python
from py_workflowsets import leave_out_formula_vars

# Generate formulas systematically leaving out variables
formulas = leave_out_formula_vars(
    outcome='y',
    predictors=['x1', 'x2', 'x3'],
    max_predictors=2
)
# Returns 6 formulas: C(3,1) + C(3,2) = 3 + 3
```

---

## Recipe Grid Generation

The `py_workflowsets` module also provides functions for generating recipe combinations, enabling systematic comparison of preprocessing strategies.

### `generate_recipe_grid()`

Generate recipes from a named dictionary of step options. This provides a clean interface for creating multiple recipe variations.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def generate_recipe_grid(
    formula: Union[str, List[str], Dict[str, str]],
    step_options: Dict[str, List[StepOption]],
    recipe_prefix: str = "recipe"
) -> Dict[str, Any]
```

**Parameters:**
- **`formula`**: Recipe formula(s). Can be:
  - A single string: `"y ~ ."`
  - A list of formulas: `["y ~ .", "y ~ x1 + x2"]`
  - A dict mapping names to formulas: `{"full": "y ~ .", "subset": "y ~ x1"}`
  - When multiple formulas provided, each is crossed with all step combinations
- **`step_options`** (Dict[str, List[StepOption]]): Dictionary mapping group names to lists of step options
  - Each option can be: a step instance, a list of steps (applied together), or `None` (skip)
- **`recipe_prefix`** (str): Prefix for generated recipe names (default: "recipe")

**Returns:**
- Dictionary mapping recipe names to Recipe objects

**Examples:**
```python
from py_workflowsets import generate_recipe_grid
from py_recipes.steps import StepNormalize, StepRange, StepPCA, StepVif

# Basic usage with named step groups
step_options = {
    "scale": [StepNormalize(), StepRange()],
    "reduce": [StepPCA(num_comp=5), None]  # None = skip this step
}
recipes = generate_recipe_grid("y ~ .", step_options)
# Returns 4 recipes: 2 scaling * 2 reduction = 4
# Keys: 'recipe_scale_reduce', 'recipe_scale', 'recipe_scale_1_reduce', etc.

# With multiple formulas (list)
recipes = generate_recipe_grid(
    ["y ~ .", "y ~ x1 + x2"],  # 2 formulas
    step_options                # 4 step combinations
)
# Returns 8 recipes: 2 formulas * 4 combinations

# With named formulas (dict) - cleaner naming
recipes = generate_recipe_grid(
    {"full": "y ~ .", "subset": "y ~ x1 + x2"},
    step_options
)
# Recipe names include formula name: 'recipe_full_scale_reduce', 'recipe_subset_scale', etc.
```

---

### `all_combinations()`

Generate all possible combinations (power set) of steps. Use this helper to create step options that explore every subset of provided steps.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def all_combinations(
    steps: List[Any],
    include_none: bool = True,
    min_steps: int = 0,
    max_steps: Optional[int] = None
) -> List[StepOption]
```

**Parameters:**
- **`steps`** (List[Any]): List of step instances to combine
- **`include_none`** (bool, default=True): Include `None` as first option (skip all steps)
- **`min_steps`** (int, default=0): Minimum number of steps in each combination
- **`max_steps`** (int, optional): Maximum number of steps in each combination

**Returns:**
- List of step options: `[None, step1, step2, [step1, step2], ...]`

**Note:** Number of combinations grows exponentially: 2^n for n steps.
- 2 steps -> 4 options (with None)
- 3 steps -> 8 options
- 4 steps -> 16 options

**Examples:**
```python title="Illustrative: NameError. NameError: name 'StepA' is not defined. Did you mean: 'StepLag'?"
from py_workflowsets import all_combinations, generate_recipe_grid
from py_recipes.steps import StepLag, StepDiff, StepRolling

# Generate all combinations of time series steps
options = all_combinations([
    StepLag(lags=[1, 2, 3]),
    StepDiff(lag=1)
])
# Returns: [None, StepLag(...), StepDiff(...), [StepLag(...), StepDiff(...)]]

# Use in generate_recipe_grid
step_options = {
    "lag_diff": all_combinations([
        StepLag(lags=[1, 2, 3, 6, 12]),
        StepDiff(lag=1),
    ]),
    "rolling": all_combinations([
        StepRolling(window=7),
        StepRolling(window=14),
    ], max_steps=1)  # Limit to one rolling step
}
recipes = generate_recipe_grid("y ~ .", step_options)

# Without None option (require at least one step)
options = all_combinations([StepA(), StepB()], include_none=False)
# Returns: [StepA(), StepB(), [StepA(), StepB()]]

# Limit combination sizes
options = all_combinations([A, B, C], min_steps=1, max_steps=2)
# Returns: [A, B, C, [A,B], [A,C], [B,C]] - no None, no [A,B,C]
```

---

### `generate_recipe_combinations()`

Alternative interface using positional lists instead of named dictionary. Provides more control over step group ordering and naming.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def generate_recipe_combinations(
    formula: Union[str, List[str], Dict[str, str]],
    step_groups: List[StepGroup],
    group_names: Optional[List[str]] = None,
    recipe_prefix: str = "recipe",
    include_none_options: bool = False,
    template_data: Optional[pd.DataFrame] = None,
    validate: bool = True
) -> Dict[str, Any]
```

**Parameters:**
- **`formula`**: Same as `generate_recipe_grid`
- **`step_groups`** (List[StepGroup]): List of step option groups (positional)
- **`group_names`** (List[str], optional): Names for each group (used in recipe naming)
- **`include_none_options`** (bool, default=False): Auto-add `None` to each group
- **`template_data`** (pd.DataFrame, optional): Template DataFrame for recipes
- **`validate`** (bool, default=True): Validate step_groups structure

**Example:**
```python
from sklearn.ensemble import RandomForestRegressor
from py_workflowsets import generate_recipe_combinations
from py_recipes.steps import StepNormalize, StepSelectLofo, StepSelectShap, StepVif

step_groups = [
    [StepNormalize()],  # Group 1: Always normalize (single option)
    [StepVif(threshold=5),  # Group 2: Feature selection alternatives
     StepSelectShap(outcome='y', top_n=5, model=RandomForestRegressor(n_estimators=10, random_state=0))],
    [[StepVif(), StepSelectShap(outcome='y', top_n=5, model=RandomForestRegressor(n_estimators=10, random_state=0))],  # Group 3: Combo OR single
     StepSelectLofo(outcome='y', top_n=5)]
]

recipes = generate_recipe_combinations(
    "y ~ .",
    step_groups,
    group_names=["normalize", "filter", "select"]
)
```

---

## WorkflowSetResults Class

### Class Definition

```python title="Illustrative: NameError. NameError: name 'dataclass' is not defined"
@dataclass
class WorkflowSetResults:
    """
    Results from fitting a WorkflowSet.

    Attributes:
        results: List of dictionaries containing results for each workflow
        workflow_set: The original WorkflowSet
        metrics: The metric set used for evaluation
    """
    results: List[Dict[str, Any]]
    workflow_set: WorkflowSet
    metrics: Any
```

### Attributes

#### `results: List[Dict[str, Any]]`
List of result dictionaries, one per workflow.

**Structure of each dictionary:**
```python title="Illustrative: NameError. NameError: name 'TuneResults' is not defined"
{
    "wflow_id": str,           # Workflow ID
    "tune_results": TuneResults,  # Results from fit_resamples/tune_grid
    "metrics": pd.DataFrame    # Metrics with wflow_id column
}
```

#### `workflow_set: WorkflowSet`
The original WorkflowSet that was evaluated.

**Usage:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Access workflow info
info_df = results.workflow_set.info

# Access specific workflow
best_wf = results.workflow_set["workflow_id"]
```

#### `metrics: Any`
The metric set used for evaluation.

**Usage:**
```python
# Typically a metric_set() object
# Used internally for metric collection
```

---

### Methods

#### `collect_metrics()`

Collect all metrics from all workflows.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def collect_metrics(
    self,
    summarize: bool = True
) -> pd.DataFrame
```

**Parameters:**
- **`summarize`** (bool): Default `True`
  - `True`: Return mean and std across resamples (summarized)
  - `False`: Return raw metrics from each resample (unsummarized)

**Returns:**
- `pd.DataFrame` with metrics for all workflows

**DataFrame Schema (summarize=True):**
```python title="Illustrative: syntax. invalid syntax"
Columns:
- wflow_id (str): Workflow ID
- metric (str): Metric name (e.g., "rmse", "mae")
- mean (float): Mean metric value across resamples
- std (float): Standard deviation across resamples
- n (int): Number of resamples
- preprocessor (str): Preprocessor type
- model (str): Model type
```

**DataFrame Schema (summarize=False):**
```python title="Illustrative: syntax. invalid syntax"
Columns:
- wflow_id (str): Workflow ID
- metric (str): Metric name
- value (float): Metric value for this resample
- id (str): Resample ID (e.g., "Fold1", "Fold2")
- Additional columns from TuneResults.collect_metrics()
```

**Examples:**

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Example 1: Summarized metrics (default)
metrics_df = results.collect_metrics()

print(metrics_df)
#            wflow_id     metric      mean       std  n preprocessor       model
# 0  minimal_linear_reg_1  rmse  1.234567  0.123456  5      formula  linear_reg
# 1  minimal_linear_reg_1   mae  0.987654  0.098765  5      formula  linear_reg

# Example 2: Unsummarized (raw) metrics
raw_metrics = results.collect_metrics(summarize=False)

print(raw_metrics)
#            wflow_id metric     value     id
# 0  minimal_linear_reg_1   rmse  1.250000  Fold1
# 1  minimal_linear_reg_1   rmse  1.220000  Fold2
# 2  minimal_linear_reg_1   rmse  1.235000  Fold3

# Example 3: Filter and analyze
metrics_df = results.collect_metrics()

# Get only RMSE values
rmse_df = metrics_df[metrics_df['metric'] == 'rmse'].copy()
rmse_df = rmse_df.sort_values('mean')

# Compare models
model_comparison = metrics_df.groupby(['model', 'metric'])['mean'].mean()

# Best workflow per model type
best_per_model = (metrics_df[metrics_df['metric'] == 'rmse']
                  .sort_values('mean')
                  .groupby('model')
                  .first())
```

---

#### `collect_predictions()`

Collect all predictions from all workflows.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def collect_predictions(self) -> pd.DataFrame
```

**Returns:**
- `pd.DataFrame` with predictions for all workflows

**DataFrame Schema:**
```python title="Illustrative: syntax. invalid syntax"
Columns:
- wflow_id (str): Workflow ID
- .pred (float): Predicted values
- .row (int): Row index in original data
- id (str): Resample ID
- [outcome_col] (float): Actual values (if available)
- Additional columns from TuneResults.collect_predictions()
```

**Requirements:**
- Must use `control={'save_pred': True}` in `fit_resamples()` or `tune_grid()`
- Otherwise, predictions are not saved and this returns empty DataFrame

**Examples:**

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Example 1: Collect predictions
results = wf_set.fit_resamples(
    folds,
    metrics=metrics,
    control={'save_pred': True}
)

preds_df = results.collect_predictions()

print(preds_df.head())
#            wflow_id     .pred  .row     id        y
# 0  minimal_linear_reg_1  5.123     0  Fold1  5.000
# 1  minimal_linear_reg_1  6.456     1  Fold1  6.200

# Example 2: Analyze predictions by workflow
for wf_id in results.workflow_set:
    wf_preds = preds_df[preds_df['wflow_id'] == wf_id]

    # Calculate residuals
    wf_preds['residual'] = wf_preds['y'] - wf_preds['.pred']

    # Plot residuals
    plt.scatter(wf_preds['.pred'], wf_preds['residual'])
    plt.title(f"Residuals: {wf_id}")
    plt.show()

# Example 3: Ensemble predictions
# Average predictions across multiple workflows
ensemble_preds = (preds_df.groupby(['.row', 'id'])
                  .agg({'.pred': 'mean', 'y': 'first'})
                  .reset_index())
```

---

#### `rank_results()`

Rank workflows by a specific metric.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def rank_results(
    self,
    rank_metric: Optional[str] = None,
    metric: Optional[str] = None,
    select_best: bool = False,
    n: int = 10
) -> pd.DataFrame
```

**Parameters:**
- **`rank_metric`** (Optional[str]):
  - Metric name to rank by (e.g., "rmse")
  - **DEPRECATED**: Use `metric` parameter instead
- **`metric`** (Optional[str]):
  - Metric name to rank by (e.g., "rmse")
  - **PREFERRED** parameter name
- **`select_best`** (bool): Default `False`
  - `True`: Return only the best workflow per model type
  - `False`: Return top N workflows overall
- **`n`** (int): Default `10`
  - Number of top workflows to return (if select_best=False)

**Returns:**
- `pd.DataFrame` with ranked workflows in **wide format**

**DataFrame Schema (Wide Format):**
```python title="Illustrative: syntax. invalid syntax"
Columns:
- rank (int): Rank (1 = best)
- wflow_id (str): Workflow ID
- preprocessor (str): Preprocessor type
- model (str): Model type
- {metric}_mean (float): Mean value for each metric
- {metric}_std (float): Std value for each metric
- {metric}_n (int): Count for each metric

Example columns:
- rmse_mean, rmse_std, rmse_n
- mae_mean, mae_std, mae_n
- r_squared_mean, r_squared_std, r_squared_n
```

**Ranking Logic:**
- Automatically determines whether to minimize or maximize metric
- **Minimize metrics**: rmse, mae, mape, smape, mse, log_loss, brier_score
- **Maximize metrics**: r_squared, accuracy, precision, recall, f1, auc, etc.

**Raises:**
- `ValueError`: If metric not found in results
- `ValueError`: If neither `metric` nor `rank_metric` provided

**Examples:**

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Example 1: Top 10 workflows by RMSE
top10 = results.rank_results(metric="rmse", n=10)

print(top10)
#    rank                  wflow_id preprocessor       model  rmse_mean  rmse_std
# 0     1  interaction_linear_reg_1      formula  linear_reg   1.158548  0.107885
# 1     2       medium_linear_reg_2      formula  linear_reg   1.269358  0.192810

# Example 2: Top 5 by R² (higher is better)
top5_r2 = results.rank_results(metric="r_squared", n=5)

# Example 3: Best workflow per model type
best_per_model = results.rank_results(metric="rmse", select_best=True)

print(best_per_model)
# Returns one row per model type, ranked by RMSE

# Example 4: Access best workflow
best_wf_id = top10.iloc[0]["wflow_id"]
best_wf = results.workflow_set[best_wf_id]

# Fit on full data
final_fit = best_wf.fit(train_data)

# Example 5: Compare multiple metrics
ranked_df = results.rank_results(metric="rmse", n=5)

# Wide format has all metrics as columns
print(ranked_df[['rank', 'wflow_id', 'rmse_mean', 'mae_mean', 'r_squared_mean']])

# Example 6: Legacy parameter name (still works)
top10 = results.rank_results(rank_metric="rmse", n=10)  # DEPRECATED
```

---

#### `autoplot()`

Plot workflow comparison results with automatic visualization.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def autoplot(
    self,
    metric: Optional[str] = None,
    select_best: bool = False,
    top_n: int = 15
) -> plt.Figure
```

**Parameters:**
- **`metric`** (Optional[str]):
  - Metric to plot
  - If None, plots first metric in results
- **`select_best`** (bool): Default `False`
  - `True`: Show only best workflow per model type
  - `False`: Show top N workflows overall
- **`top_n`** (int): Default `15`
  - Number of top workflows to show

**Returns:**
- `matplotlib.pyplot.Figure` object

**Plot Characteristics:**
- **Type**: Horizontal bar chart with error bars
- **Y-axis**: Workflow IDs
- **X-axis**: Metric value (mean ± std)
- **Ordering**: Best workflows at top
- **Colors**: Color-coded by model type
- **Error bars**: Standard deviation across resamples
- **Legend**: Model type legend

**Examples:**

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Example 1: Basic usage
fig = results.autoplot("rmse")
plt.show()

# Example 2: Show top 10 workflows
fig = results.autoplot("rmse", top_n=10)
plt.show()

# Example 3: Best per model type
fig = results.autoplot("rmse", select_best=True)
plt.show()

# Example 4: Save figure
fig = results.autoplot("rmse", top_n=20)
fig.savefig("workflow_comparison.png", dpi=300, bbox_inches='tight')

# Example 5: Customize after creation
fig = results.autoplot("rmse")
ax = fig.gca()
ax.set_xlabel("RMSE (Test Set)")
ax.set_title("Model Comparison: RMSE")
plt.tight_layout()
plt.show()

# Example 6: Multiple metrics side-by-side
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot RMSE
results.autoplot("rmse", top_n=10)
# Plot R²
results.autoplot("r_squared", top_n=10)

plt.tight_layout()
plt.show()

# Example 7: Use default metric
fig = results.autoplot()  # Uses first metric
plt.show()
```

---

#### `compare_conformal()`

Compare conformal prediction intervals across all workflows.

**Signature:**
```python title="Illustrative: syntax. expected ':'"
def compare_conformal(
    self,
    data: pd.DataFrame,
    alpha: Union[float, list] = 0.05,
    method: str = 'auto',
    n_jobs: Optional[int] = None,
    verbose: bool = False
) -> pd.DataFrame
```

**Parameters:**
- **`data`** (pd.DataFrame): Data to fit workflows on and generate conformal predictions
- **`alpha`** (float or list): Significance level (0.05 for 95% CI) or list of levels
- **`method`** (str): Conformal method ('auto', 'split', 'cv+', 'jackknife+', 'enbpi')
- **`n_jobs`** (Optional[int]): Number of parallel jobs (None/1=sequential, -1=all cores)
- **`verbose`** (bool): Display progress messages

**Returns:** DataFrame comparing interval widths and coverage across all workflows

**Examples:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Compare conformal intervals across all workflows
comparison = wf_set.compare_conformal(test_data, alpha=0.05)
print(comparison)

# Multiple confidence levels
comparison = wf_set.compare_conformal(test_data, alpha=[0.05, 0.10])

# Parallel execution
comparison = wf_set.compare_conformal(test_data, alpha=0.05, n_jobs=-1)
```

**Use Cases:**
- Identify which preprocessing/model combination produces tightest intervals
- Verify coverage guarantees across different workflows
- Select production model based on both point accuracy and uncertainty quality

---

## WorkflowSetNestedResults Class

**Purpose:** Results from fitting all workflows across all groups (panel/grouped data).

**New in 2025-11-11:** This class enables fitting ALL workflows across ALL groups simultaneously, making it easy to compare models across different groups and identify heterogeneous patterns.

### Class Definition

```python title="Illustrative: NameError. NameError: name 'dataclass' is not defined"
@dataclass
class WorkflowSetNestedResults:
    """
    Results from WorkflowSet.fit_nested() or fit_global().

    Attributes:
        workflow_set: Original WorkflowSet
        group_col: Column name containing group identifiers
        nested_results: Dict mapping workflow IDs to NestedWorkflowFit objects
        fit_type: "nested" or "global" indicating fitting approach
    """
    workflow_set: WorkflowSet
    group_col: str
    nested_results: Dict[str, NestedWorkflowFit]
    fit_type: str  # "nested" or "global"
```

### Methods

#### `collect_metrics(by_group: bool = False, split: str = "test") -> pd.DataFrame`

Collect metrics from all workflows and groups.

**Parameters:**
- `by_group` (bool): If True, return per-group metrics; if False, average across groups (default: False)
- `split` (str): Which split to collect metrics from: "train", "test", or "all" (default: "test")

**Returns:** DataFrame with metrics for each workflow (and group if `by_group=True`)

**Examples:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Average metrics across groups
metrics_avg = results.collect_metrics(by_group=False, split='test')
print(metrics_avg)
#   wflow_id             metric      mean       std  n_groups
# 0 prep_1_linear_reg_1    rmse    45.2      8.3         10
# 1 prep_1_linear_reg_1     mae    32.1      5.7         10
# 2 prep_2_rand_forest_1   rmse    38.9      6.1         10

# Per-group metrics
metrics_by_group = results.collect_metrics(by_group=True, split='test')
print(metrics_by_group)
#   wflow_id             metric  group   value
# 0 prep_1_linear_reg_1    rmse    USA    42.3
# 1 prep_1_linear_reg_1    rmse Germany  48.1
# 2 prep_1_linear_reg_1    rmse  Japan   45.2
```

---

#### `rank_results(metric: str, split: str = "test", by_group: bool = False, n: int = 5) -> pd.DataFrame`

Rank workflows by performance on specified metric.

**Parameters:**
- `metric` (str): Metric to rank by (e.g., "rmse", "mae", "r_squared")
- `split` (str): Split to use: "train", "test", or "all" (default: "test")
- `by_group` (bool): Rank separately per group (default: False)
- `n` (int): Number of top workflows to return (default: 5)

**Returns:** DataFrame with top n workflows ranked by metric

**Examples:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Overall ranking (averaged across groups)
top_models = results.rank_results("rmse", n=5)
print(top_models)
#   rank             wflow_id  rmse_mean  rmse_std  n_groups
# 0    1  prep_2_rand_forest_1      38.9       6.1        10
# 1    2    prep_3_xgboost_1        40.2       5.8        10
# 2    3  prep_1_linear_reg_1      45.2       8.3        10

# Per-group ranking
top_by_group = results.rank_results("rmse", by_group=True, n=3)
print(top_by_group)
#    group  rank             wflow_id   rmse
# 0    USA     1  prep_2_rand_forest_1   35.2
# 1    USA     2    prep_3_xgboost_1     37.1
# 2    USA     3  prep_1_linear_reg_1   42.3
# 3 Germany     1    prep_3_xgboost_1     42.1
# 4 Germany     2  prep_2_rand_forest_1   43.5
```

**Use Case:** Identify if different groups prefer different models (heterogeneous patterns).

---

#### `extract_best_workflow(metric: str, split: str = "test", by_group: bool = False) -> Union[str, pd.DataFrame]`

Extract the best workflow ID(s) based on specified metric.

**Parameters:**
- `metric` (str): Metric to optimize (e.g., "rmse", "mae", "r_squared")
- `split` (str): Split to use (default: "test")
- `by_group` (bool): Return best per group (default: False)

**Returns:**
- If `by_group=False`: Best workflow ID (str)
- If `by_group=True`: DataFrame with best workflow per group

**Examples:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Overall best workflow
best_wf_id = results.extract_best_workflow("rmse")
print(best_wf_id)  # "prep_2_rand_forest_1"

# Best workflow per group
best_by_group = results.extract_best_workflow("rmse", by_group=True)
print(best_by_group)
#    group             wflow_id   rmse
# 0    USA  prep_2_rand_forest_1   35.2
# 1 Germany    prep_3_xgboost_1     42.1
# 2  Japan   prep_1_linear_reg_1   40.5
```

**Use Case:** Select different models for different groups when heterogeneous patterns exist.

---

#### `collect_outputs() -> pd.DataFrame`

Collect all observation-level outputs (predictions, actuals, forecasts) from all workflows and groups.

**Returns:** Combined outputs DataFrame with columns:
- All standard output columns (actuals, fitted, forecast, residuals, split)
- `wflow_id`: Workflow identifier
- `group`: Group identifier (from `group_col`)
- Model tracking columns

**Examples:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
all_outputs = results.collect_outputs()
print(all_outputs.shape)  # (20000, 12) - e.g., 10 groups × 200 obs × 10 workflows

# Filter to specific workflow and group
usa_rf_preds = all_outputs[
    (all_outputs['wflow_id'] == 'prep_2_rand_forest_1') &
    (all_outputs['group'] == 'USA')
]

# Compare predictions across workflows for one group
germany_preds = all_outputs[all_outputs['group'] == 'Germany']
```

**Use Case:** Detailed analysis of predictions, creating ensemble forecasts, or diagnostic plots.

---

#### `autoplot(metric: str, split: str = "test", by_group: bool = False, top_n: int = 10) -> matplotlib.figure.Figure`

Create visualization comparing workflow performance.

**Parameters:**
- `metric` (str): Metric to visualize
- `split` (str): Split to use (default: "test")
- `by_group` (bool): Show per-group results (default: False)
- `top_n` (int): Number of workflows to show (default: 10)

**Returns:** Matplotlib Figure object

**Examples:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Average with error bars (standard deviation across groups)
fig = results.autoplot("rmse", by_group=False, top_n=10)
fig.show()

# Per-group comparison (faceted plot)
fig = results.autoplot("rmse", by_group=True, top_n=5)
fig.show()

# Customize after creation
fig = results.autoplot("r_squared", top_n=8)
ax = fig.gca()
ax.set_title("Model Performance by R²")
fig.savefig("group_comparison.png", dpi=300)
```

**Visualization Types:**
- `by_group=False`: Bar plot with error bars (mean ± std across groups)
- `by_group=True`: Faceted subplot showing each group separately

---

### Complete Example: Grouped Model Comparison

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflowsets import WorkflowSet
from py_workflows import workflow
from py_parsnip import linear_reg, rand_forest, boost_tree
from py_yardstick import metric_set, rmse, mae, r_squared

# Define preprocessing strategies
formulas = [
    "sales ~ price + advertising",
    "sales ~ price + advertising + I(price**2)",
    "sales ~ price * advertising"  # Interaction
]

# Define models
models = [
    linear_reg(),
    rand_forest(trees=100).set_mode('regression'),
    boost_tree(trees=50).set_engine('xgboost').set_mode('regression')
]

# Create all combinations (3 formulas × 3 models = 9 workflows)
wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

# Fit ALL workflows across ALL groups (9 workflows × 10 stores = 90 models)
results = wf_set.fit_nested(train_data, group_col='store_id')

# Analyze results
# 1. Overall best model
best_overall = results.extract_best_workflow('rmse')
print(f"Best overall: {best_overall}")

# 2. Best per group (heterogeneous patterns?)
best_by_store = results.extract_best_workflow('rmse', by_group=True)
print("Best model per store:")
print(best_by_store)

# 3. Rank all workflows
ranked = results.rank_results('rmse', n=9)
print("\nOverall ranking:")
print(ranked)

# 4. Visualize comparison
fig = results.autoplot('rmse', by_group=False, top_n=9)
fig.savefig('store_comparison.png')

# 5. Get all predictions for ensemble
all_outputs = results.collect_outputs()
```

**Key Insight:** If `best_by_store` shows different workflows for different stores, you have heterogeneous patterns and should use per-group models instead of a global model.

---

## WorkflowSetNestedResamples Class

**Purpose:** Results from cross-validation evaluation of all workflows across all groups.

**New in 2025-11-12:** This class enables robust per-group CV evaluation with automatic group column exclusion to prevent errors with supervised feature selection steps.

### Class Definition

```python title="Illustrative: NameError. NameError: name 'dataclass' is not defined"
@dataclass
class WorkflowSetNestedResamples:
    """
    Results from WorkflowSet.fit_nested_resamples() or fit_global_resamples().

    Attributes:
        workflow_set: Original WorkflowSet
        group_col: Column name containing group identifiers
        cv_results: Dict mapping (workflow_id, group) to CV results
        fit_type: "nested" or "global" indicating fitting approach
        metrics: Metric set used for evaluation
    """
    workflow_set: WorkflowSet
    group_col: str
    cv_results: Dict[Tuple[str, str], Any]
    fit_type: str
    metrics: Any
```

### Methods

#### `collect_metrics(by_group: bool = False, summarize: bool = True) -> pd.DataFrame`

Collect CV metrics from all workflows and groups.

**Parameters:**
- `by_group` (bool): Return per-group metrics (default: False)
- `summarize` (bool): If True, return mean/std across CV folds; if False, return all folds (default: True)

**Returns:** DataFrame with CV metrics

**Examples:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Averaged across groups and CV folds
metrics_avg = results.collect_metrics(by_group=False, summarize=True)
print(metrics_avg)
#   wflow_id             metric  mean_cv  std_cv  n_groups  n_folds
# 0 prep_1_linear_reg_1    rmse     47.3     3.2        10        5

# Per-group, summarized across folds
metrics_by_group = results.collect_metrics(by_group=True, summarize=True)
print(metrics_by_group)
#   wflow_id             metric  group  mean_cv  std_cv  n_folds
# 0 prep_1_linear_reg_1    rmse    USA     43.2     2.1        5
# 1 prep_1_linear_reg_1    rmse Germany    51.4     4.3        5

# All individual fold results
all_folds = results.collect_metrics(by_group=True, summarize=False)
print(all_folds)
#   wflow_id             metric  group  fold  value
# 0 prep_1_linear_reg_1    rmse    USA     1   42.1
# 1 prep_1_linear_reg_1    rmse    USA     2   44.3
```

---

#### `rank_results(metric: str, by_group: bool = False, n: int = 5) -> pd.DataFrame`

Rank workflows by CV performance.

**Parameters:**
- `metric` (str): Metric to rank by
- `by_group` (bool): Rank separately per group (default: False)
- `n` (int): Number of top workflows to return (default: 5)

**Returns:** DataFrame with top n workflows

**Examples:**
```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Overall ranking (most reliable - uses CV)
top_models_cv = results.rank_results("rmse", n=5)
print(top_models_cv)
#   rank             wflow_id  rmse_cv_mean  rmse_cv_std  n_groups
# 0    1  prep_2_rand_forest_1          40.1          2.8        10
# 1    2    prep_3_xgboost_1            42.3          3.1        10
```

---

#### `extract_best_workflow(metric: str, by_group: bool = False) -> Union[str, pd.DataFrame]`

Extract best workflow based on CV performance.

**Parameters:**
- `metric` (str): Metric to optimize
- `by_group` (bool): Return best per group (default: False)

**Returns:**
- If `by_group=False`: Best workflow ID (str)
- If `by_group=True`: DataFrame with best workflow per group

---

#### `compare_train_cv(train_stats: pd.DataFrame, metrics: Optional[List[str]] = None) -> pd.DataFrame`

**New in 2025-11-12:** Compare training vs CV performance to detect overfitting.

**Purpose:** Identify which workflows are overfitting by comparing their training performance with cross-validation performance.

**Parameters:**
- `train_stats` (pd.DataFrame): Training statistics from `fit_nested().extract_outputs()[2]`
- `metrics` (Optional[List[str]]): Metrics to compare (default: all common metrics)

**Returns:** DataFrame with train/CV comparison and overfitting indicators

**Columns:**
- `wflow_id`, `group`: Identifiers
- `{metric}_train`, `{metric}_cv`: Training and CV values
- `{metric}_diff`: Difference (train - CV)
- `{metric}_overfit_ratio`: Ratio of train to CV (closer to 1 = less overfit)
- `{metric}_status`: Status flag (🟢 Good, 🟡 Moderate Overfit, 🔴 Severe Overfit)

**Examples:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# 1. Fit on full training data
train_results = wf_set.fit_nested(train_data, group_col='country')
outputs, coeffs, train_stats = train_results.extract_outputs()

# 2. Evaluate with CV
from py_rsample import time_series_nested_cv
cv_folds = time_series_nested_cv(
    train_data,
    group_col='country',
    date_column='date',
    initial='18 months',
    assess='3 months'
)

cv_results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='country',
    metrics=metric_set(rmse, mae, r_squared)
)

# 3. Compare (ONE LINE!)
comparison = cv_results.compare_train_cv(train_stats)

print(comparison)
#   wflow_id    group  rmse_train  rmse_cv  rmse_diff  rmse_overfit_ratio rmse_status
# 0 prep_1_lr     USA        35.2     43.1        7.9                0.82  🟡 Moderate
# 1 prep_2_rf     USA        28.1     40.5       12.4                0.69  🔴 Severe
# 2 prep_3_xgb    USA        31.4     39.8        8.4                0.79  🟡 Moderate

# Find overfitting workflows
overfit = comparison[comparison['rmse_overfit_ratio'] < 0.75]
print("Overfitting workflows:")
print(overfit[['wflow_id', 'group', 'rmse_train', 'rmse_cv', 'rmse_status']])

# Best per group (using CV, not train)
best_cv = comparison.sort_values('rmse_cv').groupby('group').first()
print("\nBest workflow per group (CV performance):")
print(best_cv[['wflow_id', 'rmse_cv', 'rmse_status']])
```

**Automatic Format Detection:**
- Handles both long-format (metric/value columns) and wide-format (metrics as columns)
- Works with `fit_nested()` or `fit_global()` training stats
- Automatically aligns workflow IDs and groups

**Overfitting Thresholds:**
- **🟢 Good:** overfit_ratio > 0.90 (train and CV very similar)
- **🟡 Moderate Overfit:** 0.75 < overfit_ratio ≤ 0.90 (some overfitting)
- **🔴 Severe Overfit:** overfit_ratio ≤ 0.75 (significant overfitting)

**Use Cases:**
- Model selection: Choose models with good CV performance, not just training performance
- Regularization tuning: Identify when more regularization is needed
- Complexity assessment: Simpler models may generalize better despite lower training performance
- Production readiness: Only deploy models with 🟢 Good status

**Code References:**
- Implementation: `py_workflowsets/workflowset.py` (compare_train_cv method)
- Tests: `tests/test_workflowsets/test_compare_train_cv.py` (5 tests, all passing)
- Documentation: `.claude_debugging/COMPARE_TRAIN_CV_HELPER.md`

---

### Complete Example: CV Evaluation with Overfitting Detection

```python title="Illustrative: NameError. NameError: name 'train_data' is not defined"
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest
from py_rsample import time_series_nested_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# Setup
formulas = ["sales ~ price", "sales ~ price + advertising"]
models = [linear_reg(), rand_forest(trees=100).set_mode('regression')]
wf_set = WorkflowSet.from_cross(formulas, models)

# Step 1: Fit on full training data
train_results = wf_set.fit_nested(train_data, group_col='store_id')
outputs, coeffs, train_stats = train_results.extract_outputs()

# Step 2: Create per-group CV folds
cv_folds = time_series_nested_cv(
    train_data,
    group_col='store_id',
    date_column='date',
    initial='2 years',
    assess='3 months',
    skip='1 month'
)

# Step 3: Evaluate with CV (verbose progress)
cv_results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='store_id',
    metrics=metric_set(rmse, mae, r_squared),
    verbose=True  # Shows: Workflow 1/4, Group 1/10, Folds
)

# Step 4: Compare train vs CV
comparison = cv_results.compare_train_cv(train_stats)

# Step 5: Select best models
# Sort by CV performance (most reliable)
best_models = comparison.sort_values('rmse_cv')

# Filter out overfitting models
production_ready = comparison[comparison['rmse_status'] == '🟢 Good']

print("Production-ready models:")
print(production_ready[['wflow_id', 'group', 'rmse_cv', 'rmse_status']])
```

**Key Benefit:** The `compare_train_cv()` method makes it trivial to identify overfitting with a single line of code, preventing deployment of models that perform well in training but poorly in production.

---

### Supervised Selection Fix (2025-11-12)

**Problem Solved:** Supervised feature selection steps (step_select_permutation, step_select_shap) failed when group column was present, causing errors like "could not convert string to float: 'Algeria'".

**Solution:** `fit_nested_resamples()` and `fit_global_resamples()` automatically exclude the group column from CV splits before evaluation.

**Technical Details:**
- Group column removed from RSplit objects before passing to evaluation
- Creates new Split objects with modified data (same train/test indices)
- Supervised selection steps only see numeric features
- Group information preserved separately for results/metrics
- Code: `py_workflowsets/workflowset.py:561-584`

**Impact:** Supervised feature selection now works seamlessly with grouped data.

---

## Parallel Processing

All fit methods in WorkflowSet support parallel execution via the `n_jobs` parameter. This enables significant speedups on multi-core systems.

### `n_jobs` Parameter

**Supported Methods:**
- `fit_resamples()` - Parallelizes across workflows
- `fit_nested()` - Parallelizes across workflows
- `fit_global()` - Sequential (uses `fit_resamples` internally)
- `fit_nested_resamples()` - Parallelizes across (workflow x group) or (workflow x group x fold)
- `fit_global_resamples()` - Parallelizes across workflows

**Parameter Values:**
- **`1` or `None`**: Sequential execution (default) - safest, easiest to debug
- **`-1`**: Use all available CPU cores
- **`-2`**: Use all cores minus 1 (leave one core free for system)
- **`N > 1`**: Use exactly N workers

**Examples:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
from py_workflowsets import WorkflowSet

# Sequential (default) - safest for debugging
results = wf_set.fit_resamples(folds, metrics=metrics, n_jobs=1)

# Use all CPU cores - maximum speed
results = wf_set.fit_nested(data, group_col='country', n_jobs=-1)

# Use all cores minus 1 - responsive system
results = wf_set.fit_nested_resamples(cv_folds, group_col='country', n_jobs=-2)

# Use exactly 4 workers
results = wf_set.fit_resamples(folds, metrics=metrics, n_jobs=4)
```

**Performance Considerations:**
- Parallel execution uses the `loky` backend (true multiprocessing) via `joblib`
- Typical speedup: 3-6x on CPU-bound tasks with 4+ cores
- Sequential execution is recommended when:
  - Debugging errors
  - Running on systems with limited memory
  - Using models with their own parallelization (e.g., XGBoost with `n_jobs`)

---

### `pre_prep_recipes` Parameter

**Available on:** `fit_nested_resamples()`

The `pre_prep_recipes` parameter optimizes performance for workflows with complex recipes by prepping the recipe once per group and reusing across CV folds.

**Parameters:**
- **`pre_prep_recipes`** (bool, default=False): If True, pre-prep recipes once per group and share with all folds
- **Requires:** `flatten_folds=True` to take effect

**When to Use:**
- Workflows have expensive feature selection steps (SHAP, permutation importance)
- Multiple CV folds per group
- Large datasets where recipe prep is time-consuming

**When NOT to Use:**
- CV folds have small sample sizes (recipe should be re-prepped per fold)
- Recipes depend on fold-specific training data characteristics

**Examples:**
```python title="Illustrative: syntax. positional argument follows keyword argument"
from py_workflowsets import WorkflowSet
from py_rsample import time_series_nested_cv

# Create CV folds
cv_folds = time_series_nested_cv(data, group_col='country', ...)

# Default: prep recipe separately for each fold (safer, slower)
results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='country',
    metrics=metrics
)

# Optimized: pre-prep recipes once per group (faster, requires flatten_folds)
results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='country',
    metrics=metrics,
    n_jobs=-1,
    flatten_folds=True,
    pre_prep_recipes=True,  # Major speedup for expensive recipes
    verbose=True
)

# When CV folds are small, disable pre_prep_recipes
results = wf_set.fit_nested_resamples(
    cv_folds_small,
    group_col='country',
    metrics=metrics,
    pre_prep_recipes=False  # Default - safer for small folds
)
```

**Technical Details:**
- Recipes are prepped on the first fold's training data per group
- Prepped recipes are passed to subsequent folds via `_prepared_recipe` parameter
- Only affects workflows with Recipe preprocessors (formulas are unaffected)
- Note: `pre_prep_recipes=True` prints a message if `flatten_folds=False`

---

### `flatten_folds` Parameter

**Available on:** `fit_nested_resamples()`

Controls the parallelization granularity.

**Parameters:**
- **`flatten_folds`** (bool, default=False):
  - `False`: Parallelize across (workflow x group) - each task processes all CV folds sequentially
  - `True`: Parallelize across (workflow x group x fold) - finer granularity, more parallel tasks

**When to Use `flatten_folds=True`:**
- Many CPU cores available (8+)
- Few workflows/groups but many CV folds
- Want to enable `pre_prep_recipes` optimization

**Example:**
```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Standard parallelism (workflow x group)
results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='country',
    n_jobs=-1,
    flatten_folds=False  # Default
)

# Flattened parallelism (workflow x group x fold) - more parallel tasks
results = wf_set.fit_nested_resamples(
    cv_folds,
    group_col='country',
    n_jobs=-1,
    flatten_folds=True,
    pre_prep_recipes=True  # Only works with flatten_folds=True
)
```

---

## Complete Usage Patterns

### Pattern 1: Basic Multi-Model Comparison

**Scenario:** Compare different feature combinations with linear regression.

```python title="Illustrative: fail. FileNotFoundError: [Errno 2] No such file or directory: 'data.csv'"
import pandas as pd
import numpy as np
from py_workflowsets import WorkflowSet
from py_workflows import workflow
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# 1. Load data
data = pd.read_csv("data.csv")

# 2. Define preprocessing strategies
formulas = [
    "y ~ x1",
    "y ~ x1 + x2",
    "y ~ x1 + x2 + x3",
]

# 3. Define models
models = [linear_reg()]

# 4. Create workflow set
wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["simple", "medium", "full"]
)

# 5. Create CV folds
folds = vfold_cv(data, v=5, seed=42)

# 6. Define metrics
metrics = metric_set(rmse, mae, r_squared)

# 7. Evaluate all workflows
results = wf_set.fit_resamples(folds, metrics=metrics)

# 8. Rank results
top_workflows = results.rank_results("rmse", n=5)
print(top_workflows)

# 9. Visualize
fig = results.autoplot("rmse")
plt.show()

# 10. Select and finalize best workflow
best_wf_id = top_workflows.iloc[0]["wflow_id"]
best_wf = wf_set[best_wf_id]
final_fit = best_wf.fit(data)
```

---

### Pattern 2: Comparing Multiple Model Types

**Scenario:** Compare different model types with same preprocessing.

```python title="Illustrative: NameError. NameError: name 'WorkflowSet' is not defined"
from py_parsnip import linear_reg, rand_forest, svm_rbf, decision_tree

# Define multiple model types
models = [
    linear_reg(),
    rand_forest(trees=500, min_n=5).set_mode('regression'),
    svm_rbf(cost=1.0),
    decision_tree(tree_depth=5).set_mode('regression')
]

# Single formula
formulas = ["y ~ ."]

# Create workflow set
wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["all_features"]
)

# Evaluate
results = wf_set.fit_resamples(folds, metrics=metrics)

# Compare model types
best_per_model = results.rank_results("rmse", select_best=True)
print(best_per_model[['rank', 'model', 'rmse_mean', 'rmse_std']])
```

---

### Pattern 3: Advanced Feature Engineering Comparison

**Scenario:** Compare multiple feature engineering strategies.

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Define complex formulas
formulas = [
    "y ~ x1 + x2",                           # Baseline
    "y ~ x1 + x2 + x3 + x4",                 # More features
    "y ~ x1 + x2 + I(x1*x2)",                # Interaction
    "y ~ x1 + x2 + I(x1**2) + I(x2**2)",     # Polynomial
    "y ~ x1 + x2 + I(x1*x2) + I(x1**2)",     # Both
]

# Define model variations
models = [
    linear_reg(),                            # OLS
    linear_reg(penalty=0.01, mixture=1.0),   # Light Lasso
    linear_reg(penalty=0.1, mixture=1.0),    # Strong Lasso
    linear_reg(penalty=0.1, mixture=0.5),    # Elastic Net
]

# Create workflow set (5 × 4 = 20 workflows)
wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["baseline", "extended", "interaction", "polynomial", "combined"]
)

# Evaluate
results = wf_set.fit_resamples(folds, metrics=metrics)

# Analyze by preprocessor
metrics_df = results.collect_metrics()
by_preproc = (metrics_df[metrics_df['metric'] == 'rmse']
              .groupby('preprocessor')
              .agg({'mean': ['mean', 'min', 'max']}))
print(by_preproc)

# Best overall
top5 = results.rank_results("rmse", n=5)
print(top5)
```

---

### Pattern 4: Recipe-Based Comparison

**Scenario:** Compare different recipe preprocessing pipelines.

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_recipes import recipe, all_numeric, all_nominal

# Define preprocessing recipes
rec1 = (recipe()
    .step_normalize(all_numeric()))

rec2 = (recipe()
    .step_normalize(all_numeric())
    .step_dummy(all_nominal()))

rec3 = (recipe()
    .step_normalize(all_numeric())
    .step_poly(['x1', 'x2'], degree=2)
    .step_dummy(all_nominal()))

rec4 = (recipe()
    .step_normalize(all_numeric())
    .step_interact(["x1", "x2"])
    .step_dummy(all_nominal()))

rec5 = (recipe()
    .step_normalize(all_numeric())
    .step_pca(all_numeric(), num_comp=3)
    .step_dummy(all_nominal()))

# Models
models = [
    linear_reg(),
    rand_forest().set_mode('regression')
]

# Create workflow set
wf_set = WorkflowSet.from_cross(
    preproc=[rec1, rec2, rec3, rec4, rec5],
    models=models,
    ids=["normalized", "dummy", "poly", "interact", "pca"]
)

# Evaluate
results = wf_set.fit_resamples(folds, metrics=metrics)

# Compare preprocessing strategies
ranked = results.rank_results("rmse", n=10)
print(ranked[['rank', 'wflow_id', 'preprocessor', 'model', 'rmse_mean']])
```

---

### Pattern 5: Hyperparameter Tuning with WorkflowSets

**Scenario:** Tune hyperparameters across multiple workflows.

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_tune import tune, grid_regular, finalize_workflow

# Define tunable models
models = [
    linear_reg(penalty=tune(), mixture=tune()),
    rand_forest(trees=tune(), min_n=tune()).set_mode('regression')
]

formulas = ["y ~ x1 + x2", "y ~ x1 + x2 + x3"]

wf_set = WorkflowSet.from_cross(formulas, models)

# Define grids per model
grids = {
    # Linear regression grids
    "prep_1_linear_reg_1": grid_regular({
        "penalty": {"range": (0.001, 1.0), "trans": "log"},
        "mixture": {"range": (0, 1)}
    }, levels=5),
    "prep_2_linear_reg_1": grid_regular({
        "penalty": {"range": (0.001, 1.0), "trans": "log"},
        "mixture": {"range": (0, 1)}
    }, levels=5),

    # Random forest grids
    "prep_1_rand_forest_2": grid_regular({
        "trees": {"range": (100, 1000)},
        "min_n": {"range": (2, 20)}
    }, levels=5),
    "prep_2_rand_forest_2": grid_regular({
        "trees": {"range": (100, 1000)},
        "min_n": {"range": (2, 20)}
    }, levels=5),
}

# Tune all workflows
results = wf_set.tune_grid(
    resamples=folds,
    grid=grids,
    metrics=metrics
)

# Find best configurations
best_configs = results.rank_results("rmse", n=5)
print(best_configs)

# Finalize best workflow with best parameters
best_wf_id = best_configs.iloc[0]["wflow_id"]
best_wf = wf_set[best_wf_id]

# Get best parameters from TuneResults
tune_result = next(r["tune_results"] for r in results.results
                   if r["wflow_id"] == best_wf_id)
best_params = tune_result.select_best("rmse")

# Finalize workflow
final_wf = finalize_workflow(best_wf, best_params)
final_fit = final_wf.fit(train_data)
```

---

### Pattern 6: Time Series Workflow Comparison

**Scenario:** Compare time series models with different preprocessing.

```python title="Illustrative: NameError. NameError: name 'WorkflowSet' is not defined"
from py_parsnip import arima_reg, prophet_reg, exp_smoothing
from py_rsample import time_series_cv

# Time series specific formulas
formulas = [
    "y ~ date",
    "y ~ date + x1",
    "y ~ date + x1 + x2"
]

# Time series models
models = [
    arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1),
    prophet_reg(),
    exp_smoothing(seasonal_period=12)
]

# Create workflow set
wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["date_only", "with_x1", "with_x1_x2"]
)

# Time series CV
ts_folds = time_series_cv(
    data,
    date_column="date",
    initial="2 years",
    assess="3 months",
    cumulative=True
)

# Time series metrics
ts_metrics = metric_set(rmse, mae, mape, smape)

# Evaluate
results = wf_set.fit_resamples(ts_folds, metrics=ts_metrics)

# Compare
ranked = results.rank_results("mape", n=5)
print(ranked[['rank', 'wflow_id', 'model', 'mape_mean', 'rmse_mean']])
```

---

### Pattern 7: Explicit Workflow List with Custom IDs

**Scenario:** Create workflows with full control over each configuration.

```python title="Illustrative: NameError. NameError: name 'workflow' is not defined"
# Create explicit workflows
workflows = [
    ("baseline_ols",
     workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg())),

    ("baseline_ridge",
     workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg(penalty=0.1, mixture=0.0))),

    ("extended_ols",
     workflow()
        .add_formula("y ~ x1 + x2 + x3 + x4")
        .add_model(linear_reg())),

    ("interaction_elastic",
     workflow()
        .add_formula("y ~ x1 + x2 + I(x1*x2)")
        .add_model(linear_reg(penalty=0.1, mixture=0.5))),

    ("recipe_pca_rf",
     workflow()
        .add_recipe(recipe().step_normalize(all_numeric()).step_pca(all_numeric(), num_comp=5))
        .add_model(rand_forest(trees=500).set_mode('regression'))),
]

# Create workflow set from list
wf_set = WorkflowSet.from_workflows(workflows)

# Evaluate
results = wf_set.fit_resamples(folds, metrics=metrics)
ranked = results.rank_results("rmse", n=5)
```

---

### Pattern 8: Prediction Analysis Across Workflows

**Scenario:** Compare prediction patterns across multiple workflows.

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# Evaluate with predictions saved
results = wf_set.fit_resamples(
    folds,
    metrics=metrics,
    control={'save_pred': True}
)

# Collect all predictions
preds_df = results.collect_predictions()

# Analyze by workflow
for wf_id in wf_set:
    wf_preds = preds_df[preds_df['wflow_id'] == wf_id].copy()

    # Calculate residuals
    wf_preds['residual'] = wf_preds['y'] - wf_preds['.pred']
    wf_preds['abs_residual'] = wf_preds['residual'].abs()

    # Summary statistics
    print(f"\n{wf_id}:")
    print(f"  Mean Abs Residual: {wf_preds['abs_residual'].mean():.4f}")
    print(f"  Max Abs Residual: {wf_preds['abs_residual'].max():.4f}")

    # Residual plot
    plt.figure(figsize=(8, 4))
    plt.scatter(wf_preds['.pred'], wf_preds['residual'], alpha=0.3)
    plt.axhline(0, color='red', linestyle='--')
    plt.title(f"Residuals: {wf_id}")
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    plt.show()

# Ensemble predictions (average across workflows)
ensemble = (preds_df.groupby(['.row', 'id'])
            .agg({'.pred': 'mean', 'y': 'first'})
            .reset_index())

# Evaluate ensemble
from py_yardstick import rmse
ensemble_rmse = rmse(ensemble['y'].values, ensemble['.pred'].values)
print(f"\nEnsemble RMSE: {ensemble_rmse.iloc[0]['value']:.4f}")
```

---

### Pattern 9: Progressive Model Selection

**Scenario:** Systematically narrow down from many models to the best few.

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Stage 1: Broad screening (50+ workflows)
formulas_broad = [
    "y ~ x1", "y ~ x2", "y ~ x3",
    "y ~ x1 + x2", "y ~ x1 + x3", "y ~ x2 + x3",
    "y ~ x1 + x2 + x3",
    "y ~ x1 + x2 + x3 + x4 + x5"
]

models_broad = [
    linear_reg(),
    linear_reg(penalty=0.1, mixture=1.0),
    rand_forest(trees=100).set_mode('regression'),
    decision_tree(tree_depth=5).set_mode('regression')
]

wf_set_broad = WorkflowSet.from_cross(formulas_broad, models_broad)

# Quick evaluation (fewer folds)
folds_quick = vfold_cv(data, v=3, seed=42)
results_broad = wf_set_broad.fit_resamples(folds_quick, metrics=metrics)

# Select top 10
top10 = results_broad.rank_results("rmse", n=10)
print("Stage 1 - Top 10 workflows:")
print(top10[['rank', 'wflow_id', 'rmse_mean']])

# Stage 2: Refine top candidates (more thorough evaluation)
top10_ids = top10['wflow_id'].tolist()
refined_workflows = [(wf_id, wf_set_broad[wf_id]) for wf_id in top10_ids]

wf_set_refined = WorkflowSet.from_workflows(refined_workflows)

# More thorough evaluation
folds_thorough = vfold_cv(data, v=10, seed=42)
results_refined = wf_set_refined.fit_resamples(folds_thorough, metrics=metrics)

# Final ranking
final_ranking = results_refined.rank_results("rmse", n=5)
print("\nStage 2 - Final top 5:")
print(final_ranking[['rank', 'wflow_id', 'rmse_mean', 'rmse_std']])

# Stage 3: Hyperparameter tuning on best workflow
best_wf_id = final_ranking.iloc[0]['wflow_id']
best_wf = wf_set_refined[best_wf_id]
# ... continue with tuning ...
```

---

## Integration with Other Modules

### Integration with py_rsample

**WorkflowSets work with all resampling strategies:**

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import (
    vfold_cv,           # Standard k-fold CV
    time_series_cv,     # Time series CV
    initial_split,      # Simple train/test split
)

# Standard CV
folds = vfold_cv(data, v=10, seed=42, strata="outcome")
results = wf_set.fit_resamples(folds, metrics=metrics)

# Time series CV
ts_folds = time_series_cv(
    data,
    date_column="date",
    initial="1 year",
    assess="3 months",
    skip="1 month",
    cumulative=True
)
results = wf_set.fit_resamples(ts_folds, metrics=metrics)

# Repeated CV
folds = vfold_cv(data, v=5, repeats=3, seed=42)
results = wf_set.fit_resamples(folds, metrics=metrics)
```

---

### Integration with py_yardstick

**WorkflowSets work with all metric types:**

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
from py_yardstick import (
    # Regression metrics
    rmse, mae, mape, smape, r_squared, rsq_trad,

    # Classification metrics
    accuracy, precision, recall, f_meas, roc_auc, log_loss,

    # Metric set creation
    metric_set
)

# Regression metrics
reg_metrics = metric_set(rmse, mae, r_squared, mape)
results = wf_set.fit_resamples(folds, metrics=reg_metrics)

# Classification metrics
clf_metrics = metric_set(accuracy, precision, recall, f1, auc)
results = wf_set.fit_resamples(folds, metrics=clf_metrics)

# Custom metric selection
custom_metrics = metric_set(rmse, mae)  # Minimal set
results = wf_set.fit_resamples(folds, metrics=custom_metrics)
```

---

### Integration with py_tune

**WorkflowSets integrate seamlessly with hyperparameter tuning:**

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_tune import (
    tune,              # Mark parameters for tuning
    grid_regular,      # Regular grid
    grid_random,       # Random grid
    finalize_workflow  # Apply best parameters
)

# Example: Tune multiple workflows
# 1. Create workflows with tunable parameters
spec1 = linear_reg(penalty=tune(), mixture=tune())
spec2 = rand_forest(trees=tune(), min_n=tune()).set_mode('regression')

wf1 = workflow().add_formula("y ~ .").add_model(spec1)
wf2 = workflow().add_formula("y ~ .").add_model(spec2)

wf_set = WorkflowSet.from_workflows([
    ("elastic_net", wf1),
    ("random_forest", wf2)
])

# 2. Create grids
grids = {
    "elastic_net": grid_regular({
        "penalty": {"range": (0.001, 1.0), "trans": "log"},
        "mixture": {"range": (0, 1)}
    }, levels=5),
    "random_forest": grid_regular({
        "trees": {"range": (100, 1000)},
        "min_n": {"range": (2, 20)}
    }, levels=5)
}

# 3. Tune all workflows
results = wf_set.tune_grid(folds, grid=grids, metrics=metrics)

# 4. Extract best configurations
for result in results.results:
    wf_id = result['wflow_id']
    tune_results = result['tune_results']

    best_params = tune_results.select_best("rmse")
    print(f"{wf_id} best params:")
    print(best_params)

    # Finalize this workflow
    final_wf = finalize_workflow(wf_set[wf_id], best_params)
    final_fit = final_wf.fit(train_data)
```

---

### Integration with py_recipes

**WorkflowSets work with recipe preprocessing:**

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Steps are Recipe methods (recipe().step_normalize(...)), not importable functions
from py_recipes import (
    recipe,
    all_numeric, all_nominal, all_predictors
)

# Create recipe pipelines
recipes = [
    recipe()
        .step_impute_median(all_numeric())
        .step_normalize(all_numeric()),

    recipe()
        .step_impute_median(all_numeric())
        .step_normalize(all_numeric())
        .step_dummy(all_nominal()),

    recipe()
        .step_impute_median(all_numeric())
        .step_normalize(all_numeric())
        .step_poly(all_numeric(), degree=2)
        .step_dummy(all_nominal()),

    recipe()
        .step_impute_median(all_numeric())
        .step_normalize(all_numeric())
        .step_pca(all_numeric(), num_comp=5)
        .step_dummy(all_nominal())
]

# Models
models = [
    linear_reg(),
    rand_forest().set_mode('regression'),
    svm_rbf()
]

# Create workflow set
wf_set = WorkflowSet.from_cross(
    preproc=recipes,
    models=models,
    ids=["baseline", "dummy", "poly", "pca"]
)

# Evaluate (4 recipes × 3 models = 12 workflows)
results = wf_set.fit_resamples(folds, metrics=metrics)
```

---

### Integration with py_workflows

**WorkflowSets are built on top of py_workflows:**

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_workflows import workflow

# Manual workflow creation
wf1 = (workflow()
    .add_formula("y ~ x1 + x2")
    .add_model(linear_reg()))

wf2 = (workflow()
    .add_recipe(recipe().step_normalize(all_numeric()))
    .add_model(rand_forest().set_mode('regression')))

# Add to WorkflowSet
wf_set = WorkflowSet.from_workflows([
    ("formula_linear", wf1),
    ("recipe_rf", wf2)
])

# All workflow methods available
for wf_id in wf_set:
    wf = wf_set[wf_id]

    # Workflow methods
    fitted = wf.fit(train_data)
    preds = fitted.predict(test_data)
    eval_results = fitted.evaluate(test_data)
```

---

## Best Practices

### 1. Naming Conventions

**Use descriptive IDs that convey information:**

```python title="Illustrative: NameError. NameError: name 'WorkflowSet' is not defined"
# GOOD: Descriptive IDs
wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["baseline", "extended", "interaction", "polynomial"]
)

# AVOID: Generic IDs
wf_set = WorkflowSet.from_cross(
    preproc=formulas,
    models=models,
    ids=["prep_1", "prep_2", "prep_3", "prep_4"]
)
```

### 2. Start Simple, Iterate

**Progressive refinement strategy:**

```python title="Illustrative: NameError. NameError: name 'vfold_cv' is not defined"
# Stage 1: Quick screening with fewer folds
folds_quick = vfold_cv(data, v=3)
results_quick = wf_set.fit_resamples(folds_quick, metrics)
top10 = results_quick.rank_results("rmse", n=10)

# Stage 2: Thorough evaluation of top candidates
top_workflows = [wf_set[wf_id] for wf_id in top10['wflow_id']]
wf_set_refined = WorkflowSet.from_workflows(
    [(wf_id, wf) for wf_id, wf in zip(top10['wflow_id'], top_workflows)]
)

folds_thorough = vfold_cv(data, v=10)
results_final = wf_set_refined.fit_resamples(folds_thorough, metrics)
```

### 3. Use Appropriate Metrics

**Match metrics to your problem:**

```python title="Illustrative: NameError. NameError: name 'metric_set' is not defined"
# Regression: Standard metrics
reg_metrics = metric_set(rmse, mae, r_squared)

# Time series: Include percentage errors
ts_metrics = metric_set(rmse, mae, mape, smape)

# Imbalanced classification: Use F1, precision, recall
clf_metrics = metric_set(f1, precision, recall, accuracy)

# Multiple objectives: Track all relevant metrics
multi_metrics = metric_set(rmse, mae, r_squared, mape)
```

### 4. Save Predictions Selectively

**Only save predictions when needed (memory intensive):**

```python title="Illustrative: NameError. NameError: name 'wf_set' is not defined"
# For final evaluation - save predictions
results = wf_set.fit_resamples(
    folds,
    metrics=metrics,
    control={'save_pred': True}
)
preds_df = results.collect_predictions()

# For screening - don't save predictions
results = wf_set.fit_resamples(folds, metrics=metrics)
```

### 5. Document Workflow Decisions

**Keep track of what you tried:**

```python title="Illustrative: NameError. NameError: name 'WorkflowSet' is not defined"
# Create workflow set with documentation
formulas = {
    "baseline": "y ~ x1 + x2",              # Initial hypothesis
    "extended": "y ~ x1 + x2 + x3",         # Add seasonality
    "interaction": "y ~ x1 + x2 + I(x1*x2)", # Test interaction
}

wf_set = WorkflowSet.from_cross(
    preproc=list(formulas.values()),
    models=models,
    ids=list(formulas.keys())
)

# Save results with context
results_summary = results.rank_results("rmse", n=10)
results_summary.to_csv("model_comparison_2024-11-09.csv", index=False)

# Document in notebook/script
"""
Model Comparison Results - 2024-11-09
=====================================
Best workflow: interaction_linear_reg_1
CV RMSE: 1.158 ± 0.108
Test RMSE: 1.174

Key findings:
- Interaction term improved RMSE by 8.7%
- Polynomial features didn't help (overfitting)
- Regularization (Lasso) slightly worse than OLS
"""
```

### 6. Validate on Held-Out Test Set

**Always confirm CV results on test data:**

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_rsample import initial_split, training, testing

# Split data
split = initial_split(data, prop=0.75)
train = training(split)
test = testing(split)

# Cross-validate on training data only
folds = vfold_cv(train, v=5)
results = wf_set.fit_resamples(folds, metrics=metrics)

# Get best workflow
best_wf_id = results.rank_results("rmse").iloc[0]['wflow_id']
best_wf = wf_set[best_wf_id]

# Fit on full training data
final_fit = best_wf.fit(train)

# Evaluate on test set
test_preds = final_fit.predict(test)
test_rmse = rmse(test['y'].values, test_preds['.pred'].values)

print(f"CV RMSE: {results.rank_results('rmse').iloc[0]['rmse_mean']:.4f}")
print(f"Test RMSE: {test_rmse.iloc[0]['value']:.4f}")
```

### 7. Visualize Multiple Metrics

**Compare workflows across multiple dimensions:**

```python title="Illustrative: NameError. NameError: name 'plt' is not defined"
# Create comparison plots
metrics_list = ['rmse', 'mae', 'r_squared']

fig, axes = plt.subplots(1, len(metrics_list), figsize=(18, 6))

for i, metric in enumerate(metrics_list):
    results.autoplot(metric, top_n=10)
    plt.sca(axes[i])

plt.tight_layout()
plt.savefig("multi_metric_comparison.png", dpi=300)
plt.show()
```

### 8. Handle Different Model Types Appropriately

**Be aware of model-specific requirements:**

```python title="Illustrative: NameError. NameError: name 'rand_forest' is not defined"
# Classification models need mode set
clf_models = [
    rand_forest(trees=500).set_mode('classification'),
    decision_tree(tree_depth=10).set_mode('classification'),
    svm_rbf().set_mode('classification')
]

# Time series models need date column
ts_formulas = ["y ~ date", "y ~ date + x1"]
ts_models = [arima_reg(), prophet_reg()]

# Some models require specific data formats
# (e.g., prophet needs 'ds' and 'y' columns)
```

---

## Common Patterns

### Pattern: Comparing Regularization Strengths

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
# Create grid of regularization strengths
penalties = [0.001, 0.01, 0.1, 1.0, 10.0]
mixtures = [0.0, 0.25, 0.5, 0.75, 1.0]  # Ridge to Lasso

models = []
for penalty in penalties:
    for mixture in mixtures:
        models.append(linear_reg(penalty=penalty, mixture=mixture))

wf_set = WorkflowSet.from_cross(
    preproc=["y ~ ."],
    models=models
)

results = wf_set.fit_resamples(folds, metrics=metrics)
ranked = results.rank_results("rmse", n=10)
```

### Pattern: Ensemble via Averaging

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Get top 5 workflows
top5 = results.rank_results("rmse", n=5)
top5_ids = top5['wflow_id'].tolist()

# Fit all on training data
fitted_models = {}
for wf_id in top5_ids:
    wf = wf_set[wf_id]
    fitted_models[wf_id] = wf.fit(train_data)

# Predict with all models
all_preds = []
for wf_id, fitted in fitted_models.items():
    preds = fitted.predict(test_data)
    all_preds.append(preds['.pred'])

# Average predictions
ensemble_pred = pd.DataFrame(all_preds).mean(axis=0)

# Evaluate ensemble
test_y = test_data['y'].values
ensemble_rmse = np.sqrt(np.mean((test_y - ensemble_pred.values)**2))
print(f"Ensemble RMSE: {ensemble_rmse:.4f}")
```

### Pattern: Workflow Filtering by Model Type

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Get metrics for all workflows
metrics_df = results.collect_metrics()

# Filter by model type
linear_models = metrics_df[metrics_df['model'] == 'linear_reg']
rf_models = metrics_df[metrics_df['model'] == 'rand_forest']

# Compare
print("Best Linear Model:")
print(linear_models[linear_models['metric'] == 'rmse'].nsmallest(1, 'mean'))

print("\nBest Random Forest:")
print(rf_models[rf_models['metric'] == 'rmse'].nsmallest(1, 'mean'))
```

### Pattern: Export Results for Reporting

```python title="Illustrative: NameError. NameError: name 'results' is not defined"
# Collect all results
metrics_summary = results.collect_metrics(summarize=True)
ranked_results = results.rank_results("rmse", n=20)

# Export to CSV
metrics_summary.to_csv("workflow_metrics_summary.csv", index=False)
ranked_results.to_csv("workflow_rankings_rmse.csv", index=False)

# Export workflow info
wf_set.info.to_csv("workflow_definitions.csv", index=False)

# Create report
report = {
    'date': '2024-11-09',
    'n_workflows': len(wf_set),
    'n_folds': folds.v,
    'best_workflow': ranked_results.iloc[0]['wflow_id'],
    'best_rmse': ranked_results.iloc[0]['rmse_mean'],
    'best_rmse_std': ranked_results.iloc[0]['rmse_std']
}

import json
with open('workflow_comparison_report.json', 'w') as f:
    json.dump(report, f, indent=2)
```

---

## Summary

**py_workflowsets provides:**

1. **Efficient multi-model comparison** via cross-products and explicit lists
2. **Standardized evaluation** across all workflows with consistent metrics
3. **Easy ranking and selection** of best-performing workflows
4. **Automatic visualization** for quick insights
5. **Seamless integration** with all py-tidymodels modules
6. **Formula generation** for systematic feature exploration
7. **Recipe grid generation** for preprocessing strategy comparison
8. **Parallel processing** for significant speedups on multi-core systems

**Key Classes:**
- **WorkflowSet**: Collection of workflows for comparison
- **WorkflowSetResults**: CV evaluation results with metrics and analysis methods
- **WorkflowSetNestedResults**: Grouped/panel model comparison results
- **WorkflowSetNestedResamples**: Grouped CV evaluation with overfitting detection

**Formula and Recipe Generation Functions:**
- `generate_formula_combinations()`: Generate all formula combinations (combination or positional mode)
- `leave_out_formula_vars()`: Alias for combination mode formula generation
- `generate_recipe_grid()`: Generate recipe combinations from named step options
- `generate_recipe_combinations()`: Generate recipes from positional step groups
- `all_combinations()`: Generate power set of steps for recipe grid

**Standard Workflow Methods:**
- `from_cross()`: Create cross-product of preprocessors and models
- `from_workflows()`: Create from explicit list
- `fit_resamples()`: CV evaluation without tuning
- `tune_grid()`: CV evaluation with hyperparameter tuning
- `collect_metrics()`: Aggregate metrics across workflows
- `rank_results()`: Rank workflows by performance
- `autoplot()`: Automatic visualization

**Grouped Modeling Methods:**
- `fit_nested()`: Fit all workflows across all groups (per-group models)
- `fit_global()`: Fit all workflows with group as feature (global models)
- `fit_nested_resamples()`: Per-group CV evaluation
- `fit_global_resamples()`: Global model CV with per-group evaluation
- `compare_train_cv()`: Detect overfitting by comparing train vs CV performance
- `compare_conformal()`: Compare conformal prediction intervals across all workflows

**`per_group_prep` Defaults:**
- `Workflow.fit_nested()` defaults `per_group_prep=True` (prep recipe per group)
- `WorkflowSet.fit_nested()` defaults `per_group_prep=True` (same as `Workflow.fit_nested()`; pass `False` to prep once)
- This is intentional: WorkflowSet processes many workflows so the default prioritizes speed. Set explicitly when the difference matters.

**Parallel Processing Parameters:**
- `n_jobs`: Control parallelization (1=sequential, -1=all cores, -2=all minus 1, N=specific)
- `pre_prep_recipes`: Pre-prep recipes once per group for expensive feature selection (requires `flatten_folds=True`)
- `flatten_folds`: Parallelize across (workflow x group x fold) for finer granularity

**Typical Standard Workflow:**
1. Define preprocessing strategies and models
2. Create WorkflowSet via `from_cross()` or `from_workflows()`
3. Create resampling folds (vfold_cv, time_series_cv)
4. Evaluate with `fit_resamples()` or `tune_grid()`
5. Analyze with `rank_results()` and `autoplot()`
6. Select best workflow and finalize on full data

**Typical Grouped Workflow:**
1. Create WorkflowSet with multiple preprocessing/model combinations
2. Fit all workflows on all groups: `results = wf_set.fit_nested(data, group_col='country', n_jobs=-1)`
3. Identify heterogeneous patterns: `best_by_group = results.extract_best_workflow('rmse', by_group=True)`
4. For robust selection, use CV: `cv_results = wf_set.fit_nested_resamples(cv_folds, group_col='country', n_jobs=-1)`
5. Detect overfitting: `comparison = cv_results.compare_train_cv(train_stats)`
6. Deploy production-ready models

---

**Related Documentation:**
- **COMPLETE_MODEL_REFERENCE.md** - 78 model spec files with 99 engines
- **COMPLETE_WORKFLOW_REFERENCE.md** - Workflow composition
- **COMPLETE_PANEL_GROUPED_GUIDE.md** - Comprehensive grouped modeling guide
- **COMPLETE_TUNING_REFERENCE.md** - Hyperparameter tuning
- **COMPLETE_RECIPE_REFERENCE.md** - All 184 recipe step methods
- **RESAMPLING_GUIDE.md** (planned) - time_series_nested_cv, time_series_global_cv

**Example Notebooks:**
- examples/11_workflowsets_demo.ipynb - Standard multi-model comparison
- _md/forecasting_workflowsets_grouped.ipynb - Grouped model comparison
- _md/forecasting_workflowsets_cv_grouped.ipynb - CV with grouped data
- _md/forecasting_advanced_workflow_grouped.ipynb - Advanced grouped workflows

**Code References:**
- `py_workflowsets/workflowset.py` - Main WorkflowSet class and methods
- `py_workflowsets/formula_generator.py` - Formula combination generation
- `py_workflowsets/recipe_generator.py` - Recipe grid generation
- `py_workflowsets/parallel_utils.py` - Parallel processing utilities
- `tests/test_workflowsets/` - All workflowset tests (72 tests)

---

**Total Classes Documented:** 4
**Total Functions Documented:** 5 formula/recipe generators
**Total Methods:** 30+ across all classes
**Library Tests:** 55 test files under `tests/test_workflowsets/`
**Last Updated:** 2026-03-16
**Project:** py-tidymodels v1.1.0 (Python port of R tidymodels)

**End of Reference Document**
