# Genetic Algorithm Feature Selection Guide

**See also:** [Chapter 73](../chapters/154-embedded-and-search-selectors.md) for the genetic algorithm beside the other embedded selectors.

**py-tidymodels Advanced Feature Selection with Evolutionary Optimization**

*Last Updated: 2026-03-16 | Library Version: v1.1.0 — 1169 test files, 78 model spec files, 99 engines on the default import, 184 recipe step methods*

This guide covers the `step_select_genetic_algorithm` recipe step for evolutionary feature selection, including single-objective optimization, multi-objective NSGA-II, statistical constraints, and ensemble modes.

---

## Table of Contents

1. [Overview](#overview)
2. [Quick Start Examples](#quick-start-examples)
3. [Complete Parameter Reference](#complete-parameter-reference)
4. [Statistical Constraints Deep Dive](#statistical-constraints-deep-dive)
5. [NSGA-II Multi-Objective Optimization](#nsga-ii-multi-objective-optimization)
6. [NSGA-III Many-Objective Optimization](#nsga-iii-many-objective-optimization)
7. [Ensemble Mode](#ensemble-mode)
8. [Island Model Parallelization](#island-model-parallelization)
9. [Advanced Configuration](#advanced-configuration)
10. [Cross-Validation Options](#cross-validation-options)
11. [Integration with Workflows](#integration-with-workflows)
12. [Visualization Methods](#visualization-methods)
13. [Performance Optimization](#performance-optimization)
14. [Feature Screening Pre-filter](#feature-screening-pre-filter)
15. [Multi-fidelity CV Evaluation](#multi-fidelity-cv-evaluation)
16. [Comparison with Other Selection Methods](#comparison-with-other-selection-methods)
17. [Troubleshooting](#troubleshooting)
18. [Complete Examples](#complete-examples)
19. [Best Practices](#best-practices)
20. [Related Guides](#related-guides)

---

## Overview

### What is Genetic Algorithm Feature Selection?

Genetic algorithm (GA) feature selection uses evolutionary optimization to find optimal feature subsets. Unlike greedy methods (like RFE), GAs explore the solution space globally, making them effective for:

- **Complex feature interactions**: GAs can discover non-obvious feature combinations
- **Constrained optimization**: Enforce statistical requirements (p-values, VIF, etc.)
- **Multi-objective trade-offs**: Balance model performance vs sparsity vs cost
- **Robust selection**: Ensemble mode combines multiple runs for stability

### Key Features

| Feature | Description |
|---------|-------------|
| **Single-Objective GA** | Standard genetic algorithm optimizing one metric |
| **NSGA-II** | Multi-objective optimization with Pareto fronts |
| **Statistical Constraints** | p-value, VIF, coefficient stability, effect size |
| **Ensemble Mode** | Multiple GA runs for robust feature selection |
| **Warm Start** | Seed population with high-importance or low-correlation features |
| **Adaptive Operators** | Dynamic mutation/crossover based on population diversity |
| **Contribution Ranking** | Drop-one ablation for top_n feature selection |
| **RawFitnessEvaluator** | Bypasses formulaic for simple formulas (7.1x speedup) |
| **LRU Fitness Cache** | Caches duplicate chromosome evaluations automatically |
| **Local RNG** | `np.random.default_rng(seed)` for thread-safe reproducibility |

### When to Use GA vs Other Methods

| Scenario | Recommended Method |
|----------|-------------------|
| Need statistical guarantees (p-value, VIF) | **Genetic Algorithm** |
| Complex feature interactions | **Genetic Algorithm** |
| Multiple objectives (performance + sparsity + cost) | **Genetic Algorithm (NSGA-II)** |
| Quick baseline selection | RFE or Permutation |
| Pure importance ranking | Boruta or SHAP |
| Very large feature sets (10,000+) | Permutation or filtering first |

---

## Quick Start Examples

![GA feature selection: single-objective with optional p-value/VIF constraints, or NSGA-II/III Pareto (performance vs sparsity). Same fast_non_dominated_sort as WorkflowSetResults.pareto().](../images/quickstart/qs_nsga2.png)

### Basic Usage

```python title="step_select_genetic_algorithm on a recipe"
from py_recipes import recipe
from py_recipes.steps import step_select_genetic_algorithm
from py_parsnip import linear_reg

# Create recipe with GA feature selection
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    top_n=10,              # Select exactly 10 features
    generations=50,
    random_state=42
)

# Prep and bake
prepared = rec.prep(data)
selected_data = prepared.bake(data)
```

### With Statistical Constraints

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    top_n=15,
    constraints={
        'p_value': {'max': 0.05, 'method': 'bonferroni'},
        'vif': {'max': 5.0, 'exclude_if_exceeded': True},
        'coef_stability': {'min': 0.7, 'method': 'correlation'}
    },
    cv_folds=5,
    verbose=True
)
```

### Multi-Objective with NSGA-II

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    use_nsga2=True,
    nsga2_objectives=['performance', 'sparsity', 'cost'],
    nsga2_selection_method='knee_point',
    feature_costs={'feature1': 1.0, 'feature2': 2.0, 'feature3': 3.0},
    population_size=50,  # Must be even for NSGA-II
    generations=100
)
```

---

## Complete Parameter Reference

### Core Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `outcome` | str | *required* | Name of the outcome variable |
| `model` | ModelSpec | *required* | Parsnip model for fitness evaluation |
| `columns` | selector | None | Columns to consider (None = all numeric predictors) |
| `metric` | str/Callable | 'rmse' | Metric to optimize (see metrics table) |
| `maximize` | bool | False | True for R², accuracy; False for RMSE, MAE |
| `top_n` | int | None | Exact number of features to select |
| `min_features` | int | 1 | Minimum features required |
| `max_features` | int | None | Maximum features allowed (soft constraint) |

---

#### Core Parameters: Detailed Explanations

##### `outcome` (required)
The target variable your model predicts. This column is used during fitness evaluation and is **automatically excluded** from feature selection candidates.

```python title="Illustrative: syntax. positional argument follows keyword argument"
# For a dataset with columns: date, y, x1, x2, x3, x4
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',  # GA will only consider x1, x2, x3, x4
    ...
)
```

**Important:** The outcome must be numeric for regression metrics (RMSE, MAE) or categorical/binary for classification metrics (accuracy, F1).

##### `model` (required)
The model used to evaluate feature subset fitness. **This does NOT need to match your final model** - you can use a fast model for selection and a complex model for final training.

```python title="Illustrative: syntax. positional argument follows keyword argument"
from py_parsnip import linear_reg, rand_forest, boost_tree

# Fast: Use linear model for quick evaluations
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),  # Fast, ~100 evaluations/second
    ...
)

# Accurate: Use same model as final (slower but more accurate selection)
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=rand_forest(n_estimators=100),  # Slower but captures interactions
    ...
)

# Compromise: Lightweight version of target model
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=boost_tree(n_estimators=50),  # Fast boosting for evaluation
    ...
)
# Then use boost_tree(n_estimators=500) for final training
```

**Recommendation:** Use `linear_reg()` for speed with 100+ features, `rand_forest(n_estimators=50)` when interactions matter.

##### `columns` (selector or None)
Specifies which columns to consider for selection. `None` (default) considers all numeric predictors.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from py_recipes.selectors import all_numeric_predictors, starts_with

# Default: all numeric predictors
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    columns=None  # Considers ALL numeric columns except outcome
)

# Only columns starting with 'sensor_'
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    columns=starts_with('sensor_')  # Only sensor_1, sensor_2, etc.
)

# Explicit list
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    columns=['feature1', 'feature2', 'feature3', 'feature4', 'feature5']
)
```

##### `metric` (string or callable)
Defines how feature subsets are scored. Built-in metrics are optimized; custom callables provide flexibility.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Regression metrics
metric='rmse'        # Root Mean Squared Error - penalizes large errors
metric='mae'         # Mean Absolute Error - robust to outliers
metric='mape'        # Mean Absolute Percentage Error - scale-independent
metric='r_squared'   # Coefficient of determination (use maximize=True)

# Classification metrics
metric='accuracy'    # Overall correctness (use maximize=True)
metric='f1'          # Balance of precision/recall (use maximize=True)
metric='auc_roc'     # Area under ROC curve (use maximize=True)

# Custom metric: function(y_true, y_pred) -> float
def weighted_mape(y_true, y_pred, weights=None):
    """MAPE with custom weighting for recent observations."""
    if weights is None:
        weights = np.linspace(0.5, 1.5, len(y_true))  # Recent obs weighted more
    mask = y_true != 0
    errors = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    return np.average(errors, weights=weights[mask])

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric=weighted_mape,
    maximize=False  # Lower is better
)
```

##### `maximize` (bool)
**Critical parameter** - tells GA whether to maximize or minimize the metric.

```python title="Illustrative: syntax. invalid syntax. Maybe you meant '==' or ':=' instead of '='?"
# Minimize (maximize=False) for error metrics:
metric='rmse', maximize=False   # Lower RMSE = better
metric='mae', maximize=False    # Lower MAE = better
metric='mape', maximize=False   # Lower MAPE = better
metric='log_loss', maximize=False

# Maximize (maximize=True) for score metrics:
metric='r_squared', maximize=True     # Higher R² = better
metric='accuracy', maximize=True      # Higher accuracy = better
metric='f1', maximize=True           # Higher F1 = better
metric='auc_roc', maximize=True      # Higher AUC = better
```

**Warning:** Setting `maximize` incorrectly will cause GA to select the **worst** features!

##### `top_n` (int or None)
Forces exactly N features to be selected, using **contribution ranking** (drop-one ablation analysis).

```python title="Illustrative: syntax. positional argument follows keyword argument"
# Select exactly 10 features
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    top_n=10,  # After GA converges, rank features and take top 10
    ...
)
```

**How it works:**
1. GA finds optimal feature subset (e.g., 15 features)
2. Drop-one analysis: evaluate model without each feature
3. Rank by contribution = (fitness_with - fitness_without)
4. Select top N contributors

```python
# Effect demonstration
# GA finds: [feat1, feat2, feat3, feat4, feat5] with RMSE=0.5
# Drop-one analysis:
#   Without feat1: RMSE=0.7 → contribution=0.2
#   Without feat2: RMSE=0.8 → contribution=0.3  ← Most important
#   Without feat3: RMSE=0.55 → contribution=0.05
#   Without feat4: RMSE=0.52 → contribution=0.02 ← Least important
#   Without feat5: RMSE=0.6 → contribution=0.1
# top_n=3 → selects: [feat2, feat1, feat5]
```

##### `min_features` and `max_features`
Soft constraints on feature count. Chromosomes violating these receive penalties.

```python title="Illustrative: syntax. positional argument follows keyword argument"
# At least 5, at most 20 features
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    min_features=5,   # Penalize if <5 features selected
    max_features=20,  # Penalize if >20 features selected
    ...
)
```

**Penalty mechanics:**
- Below `min_features`: fitness × (1 + 0.1 × deficit)²
- Above `max_features`: fitness × (1 + 0.1 × excess)²

```python
# Example: max_features=10, chromosome has 15 features
# Excess = 5
# Penalty multiplier = (1 + 0.1 × 5)² = 2.25
# Fitness 0.5 becomes 0.5 × 2.25 = 1.125 (worse)
```

---

### Available Metrics

| Metric | maximize | Description |
|--------|----------|-------------|
| `'rmse'` | False | Root mean squared error |
| `'mae'` | False | Mean absolute error |
| `'mape'` | False | Mean absolute percentage error |
| `'smape'` | False | Symmetric MAPE |
| `'r_squared'` | True | R-squared (coefficient of determination) |
| `'adjusted_r_squared'` | True | Adjusted R-squared |
| `'accuracy'` | True | Classification accuracy |
| `'f1'` | True | F1 score |
| `'precision'` | True | Precision |
| `'recall'` | True | Recall |
| `'auc_roc'` | True | Area under ROC curve |
| `'log_loss'` | False | Log loss |
| `'brier_score'` | False | Brier score |
| Custom callable | varies | `f(y_true, y_pred) -> float` |

### Feature Constraints

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mandatory_features` | list | [] | Features that must always be included |
| `forbidden_features` | list | [] | Features that must never be included |
| `feature_costs` | dict | {} | Cost per feature (for cost_weight or NSGA-II) |
| `max_total_cost` | float | None | Maximum total cost of selected features |
| `cost_weight` | float | 0.0 | Weight for cost penalty in fitness |
| `sparsity_weight` | float | 0.0 | Weight for sparsity penalty in fitness |

---

#### Feature Constraints: Detailed Explanations

##### `mandatory_features` (list)
Features that **must** be included in every chromosome. Useful for domain knowledge requirements.

```python title="Illustrative: syntax. positional argument follows keyword argument"
# Business requires these features in any model
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    mandatory_features=['revenue', 'customer_count'],  # Always included
    ...
)
```

**Use cases:**
- Regulatory requirements (must include certain risk factors)
- Business logic (core metrics that stakeholders expect)
- Known causal relationships (domain expert input)

```python
# Regulatory model: must include credit score and income
mandatory_features=['credit_score', 'annual_income', 'debt_to_income']

# Time series: always include recent lags
mandatory_features=['y_lag1', 'y_lag2', 'y_lag7']
```

##### `forbidden_features` (list)
Features that **must NOT** be included. Bits corresponding to these are always set to 0.

```python title="Illustrative: syntax. positional argument follows keyword argument"
# Exclude leaky or problematic features
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    forbidden_features=['future_date', 'target_leak', 'id_column'],
    ...
)
```

**Use cases:**
- Data leakage prevention (features created from target)
- Fairness (excluding protected attributes)
- Production constraints (expensive sensors to avoid)

```python
# Prevent discrimination
forbidden_features=['gender', 'race', 'zip_code']

# Avoid production-impossible features
forbidden_features=['competitor_price', 'future_stock_level']
```

##### `feature_costs` (dict)
Assigns acquisition/computation costs to features. Used with `cost_weight` or NSGA-II `'cost'` objective.

```python title="Illustrative: syntax. positional argument follows keyword argument"
# Define costs (higher = more expensive)
feature_costs = {
    'cheap_metric': 1.0,          # Readily available
    'moderate_api': 10.0,         # Requires API call
    'expensive_sensor': 100.0,    # Hardware investment
    'very_expensive_lab': 1000.0  # Lab testing required
}

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    feature_costs=feature_costs,
    cost_weight=0.1,  # Penalty for expensive features
    ...
)
```

**Real-world examples:**

```python
# Healthcare: test costs
feature_costs = {
    'age': 0,           # Free (already known)
    'bmi': 1,           # Basic measurement
    'blood_pressure': 5,  # Nurse visit
    'cholesterol': 20,  # Blood draw
    'mri_result': 500,  # Expensive imaging
    'genetic_marker': 2000  # Specialized test
}

# Manufacturing: sensor costs
feature_costs = {
    'temperature_basic': 10,   # Cheap thermocouple
    'temperature_precise': 100,  # Precision RTD
    'vibration': 500,          # Accelerometer
    'spectral_analysis': 5000  # Spectrometer
}
```

##### `max_total_cost` (float)
Hard constraint on total feature cost. Solutions exceeding this are heavily penalized.

```python title="Illustrative: syntax. positional argument follows keyword argument"
# Budget constraint: max $1000 in feature costs
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    feature_costs=feature_costs,
    max_total_cost=1000.0,  # Budget cap
    ...
)
```

**Penalty:** Solutions exceeding `max_total_cost` receive fitness × 10 penalty.

##### `cost_weight` (float, 0.0-1.0)
Soft penalty for total feature cost. Adds to fitness: `fitness + cost_weight × total_cost`.

```python
# Light cost pressure
cost_weight=0.01  # Slight preference for cheaper solutions

# Moderate cost pressure
cost_weight=0.1   # Notable preference for cheaper solutions

# Strong cost pressure
cost_weight=0.5   # Heavy preference for cheaper solutions
```

**Example effect:**

```python
# Two solutions with same prediction accuracy:
# Solution A: RMSE=0.5, total_cost=100
# Solution B: RMSE=0.5, total_cost=500

# With cost_weight=0.01:
# Fitness A = 0.5 + 0.01×100 = 1.5
# Fitness B = 0.5 + 0.01×500 = 5.5
# → Solution A preferred (4× better fitness)
```

##### `sparsity_weight` (float, 0.0-1.0)
Soft penalty for number of features. Adds: `fitness + sparsity_weight × n_features`.

```python title="Illustrative: syntax. positional argument follows keyword argument"
# Prefer simpler models
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    sparsity_weight=0.05,  # Slight preference for fewer features
    ...
)
```

**Example effect:**

```python
# Two solutions with similar accuracy:
# Solution A: RMSE=0.50, 5 features
# Solution B: RMSE=0.48, 15 features

# With sparsity_weight=0.02:
# Fitness A = 0.50 + 0.02×5 = 0.60
# Fitness B = 0.48 + 0.02×15 = 0.78
# → Solution A preferred (simpler is better)
```

**When to use:**
- Interpretability requirements
- Production deployment constraints
- Overfitting prevention

---

### GA Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `population_size` | int | 50 | Population size (must be even for NSGA-II) |
| `generations` | int | 100 | Maximum generations |
| `mutation_rate` | float | 0.1 | Probability of bit-flip mutation per gene |
| `crossover_rate` | float | 0.8 | Probability of crossover |
| `elitism` | float | 0.1 | Proportion of top individuals to preserve |
| `tournament_size` | int | 3 | Tournament selection size |
| `crossover_method` | str | 'single_point' | 'single_point', 'two_point', 'uniform' |
| `selection_method` | str | 'tournament' | 'tournament', 'roulette', 'rank' |
| `initial_selection_rate` | float | 0.5 | Initial probability of feature selection |

---

#### GA Parameters: Detailed Explanations

##### `population_size` (int)
Number of candidate solutions (chromosomes) in each generation. **Larger populations explore more solutions but are slower.**

```python
# Small population - fast, may miss optima
population_size=20   # Good for <30 features, quick experiments

# Medium population - balanced (default)
population_size=50   # Good for 30-100 features

# Large population - thorough exploration
population_size=100  # Good for 100+ features, complex interactions

# Very large - exhaustive search
population_size=200  # For critical applications with many features
```

**Visual representation:**
```
Population = collection of chromosomes
Each chromosome = binary string representing feature selection

Gen 0:  [1,0,1,1,0], [0,1,0,1,1], [1,1,0,0,1], ...  (50 chromosomes)
        ↓ selection, crossover, mutation
Gen 1:  [1,1,1,1,0], [0,1,0,1,0], [1,1,0,1,1], ...  (50 chromosomes)
        ↓ ...
Gen N:  [1,1,0,1,0], [1,1,0,1,0], [1,1,0,1,0], ...  (converged)
```

**Sizing guidelines:**

| Feature Count | Recommended Size | Reasoning |
|---------------|-----------------|-----------|
| < 30 | 20-30 | Solution space is small |
| 30-100 | 50-100 | Good balance |
| 100-500 | 100-200 | Need more diversity |
| > 500 | Pre-filter first | Too slow otherwise |

**NSGA-II requirement:** Must be **even** for binary tournament selection.

##### `generations` (int)
Maximum number of evolutionary cycles. Each generation performs selection → crossover → mutation.

```python
# Few generations - quick but may not converge
generations=30    # For fast experiments

# Standard generations
generations=100   # Default, good for most problems

# Many generations - for complex problems
generations=300   # When convergence is slow

# Very many - when you have time
generations=500   # For production with complex constraints
```

**Typical convergence patterns:**

```
RMSE
 1.0 ┤
 0.8 ┤───╮
 0.6 ┤    ╰───╮
 0.5 ┤        ╰───────────────  ← Often converges by gen 50-100
 0.4 ┤
     └──────────────────────────
     0    50   100   150   200  Generations
```

**Early stopping:** Use `convergence_patience` to stop early if no improvement.

##### `mutation_rate` (float, 0.0-1.0)
Probability of flipping each bit (feature on/off) in a chromosome after crossover.

```python
# Low mutation - exploitation focus (fine-tuning good solutions)
mutation_rate=0.01  # Very stable, may get stuck in local optima

# Standard mutation
mutation_rate=0.1   # Default, good balance

# High mutation - exploration focus (escaping local optima)
mutation_rate=0.3   # More random, slower convergence

# Very high - almost random search
mutation_rate=0.5   # Not recommended, loses GA benefits
```

**Mutation visualization:**
```
Before mutation (mutation_rate=0.1):
Chromosome: [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
            ↓     ↓                 ↓
Mutated:    [0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
            ↑     ↑                 ↑
            (10% of bits flipped randomly)
```

**Adaptive mutation:** Enable `adaptive_mutation=True` to auto-adjust based on diversity.

##### `crossover_rate` (float, 0.0-1.0)
Probability that two parents will exchange genetic material to create children.

```python
# Low crossover - more mutation-driven
crossover_rate=0.5  # Parents often pass directly to children

# Standard crossover
crossover_rate=0.8  # Default, good mixing of genetic material

# High crossover - aggressive mixing
crossover_rate=0.95 # Almost always combines parents
```

**When crossover doesn't happen:** Children are copies of parents (with possible mutation).

##### `elitism` (float, 0.0-0.5)
Proportion of best individuals that survive unchanged to the next generation.

```python
# No elitism - can lose best solutions
elitism=0.0   # Pure evolutionary, may oscillate

# Light elitism
elitism=0.05  # Keep top 5% unchanged

# Standard elitism (default)
elitism=0.1   # Keep top 10%, prevents regression

# Heavy elitism - slow exploration
elitism=0.3   # Keep top 30%, very conservative
```

**Effect visualization:**
```
Generation N (sorted by fitness):
[Best], [2nd], [3rd], [4th], [5th], [6th], [7th], [8th], [9th], [10th]
  ↓       ↓      ↓
Elitism=0.3: These 3 pass directly to Gen N+1

Generation N+1:
[Best], [2nd], [3rd], [child1], [child2], [child3], ...
  ↑       ↑      ↑
  (preserved)    (from crossover/mutation of remaining 7)
```

##### `tournament_size` (int)
Number of individuals competing in tournament selection. Winner (best fitness) becomes a parent.

```python
# Small tournament - weak selection pressure
tournament_size=2   # 50% chance of best winning

# Standard tournament
tournament_size=3   # Default, good balance

# Large tournament - strong selection pressure
tournament_size=5   # 80%+ chance of best winning

# Very large - almost deterministic
tournament_size=10  # Top individuals dominate reproduction
```

**Selection pressure trade-off:**
- **Small tournament:** More diversity, slower convergence
- **Large tournament:** Faster convergence, may lose diversity

##### `crossover_method` (str)
How genetic material is exchanged between parents.

```python
crossover_method='single_point'  # Default
crossover_method='two_point'
crossover_method='uniform'
```

**Visualization:**

```
Parent 1: [1, 0, 1, 1, 0 | 0, 1, 0, 1, 0]
Parent 2: [0, 1, 0, 0, 1 | 1, 0, 1, 0, 1]
                        ↑
                  crossover point

SINGLE_POINT (one cut):
Child 1:  [1, 0, 1, 1, 0 | 1, 0, 1, 0, 1]  (P1 left + P2 right)
Child 2:  [0, 1, 0, 0, 1 | 0, 1, 0, 1, 0]  (P2 left + P1 right)

TWO_POINT (two cuts):
Parent 1: [1, 0 | 1, 1, 0, 0 | 1, 0, 1, 0]
Parent 2: [0, 1 | 0, 0, 1, 1 | 0, 1, 0, 1]
Child 1:  [1, 0 | 0, 0, 1, 1 | 1, 0, 1, 0]  (P1-P2-P1)

UNIFORM (each bit independently):
Parent 1: [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
Parent 2: [0, 1, 0, 0, 1, 1, 0, 1, 0, 1]
Mask:     [0, 1, 0, 1, 0, 1, 1, 0, 0, 1]  (random)
Child 1:  [0, 0, 0, 1, 0, 1, 1, 0, 1, 1]  (P2 where mask=0, P1 where mask=1)
```

**When to use each:**
- **single_point:** Good when adjacent features are related (e.g., lags)
- **two_point:** Good for moderate mixing
- **uniform:** Best when features are independent, maximum mixing

##### `selection_method` (str)
How parents are chosen for reproduction.

```python
selection_method='tournament'  # Default - best balance
selection_method='roulette'    # Fitness-proportional
selection_method='rank'        # Rank-based (handles large fitness differences)
```

**Tournament selection:**
- Randomly select `tournament_size` individuals
- Best one becomes parent
- Repeat for second parent

**Roulette selection:**
- Each individual gets slice of wheel proportional to fitness
- Spin wheel to select parent
- **Problem:** One very fit individual can dominate

**Rank selection:**
- Sort by fitness, assign ranks 1, 2, 3, ...
- Selection proportional to rank (not raw fitness)
- Better when fitness values have extreme variation

```python
# Example: Fitness values [100, 50, 10, 5, 2]
# Roulette: First individual gets 100/167 = 60% of selections
# Rank:     First individual gets 5/15 = 33% of selections
```

##### `initial_selection_rate` (float, 0.0-1.0)
Probability that each feature is selected in the initial random population.

```python
# Sparse initialization - start with few features
initial_selection_rate=0.2  # ~20% of features selected initially

# Balanced initialization (default)
initial_selection_rate=0.5  # ~50% of features selected

# Dense initialization - start with many features
initial_selection_rate=0.8  # ~80% of features selected
```

**When to adjust:**
- **Lower (0.2-0.3):** When you expect sparse solution, speeds convergence
- **Higher (0.6-0.8):** When most features might be relevant

```python
# For expected sparse model (3-5 features from 100):
initial_selection_rate=0.1  # Start sparse, evolve toward optimum

# For expected dense model (50+ features from 100):
initial_selection_rate=0.7  # Start dense, remove unnecessary
```

---

### Convergence Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `convergence_threshold` | float | 1e-4 | Minimum fitness improvement to continue |
| `convergence_patience` | int | 10 | Generations without improvement before stopping |

---

#### Convergence Parameters: Detailed Explanations

##### `convergence_threshold` (float)
Minimum improvement in best fitness required to consider progress is being made.

```python
# Tight threshold - requires meaningful improvement
convergence_threshold=1e-3  # 0.001 improvement required

# Standard threshold (default)
convergence_threshold=1e-4  # 0.0001 improvement required

# Loose threshold - stops earlier
convergence_threshold=1e-2  # 0.01 improvement required
```

**How it works:**
```
Gen 50: Best RMSE = 0.5001
Gen 51: Best RMSE = 0.5000  → improvement = 0.0001 = 1e-4 ✓ Continue
Gen 52: Best RMSE = 0.4999999 → improvement = 0.000001 < 1e-4 ✗ Count toward patience
```

**Setting guidelines:**
- **1e-3:** Stop when improvement is <0.1% of fitness value
- **1e-4:** Stop when improvement is negligible (default)
- **1e-5:** Continue longer for fine optimization

##### `convergence_patience` (int)
Number of consecutive generations without improvement before stopping.

```python
# Quick stopping - saves time, may miss late improvements
convergence_patience=5   # Stop after 5 stagnant generations

# Standard patience
convergence_patience=10  # Default, good balance

# Patient - allows for late breakthroughs
convergence_patience=20  # Keep trying longer

# Very patient - for noisy fitness landscapes
convergence_patience=50  # Rarely stops early
```

**Visualization:**
```
Generation:  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
Improvement: ✓  ✓  ✗  ✗  ✓  ✗  ✗  ✗  ✗  ✗  ✗  ✗  ✗  ✗  STOP
Patience:    0  0  1  2  0  1  2  3  4  5  6  7  8  9  10=patience
                       ↑                                   ↑
                   (reset)                            (converged)
```

**Combining with generations:**
```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Robust stopping configuration
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    generations=200,            # Max generations
    convergence_threshold=1e-4, # Required improvement
    convergence_patience=15,    # Generations to wait
)
# Stops at whichever comes first: 200 generations OR 15 stagnant generations
```

---

### Adaptive Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `adaptive_mutation` | bool | False | Adjust mutation based on diversity |
| `adaptive_crossover` | bool | False | Adjust crossover based on diversity |
| `maintain_diversity` | bool | False | Use fitness sharing |
| `diversity_threshold` | float | 0.3 | Minimum diversity threshold |
| `fitness_sharing_sigma` | float | 0.5 | Sharing radius for fitness sharing |

---

#### Adaptive Parameters: Detailed Explanations

These parameters enable **self-tuning GA behavior** that adapts to the current state of evolution.

##### `adaptive_mutation` (bool)
Automatically adjusts mutation rate based on population diversity.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    adaptive_mutation=True,  # Enable auto-adjustment
    mutation_rate=0.1,       # Starting rate (adjusted automatically)
)
```

**How it works:**
- **Low diversity (population converging):** Increase mutation rate (up to 3× base rate)
- **High diversity (population exploring):** Decrease mutation rate (down to 0.5× base rate)

```
Diversity: 0.8 (high)  →  mutation_rate adjusted to 0.05 (less exploration needed)
Diversity: 0.2 (low)   →  mutation_rate adjusted to 0.30 (escape local optima)
```

**When to enable:**
- Long-running optimization (100+ generations)
- Complex fitness landscapes with local optima
- When you're unsure about optimal mutation rate

##### `adaptive_crossover` (bool)
Automatically adjusts crossover rate based on fitness improvement.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    adaptive_crossover=True,
    crossover_rate=0.8,  # Starting rate
)
```

**How it works:**
- **Rapid improvement:** Increase crossover (combine successful solutions)
- **Stagnation:** Decrease crossover (rely more on mutation)

##### `maintain_diversity` (bool)
Enables **fitness sharing** to prevent premature convergence to similar solutions.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    maintain_diversity=True,
    diversity_threshold=0.3,
    fitness_sharing_sigma=0.5,
)
```

**How fitness sharing works:**
1. Calculate pairwise distances between all chromosomes (Hamming distance)
2. For similar chromosomes (distance < sigma), share fitness
3. Effect: Encourages niches in the solution space

```
Without fitness sharing:
Population converges to [1,1,0,0,1], [1,1,0,0,1], [1,1,0,0,1], ...  (all same)

With fitness sharing:
Population maintains [1,1,0,0,1], [0,1,1,0,0], [1,0,0,1,1], ...  (diverse niches)
```

##### `diversity_threshold` (float, 0.0-1.0)
Minimum acceptable population diversity. Below this, corrective action is taken.

```python
# Low threshold - allow more convergence
diversity_threshold=0.2

# Standard threshold
diversity_threshold=0.3  # Default

# High threshold - enforce diversity
diversity_threshold=0.5  # Population stays varied
```

**Diversity calculation:** Average pairwise Hamming distance between chromosomes, normalized.

```python
# Example: 3 chromosomes with 5 features
# [1,0,1,0,0], [1,0,1,1,0], [0,1,0,1,0]
# Pairwise distances: 1/5=0.2, 3/5=0.6, 2/5=0.4
# Average diversity = (0.2 + 0.6 + 0.4) / 3 = 0.4
```

##### `fitness_sharing_sigma` (float)
Niche radius for fitness sharing. Chromosomes within this distance share fitness.

```python
# Tight niches - many distinct solutions
fitness_sharing_sigma=0.2

# Standard niches
fitness_sharing_sigma=0.5  # Default

# Wide niches - fewer, broader clusters
fitness_sharing_sigma=0.8
```

**Effect visualization:**
```
Feature space:
┌─────────────────────────┐
│    ○ ○     ●●●          │  Without sharing: all crowd around best (●)
│      ○      ●●          │
│             ●           │
└─────────────────────────┘

┌─────────────────────────┐
│    ●●      ●●           │  With sharing: spread across niches (●)
│    ●●       ●●          │
│    ●●        ●●         │
└─────────────────────────┘
```

**Complete adaptive configuration:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Full adaptive setup for complex problems
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    adaptive_mutation=True,
    adaptive_crossover=True,
    maintain_diversity=True,
    diversity_threshold=0.3,
    fitness_sharing_sigma=0.4,
    population_size=100,  # Larger for diversity
    generations=200
)
```

---

### Cross-Validation Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cv_folds` | int | 5 | Number of CV folds |
| `cv_type` | str | 'timeseries' | 'timeseries', 'blocked', 'kfold' |
| `cv_gap` | int | 0 | Gap for 'blocked' cv_type |

---

#### Cross-Validation Parameters: Detailed Explanations

Cross-validation is used to evaluate each chromosome's fitness. **Choosing the wrong CV type for time series data causes data leakage and overfitting.**

##### `cv_folds` (int)
Number of cross-validation splits.

```python
# Fewer folds - faster, higher variance
cv_folds=3   # Quick experiments, small datasets

# Standard folds
cv_folds=5   # Default, good balance

# More folds - slower, lower variance
cv_folds=10  # Production models, more reliable estimates
```

**Trade-offs:**

| Folds | Speed | Variance | Use When |
|-------|-------|----------|----------|
| 3 | Fast | High | Quick experiments, large datasets |
| 5 | Medium | Medium | Default, most use cases |
| 10 | Slow | Low | Production, need stable estimates |
| LOOCV | Very slow | Lowest | Small datasets (<100 samples) |

##### `cv_type` (str)
**Critical for time series data.** Determines how train/test splits are created.

```python
cv_type='timeseries'  # Default - preserves temporal order
cv_type='blocked'     # Temporal with gap between train/test
cv_type='kfold'       # Random splits (non-temporal only!)
```

**`'timeseries'` (Default - Expanding Window):**
```
Data: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

Fold 1: Train [1-3]        → Test [4-6]
Fold 2: Train [1-6]        → Test [7-9]
Fold 3: Train [1-9]        → Test [10-12]
Fold 4: Train [1-12]       → Test [13-15]
        ↑
        (never train on future data)
```

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Always use for time series
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cv_type='timeseries',
    cv_folds=5
)
```

**`'blocked'` (Rolling Window with Gap):**
```
Data: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
cv_gap=2

Fold 1: Train [1-3]   GAP [4-5]   → Test [6-8]
Fold 2: Train [1-6]   GAP [7-8]   → Test [9-11]
Fold 3: Train [1-9]   GAP [10-11] → Test [12-14]
                      ↑
                      (prevents leakage from autocorrelation)
```

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Use when data has strong autocorrelation
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cv_type='blocked',
    cv_gap=7,  # One week gap for daily data
    cv_folds=5
)
```

**`'kfold'` (Standard K-Fold):**
```
Data: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

Fold 1: Train [3,4,5,6,7,8,9,10] → Test [1,2]
Fold 2: Train [1,2,5,6,7,8,9,10] → Test [3,4]
Fold 3: Train [1,2,3,4,7,8,9,10] → Test [5,6]
        ↑
        (random shuffle - ONLY for non-temporal data)
```

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# ONLY for cross-sectional (non-temporal) data!
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cv_type='kfold',  # ⚠️ Never for time series!
    cv_folds=5
)
```

**⚠️ WARNING:** Using `cv_type='kfold'` on time series data will cause:
- Data leakage (training on future to predict past)
- Overfitting (features selected may exploit temporal patterns incorrectly)
- Poor out-of-sample performance

##### `cv_gap` (int)
Number of samples between training and test sets. **Only used with `cv_type='blocked'`.**

```python
# No gap (default)
cv_gap=0   # Train ends at t, test starts at t+1

# One week gap for daily data
cv_gap=7   # Train ends at t, test starts at t+8

# One month gap for daily data
cv_gap=30  # For slow-moving features

# One quarter gap for weekly data
cv_gap=13  # ~3 months
```

**When to use gaps:**
- **Strong autocorrelation:** Prevents information leakage
- **Feature engineering with lags:** Gap should be ≥ longest lag
- **Forecasting horizon:** Gap matches prediction horizon

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# If you're forecasting 7 days ahead with 7-day lags
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cv_type='blocked',
    cv_gap=7,  # Match your forecast horizon
    cv_folds=5
)
```

---

### Warm Start Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `warm_start` | None/str/ndarray | None | Population seeding strategy |

Options:
- `None`: Random initialization
- `'importance'`: Seed with high-importance features
- `'low_correlation'`: Seed with low inter-correlation features
- `np.ndarray`: Custom binary chromosome array

---

#### Warm Start Parameters: Detailed Explanations

Warm start **seeds the initial population** with informed solutions, speeding convergence.

##### `warm_start=None` (Default - Random Initialization)
Each chromosome is randomly generated based on `initial_selection_rate`.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Pure random start
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    warm_start=None,
    initial_selection_rate=0.5  # ~50% features selected per chromosome
)
```

**Use when:**
- No prior knowledge about good features
- Want unbiased exploration
- First time running GA on this data

##### `warm_start='importance'` (Importance-Based Seeding)
Seeds population with chromosomes biased toward high-importance features.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    warm_start='importance'
)
```

**How it works:**
1. Train model on all features
2. Calculate feature importances (model-dependent)
3. Create seed chromosomes with high-importance features more likely to be selected

**Importance calculation by model type:**
- **Linear models:** Absolute coefficient magnitude (scaled)
- **Tree-based:** Gini importance or split counts
- **Other:** Permutation importance (slower)

```
Features:     [feat1, feat2, feat3, feat4, feat5]
Importances:  [0.40,  0.05,  0.30,  0.20,  0.05]
                ↑             ↑      ↑
              (high)       (medium) (medium)

Seed chromosomes biased:
[1, 0, 1, 1, 0]  ← feat1, feat3, feat4 more likely
[1, 0, 1, 0, 0]
[1, 1, 1, 1, 0]
```

**Use when:**
- Have prior belief that important features are good candidates
- Want faster convergence
- Many features (100+) - narrows search space

##### `warm_start='low_correlation'` (Correlation-Based Seeding)
Seeds with features having low inter-correlation (reducing redundancy).

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    warm_start='low_correlation'
)
```

**How it works:**
1. Calculate correlation matrix among features
2. Identify clusters of highly correlated features
3. Seed chromosomes selecting one feature per cluster

```
Correlation clusters:
  Cluster 1: [feat1, feat2, feat3] (r > 0.8)
  Cluster 2: [feat4, feat5] (r > 0.8)
  Cluster 3: [feat6] (independent)

Seed chromosome: [1, 0, 0, 1, 0, 1]
                  ↑        ↑     ↑
                 (one from each cluster)
```

**Use when:**
- Features are highly correlated (e.g., sensor data)
- VIF constraint will be applied
- Want to avoid redundant features from the start

##### `warm_start=np.ndarray` (Custom Seeds)
Provide explicit chromosomes to seed the population.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
import numpy as np

# Custom seed chromosomes
custom_seeds = np.array([
    [1, 1, 0, 0, 1, 0, 0, 0, 1, 0],  # Domain expert suggestion 1
    [1, 0, 1, 0, 0, 1, 0, 0, 1, 0],  # Domain expert suggestion 2
    [0, 1, 0, 1, 1, 0, 1, 0, 0, 0],  # Previous best from another run
])

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    warm_start=custom_seeds
)
```

**Important:**
- Array shape: `(n_seeds, n_features)`
- Values: 0 or 1 (binary)
- Remaining population filled randomly

**Use when:**
- Have domain expert recommendations
- Continuing from previous GA run
- Known good starting points

**Combining warm start strategies:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Use importance-based seeding with constraints
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    warm_start='importance',      # Start with important features
    constraints={
        'vif': {'max': 5.0}       # But still enforce VIF constraint
    },
    population_size=50
)
```

---

### Constraint Relaxation

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `relax_constraints_after` | int | None | Generation to start relaxing |
| `relaxation_rate` | float | 0.05 | Rate of relaxation per generation |

---

#### Constraint Relaxation: Detailed Explanations

When constraints are too strict, the GA may find no feasible solutions. Constraint relaxation **gradually loosens constraints** over generations.

##### `relax_constraints_after` (int or None)
Generation number after which constraints begin to relax.

```python
# Start relaxing at generation 50
relax_constraints_after=50

# Start relaxing at generation 100
relax_constraints_after=100

# Never relax (default)
relax_constraints_after=None
```

**Why relax constraints?**
1. Strict constraints may have no feasible solutions initially
2. As GA explores, relaxation opens new solution areas
3. Allows finding "close to feasible" solutions

##### `relaxation_rate` (float)
How much to relax constraints per generation after `relax_constraints_after`.

```python
# Slow relaxation
relaxation_rate=0.01  # 1% per generation

# Standard relaxation
relaxation_rate=0.05  # 5% per generation (default)

# Fast relaxation
relaxation_rate=0.10  # 10% per generation
```

**Relaxation formula:**
```
relaxed_threshold = original_threshold × (1 + relaxation_rate × (generation - relax_constraints_after))
```

**Example: p-value constraint relaxation**
```python
# Original constraint: p_value max 0.01 (very strict)
constraints={'p_value': {'max': 0.01}}
relax_constraints_after=50
relaxation_rate=0.05

# At generation 50: threshold = 0.01 × (1 + 0.05 × 0) = 0.01
# At generation 60: threshold = 0.01 × (1 + 0.05 × 10) = 0.015
# At generation 70: threshold = 0.01 × (1 + 0.05 × 20) = 0.02
# At generation 100: threshold = 0.01 × (1 + 0.05 × 50) = 0.035
```

**Visualization:**
```
Constraint threshold
        ↑
  0.05 ─┤                        ←─ relaxed constraint
  0.03 ─┤              ╱╱╱╱╱╱╱╱╱╱
  0.02 ─┤         ╱╱╱╱╱
  0.01 ─┼────────┘                ←─ original constraint
        └──────────────────────────→ Generation
        0        50              150
                 ↑
          relax_constraints_after
```

**Complete relaxation example:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    constraints={
        'p_value': {'max': 0.01, 'method': 'bonferroni'},  # Very strict
        'vif': {'max': 3.0, 'exclude_if_exceeded': True}   # Very strict
    },
    relax_constraints_after=50,   # Start relaxing after gen 50
    relaxation_rate=0.05,         # 5% per generation
    generations=200,
    verbose=True  # See relaxation in action
)
```

---

### Ensemble Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_ensemble` | int | 1 | Number of GA runs (>1 enables ensemble) |
| `ensemble_strategy` | str | 'voting' | 'voting', 'frequency', 'union', 'intersection' |
| `ensemble_threshold` | float | 0.5 | Threshold for voting/frequency |

---

#### Ensemble Parameters: Detailed Explanations

Ensemble mode runs **multiple independent GA instances** and combines results for robust feature selection.

##### `n_ensemble` (int)
Number of independent GA runs with different random seeds.

```python
# Single run (default) - fast but may be unstable
n_ensemble=1

# Small ensemble - quick validation
n_ensemble=3

# Standard ensemble - good stability
n_ensemble=5

# Large ensemble - high confidence
n_ensemble=10
```

**Why use ensemble?**
- GAs are stochastic - different runs may find different solutions
- Ensemble identifies **consistently selected** features
- Reduces risk of selecting features due to random chance

```
Run 1: selected = [feat1, feat2, feat5, feat7]
Run 2: selected = [feat1, feat3, feat5, feat8]
Run 3: selected = [feat1, feat2, feat5, feat6]
Run 4: selected = [feat1, feat4, feat5, feat7]
Run 5: selected = [feat1, feat2, feat5, feat9]
                    ↑             ↑
               (5/5 runs)    (5/5 runs)

Voting with threshold=0.6 (3+ of 5):
Final = [feat1, feat2, feat5, feat7]  (appeared in 3+ runs)
```

##### `ensemble_strategy` (str)
How to combine results from multiple runs.

**`'voting'` / `'frequency'` (same behavior):**
Select features appearing in ≥ `ensemble_threshold` proportion of runs.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Moderate agreement required (60%)
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_ensemble=5,
    ensemble_strategy='voting',
    ensemble_threshold=0.6  # Must appear in 3+ of 5 runs
)
```

**`'union'`:**
Select features appearing in **any** run (most inclusive).

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Select features from any run
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_ensemble=5,
    ensemble_strategy='union'
)
# If runs selected {a,b,c}, {b,c,d}, {c,d,e}
# Union = {a, b, c, d, e}
```

**`'intersection'`:**
Select features appearing in **all** runs (most conservative).

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Only features selected by ALL runs
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_ensemble=5,
    ensemble_strategy='intersection'
)
# If runs selected {a,b,c}, {b,c,d}, {c,d,e}
# Intersection = {c}  (only c in all 3)
```

**Strategy comparison:**

| Strategy | Inclusiveness | Risk | Use When |
|----------|--------------|------|----------|
| `intersection` | Very low | Missing important features | Need high confidence |
| `voting` (high threshold) | Low | Missing some features | Production models |
| `voting` (medium threshold) | Medium | Balanced | Default choice |
| `voting` (low threshold) | High | Including spurious features | Exploration |
| `union` | Very high | Many spurious features | Don't want to miss anything |

##### `ensemble_threshold` (float, 0.0-1.0)
Required proportion of runs for a feature to be selected. **Only used with `'voting'`/`'frequency'`.**

```python
# Conservative: 80% agreement
ensemble_threshold=0.8  # Feature must appear in 4+ of 5 runs

# Standard: 60% agreement
ensemble_threshold=0.6  # Feature must appear in 3+ of 5 runs

# Liberal: 40% agreement
ensemble_threshold=0.4  # Feature must appear in 2+ of 5 runs
```

**Threshold selection guide:**

```python title="Illustrative: syntax. invalid syntax. Maybe you meant '==' or ':=' instead of '='?"
# For high-stakes decisions (financial, medical)
n_ensemble=10, ensemble_threshold=0.8  # Very conservative

# For standard production models
n_ensemble=5, ensemble_threshold=0.6   # Balanced

# For exploratory analysis
n_ensemble=3, ensemble_threshold=0.5   # More inclusive
```

**Complete ensemble configuration:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    n_ensemble=5,                # Run 5 independent GAs
    ensemble_strategy='voting',
    ensemble_threshold=0.6,       # 3+ of 5 must agree
    population_size=50,
    generations=100,
    random_state=42,             # Base seed (each run uses seed + run_idx)
    verbose=True
)
```

---

### NSGA-II Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `use_nsga2` | bool | False | Enable multi-objective optimization |
| `nsga2_objectives` | list | ['performance', 'sparsity'] | Objectives to optimize |
| `nsga2_selection_method` | str | 'knee_point' | Pareto front selection method |
| `nsga2_selection_index` | int | 0 | Index for 'index' selection method |

---

#### NSGA-II Parameters: Detailed Explanations

NSGA-II (Non-dominated Sorting Genetic Algorithm II) optimizes **multiple objectives simultaneously**, returning a Pareto front of non-dominated solutions.

##### `use_nsga2` (bool)
Enable multi-objective optimization mode.

```python
# Single-objective GA (default)
use_nsga2=False

# Multi-objective NSGA-II
use_nsga2=True
```

**When to use NSGA-II:**
- Need to balance competing objectives (e.g., accuracy vs. simplicity)
- Want to explore trade-offs between objectives
- No clear single objective

**Requirements:**
- `population_size` must be **even**
- Cannot use with `n_ensemble > 1`

##### `nsga2_objectives` (list)
Which objectives to optimize. Must have at least 2 objectives.

```python
# Performance vs Sparsity (default)
nsga2_objectives=['performance', 'sparsity']

# Performance vs Cost
nsga2_objectives=['performance', 'cost']

# All three objectives
nsga2_objectives=['performance', 'sparsity', 'cost']
```

**Objective definitions:**

| Objective | What it measures | Direction | Notes |
|-----------|-----------------|-----------|-------|
| `'performance'` | Model metric (RMSE, R², etc.) | Depends on `maximize` | Primary objective |
| `'sparsity'` | Number of features | Minimize (fewer = better) | Simpler models |
| `'cost'` | Sum of `feature_costs` | Minimize (cheaper = better) | Requires `feature_costs` |

**Pareto dominance:**
Solution A dominates B if A is ≥ B in all objectives and > B in at least one.

```
Example: 2 objectives (minimize both)
Solution A: [RMSE=0.5, Features=10]
Solution B: [RMSE=0.6, Features=8]
Solution C: [RMSE=0.5, Features=12]

A dominates C (same RMSE, fewer features)
A does NOT dominate B (better RMSE, but more features)
B does NOT dominate A (fewer features, but worse RMSE)

→ A and B are both on the Pareto front (non-dominated)
```

**Pareto front visualization:**
```
RMSE ↑
0.7  ├─●──────────────────  (many features, poor RMSE)
0.6  ├───●──────●─────────  (trade-offs)
0.5  ├─────●──────●───────  (Pareto front)
0.4  ├───────●──────●─────
0.3  ├─────────●──────────  (few features, good RMSE)
     └────────────────────→ Features
     5    10    15    20    25
```

##### `nsga2_selection_method` (str)
How to choose one solution from the Pareto front.

**`'knee_point'` (default):**
Select solution at the "knee" of the Pareto front - maximum perpendicular distance from the line connecting extreme points. **Best trade-off between objectives.**

```python
nsga2_selection_method='knee_point'
```

**`'min_features'`:**
Select solution with fewest features (maximum sparsity).

```python
nsga2_selection_method='min_features'
# Use when interpretability is paramount
```

**`'best_performance'`:**
Select solution with best model performance (lowest RMSE, highest R², etc.).

```python
nsga2_selection_method='best_performance'
# Use when accuracy is paramount, regardless of complexity
```

**`'index'`:**
Select solution by its position on the Pareto front (sorted by first objective).

```python
nsga2_selection_method='index'
nsga2_selection_index=3  # Select 4th solution (0-indexed)
# Use when you want a specific trade-off point
```

**Selection method comparison:**

```
Pareto Front (RMSE vs Features):

            RMSE
         ↑
    0.8  ├─●0                    ← 'min_features' (fewest features)
    0.7  ├───●1
    0.6  ├─────●2  ← 'knee_point' (best trade-off)
    0.5  ├───────●3
    0.4  ├─────────●4            ← 'best_performance' (best RMSE)
         └────────────────→ Features
          5   10  15  20  25
```

##### `nsga2_selection_index` (int)
Index of solution to select when using `nsga2_selection_method='index'`.

```python
# Select first solution (extreme in first objective)
nsga2_selection_index=0

# Select middle solution
nsga2_selection_index=5

# Select last solution (extreme in last objective)
nsga2_selection_index=-1  # Negative indexing not supported, use explicit index
```

**Complete NSGA-II configuration:**
```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Define feature costs for 3-objective optimization
feature_costs = {
    'cheap_sensor': 10,
    'moderate_sensor': 100,
    'expensive_sensor': 1000
}

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    maximize=False,
    use_nsga2=True,
    nsga2_objectives=['performance', 'sparsity', 'cost'],
    nsga2_selection_method='knee_point',
    feature_costs=feature_costs,
    population_size=100,  # Must be even for NSGA-II
    generations=150,
    random_state=42
)
```

---

### Utility Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_jobs` | int | 1 | Parallel jobs (-1 = all cores) |
| `cache_fitness` | bool | True | Cache duplicate chromosome evaluations |
| `nan_handling` | str | 'error' | 'error', 'drop', 'impute' |
| `random_state` | int | None | Random seed for reproducibility |
| `verbose` | bool | False | Print progress |
| `skip` | bool | False | Skip this step |
| `id` | str | None | Unique step identifier |

---

#### Utility Parameters: Detailed Explanations

##### `n_jobs` (int)
Number of parallel workers for fitness evaluations.

```python
# Sequential execution (default)
n_jobs=1

# Use all CPU cores
n_jobs=-1

# Use all cores minus 1 (leave one for system)
n_jobs=-2

# Specific number of cores
n_jobs=4
```

**Speedup guide:**

| Scenario | n_jobs | Expected Speedup |
|----------|--------|------------------|
| Quick experiments | 1 | Baseline |
| Development | -2 | 3-5× |
| Production | -1 | 4-8× |
| Shared server | 2-4 | 2-3× |

**Memory consideration:** Each worker needs memory for data + model. With 8 cores and 1GB data, need ~8GB RAM.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# For large datasets, limit workers
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_jobs=4  # Limit to prevent memory issues
)
```

##### `cache_fitness` (bool)
Cache fitness evaluations for duplicate chromosomes.

```python
# Enable caching (default) - strongly recommended
cache_fitness=True

# Disable caching
cache_fitness=False  # Only if memory-constrained
```

**Why caching helps:**
- Identical chromosomes can appear from crossover/mutation
- Elitism preserves chromosomes across generations
- Cache hit = instant lookup instead of model fitting

**Cache hit rates:**
- Early generations: 5-10% hits
- Late generations (converged): 50-80% hits
- Overall: 20-40% speedup typical

##### `nan_handling` (str)
How to handle NaN values during fitness evaluation.

```python
# Raise error on NaN (default - safest)
nan_handling='error'

# Drop rows with NaN
nan_handling='drop'

# Impute NaN with column mean
nan_handling='impute'
```

**When to use each:**

| Option | When to Use |
|--------|-------------|
| `'error'` | Default - detect data quality issues early |
| `'drop'` | Few NaNs, acceptable to lose some data |
| `'impute'` | Many NaNs, imputation appropriate for your domain |

**Recommendation:** Address NaN in preprocessing (before GA step) rather than during GA.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Better: Handle NaN in recipe before GA
rec = (
    recipe(data, "y ~ .")
    .step_impute_median(all_numeric_predictors())  # Handle NaN first
    .step_select_genetic_algorithm(...)
)
```

##### `random_state` (int or None)
Random seed for reproducibility.

```python
# Reproducible results
random_state=42

# Different each run
random_state=None
```

**Important for:**
- Reproducible research
- Debugging (same result each run)
- Comparing configurations

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Production setup with reproducibility
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    random_state=42,
    verbose=True  # Log progress for debugging
)
```

##### `verbose` (bool)
Print progress during optimization.

```python
# Silent mode (default)
verbose=False

# Print progress
verbose=True
```

**Verbose output includes:**
- Generation number
- Best fitness
- Population diversity
- Convergence status
- Constraint violations

```
# Example verbose output:
Gen 001: Best=0.5234, Diversity=0.72, Constraints: OK
Gen 002: Best=0.5189, Diversity=0.68, Constraints: OK
Gen 010: Best=0.4892, Diversity=0.45, Constraints: VIF exceeded (2 features)
Gen 050: Best=0.4756, Diversity=0.23, Constraints: OK
Gen 051: Converged (patience reached)
```

##### `skip` (bool)
Skip this step entirely (pass data through unchanged).

```python
# Normal execution
skip=False

# Skip step
skip=True  # Useful for A/B testing, debugging
```

**Use case:** Comparing pipelines with/without GA selection.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# With GA selection
rec_with_ga = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y', model=linear_reg(), skip=False
)

# Without GA selection (for comparison)
rec_without_ga = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y', model=linear_reg(), skip=True
)
```

##### `id` (str or None)
Unique identifier for this step.

```python
# Auto-generated ID
id=None

# Custom ID
id='ga_feature_selection'
```

**Use case:** Referencing step in multi-step recipes.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_select_genetic_algorithm(
        outcome='y', model=linear_reg(), id='ga_select'
    )
)

# Access step by ID
ga_step = rec.find_step('ga_select')
```

---

## Statistical Constraints Deep Dive

### P-Value Constraint

Ensures selected features have statistically significant coefficients.

```python
constraints={
    'p_value': {
        'max': 0.05,           # Maximum p-value threshold
        'method': 'bonferroni' # Multiple testing correction
    }
}
```

**Methods:**
- `'none'`: No correction
- `'bonferroni'`: Conservative family-wise error rate control
- `'fdr_bh'`: Benjamini-Hochberg false discovery rate control

### VIF Constraint

Controls multicollinearity among selected features.

```python
constraints={
    'vif': {
        'max': 5.0,                    # Maximum VIF threshold
        'exclude_if_exceeded': True    # Penalize or exclude
    }
}
```

**Guidelines:**
- VIF < 5: Generally acceptable
- VIF 5-10: Moderate concern
- VIF > 10: High multicollinearity

### Coefficient Stability

Ensures coefficients are stable across cross-validation folds.

```python
constraints={
    'coef_stability': {
        'min': 0.7,           # Minimum stability score
        'method': 'correlation',  # Stability method
        'cv_folds': 5         # Folds for stability check
    }
}
```

**Methods:**
- `'correlation'`: Pearson correlation of coefficients across folds
- `'cv'`: Coefficient of variation (CV) across folds

### Effect Size

Requires features to have meaningful effect sizes.

```python
constraints={
    'effect_size': {
        'min': 0.1,            # Minimum effect size
        'method': 'cohens_f2'  # Effect size measure
    }
}
```

### Outcome Correlation

Requires minimum correlation with the outcome.

```python
constraints={
    'outcome_correlation': {
        'min': 0.1,           # Minimum correlation
        'method': 'pearson'   # 'pearson', 'spearman', 'kendall'
    }
}
```

### Combining Constraints

```python
constraints={
    'p_value': {'max': 0.05, 'method': 'fdr_bh'},
    'vif': {'max': 5.0, 'exclude_if_exceeded': True},
    'coef_stability': {'min': 0.7, 'method': 'correlation'},
    'effect_size': {'min': 0.02, 'method': 'cohens_f2'},
    'outcome_correlation': {'min': 0.1, 'method': 'spearman'}
}
```

---

## Advanced Constraint Categories

The constraint system supports many additional constraints beyond the basic statistical ones. All constraints support `exclude_if_exceeded: True` for hard constraint enforcement (applies a very heavy penalty that effectively excludes the feature set).

### Time Series Constraints

These constraints are specifically designed for time series and forecasting applications.

#### Monotonicity

Enforce expected direction (positive/negative correlation) for features with the outcome.

```python
constraints={
    'monotonicity': {
        'direction': {
            'price': 'positive',      # Price should increase with outcome
            'discount': 'negative',   # Discount should decrease with outcome
            'quantity': 'any'         # No constraint (default)
        },
        'min_correlation': 0.1,       # Min Spearman correlation magnitude (default: 0.1)
        'exclude_if_exceeded': False  # Optional: hard constraint
    }
}
```

**Key parameters:**
- `direction`: Dict mapping feature names to expected direction (`'positive'`, `'negative'`, or `'any'`)
- `min_correlation`: Minimum absolute Spearman correlation to consider monotonic
- `exclude_if_exceeded`: If True, apply heavy penalty for any violation

#### Max Lag Depth

Limit how far back lagged features can look to prevent using stale information.

```python
constraints={
    'max_lag_depth': {
        'max_lag': 7,                              # Maximum allowed lag (default: 10)
        'pattern': r'_lag_?(\d+)',                 # Regex to extract lag value
        'exclude_if_exceeded': False               # Optional: hard constraint
    }
}

# Multiple naming conventions:
constraints={
    'max_lag_depth': {
        'max_lag': 14,
        'patterns': [                              # Try multiple patterns
            r'_lag_?(\d+)',                        # Matches: price_lag_5, price_lag5
            r'_t-?(\d+)',                          # Matches: price_t-5, price_t5
            r'_L(\d+)'                             # Matches: price_L5
        ]
    }
}
```

**Key parameters:**
- `max_lag`: Maximum allowed lag depth
- `pattern`: Single regex pattern to extract lag value from feature name
- `patterns`: List of regex patterns to try (alternative to `pattern`)
- `exclude_if_exceeded`: If True, apply heavy penalty for excessive lags

#### Stationarity

Require features to be stationary based on statistical tests (ADF/KPSS).

```python
constraints={
    'stationarity': {
        'method': 'adf',           # 'adf', 'kpss', or 'both' (default: 'adf')
        'significance': 0.05,       # Significance level (default: 0.05)
        'max_lags': None,           # Max lags for ADF test (None = auto)
        'exclude_if_exceeded': False
    }
}

# Strict: both tests must agree
constraints={
    'stationarity': {
        'method': 'both',           # Both ADF and KPSS must indicate stationarity
        'significance': 0.05,
        'exclude_if_exceeded': True  # Hard constraint
    }
}
```

**Key parameters:**
- `method`: Test method - `'adf'` (null: non-stationary), `'kpss'` (null: stationary), or `'both'`
- `significance`: Significance level for hypothesis tests
- `max_lags`: Maximum lags for ADF test (None for automatic selection)
- Note: Series with <20 observations are skipped

#### Forecast Horizon Alignment

Ensure features are available at prediction time based on publication delays.

```python
constraints={
    'forecast_horizon_alignment': {
        'horizon': 7,                         # 7-day ahead forecast
        'availability_map': {
            'gdp': 30,                        # GDP released 30 days after quarter end
            'earnings': 45,                   # Earnings reports delayed 45 days
            'daily_sales': 1,                 # Available next day
            'weather_forecast': 0             # Available immediately
        },
        'default_delay': 0                    # Default delay for unmapped features
    }
}
```

**Key parameters:**
- `horizon`: Forecast horizon (how many periods ahead you're predicting)
- `availability_map`: Dict mapping feature names to publication delays
- `default_delay`: Default delay for features not in the map (default: 0)
- Note: Heavy penalty - this is critical for production forecasting

---

### Information-Theoretic Constraints

These constraints use information theory to assess feature quality and redundancy.

#### Min Mutual Information

Require minimum mutual information between features and the outcome.

```python
constraints={
    'min_mutual_information': {
        'min': 0.05,                # Minimum MI score (default: 0.01)
        'n_neighbors': 5,           # KNN neighbors for MI estimation (default: 3)
        'discrete_outcome': False   # True if outcome is categorical (default: False)
    }
}
```

**Key parameters:**
- `min`: Minimum required MI score (higher = stronger dependency with outcome)
- `n_neighbors`: Number of neighbors for sklearn's MI estimation
- `discrete_outcome`: If True, uses `mutual_info_classif`; else `mutual_info_regression`

#### Max Feature Entropy

Penalize high-entropy (noisy/random) features.

```python
constraints={
    'max_feature_entropy': {
        'max': 0.9,                 # Max normalized entropy (default: 0.95)
        'bins': 20,                 # Bins for discretization (default: 20)
        'method': 'normalized'      # 'normalized' (0-1) or 'raw' (bits)
    }
}
```

**Key parameters:**
- `max`: Maximum allowed normalized entropy (0-1 scale, 1 = uniform distribution)
- `bins`: Number of bins for discretizing continuous features
- `method`: `'normalized'` divides by max entropy; `'raw'` returns bits

#### Conditional Independence

Penalize features that are redundant given the outcome (high partial correlation).

```python
constraints={
    'conditional_independence': {
        'threshold': 0.6,           # Max partial correlation (default: 0.7)
        'method': 'residual',       # 'partial_correlation' or 'residual'
        'max_pairs': 50             # Max pairs to check (default: 100)
    }
}
```

**Key parameters:**
- `threshold`: Maximum allowed partial correlation between feature pairs
- `method`: Method for computing conditional dependence
- `max_pairs`: Limit on number of feature pairs to check (for performance)

---

### Feature Group Constraints

These constraints enforce structural requirements on feature selection.

#### Feature Groups

Require or limit features from specific groups.

```python
constraints={
    'feature_groups': {
        'groups': {
            'financial': ['revenue', 'profit', 'margins'],
            'demographic': ['age', 'income', 'education'],
            'behavioral': ['visits', 'clicks', 'time_on_site']
        },
        'min_per_group': {
            'financial': 1,         # At least 1 financial feature
            'demographic': 2        # At least 2 demographic features
        },
        'max_per_group': 3          # Global max or dict per group
    }
}

# Per-group maximums:
constraints={
    'feature_groups': {
        'groups': {...},
        'max_per_group': {
            'financial': 2,
            'demographic': 3
        }
    }
}
```

**Key parameters:**
- `groups`: Dict mapping group names to lists of feature names
- `min_per_group`: Minimum features per group (int for global, dict for per-group)
- `max_per_group`: Maximum features per group (int for global, dict for per-group)

#### Mutual Exclusion

Prevent mutually exclusive features from being selected together.

```python
constraints={
    'mutual_exclusion': {
        'pairs': [
            ('log_price', 'price'),              # Can't use both
            ('raw_score', 'normalized_score'),   # Can't use both
            ('v1', 'v2', 'v3')                   # Only one of these three
        ]
    }
}
```

**Key parameters:**
- `pairs`: List of tuples/lists of mutually exclusive features (only one per group can be selected)

#### Conditional Inclusion

If feature A is selected, feature B must also be selected.

```python
constraints={
    'conditional_inclusion': {
        'rules': {
            'interaction_ab': ['feature_a', 'feature_b'],  # If interaction, need components
            'ratio_xy': ['x', 'y']                         # If ratio, need numerator/denominator
        }
    }
}

# Alternative tuple format:
constraints={
    'conditional_inclusion': {
        'rules': [
            ('interaction_ab', 'feature_a'),  # If interaction_ab then feature_a
            ('interaction_ab', 'feature_b')   # If interaction_ab then feature_b
        ]
    }
}
```

**Key parameters:**
- `rules`: Dict mapping antecedent to list of required consequents, or list of (antecedent, consequent) tuples

#### Redundancy

Penalize highly correlated feature pairs.

```python
constraints={
    'redundancy': {
        'max_correlation': 0.85,    # Max pairwise correlation (default: 0.9)
        'method': 'pearson'         # 'pearson', 'spearman', or 'kendall'
    }
}
```

**Key parameters:**
- `max_correlation`: Maximum allowed absolute correlation between any feature pair
- `method`: Correlation method

#### Bootstrap Stability

Require features to be consistently significant across bootstrap samples.

```python
constraints={
    'bootstrap_stability': {
        'min_selection_rate': 0.7,  # Feature must be significant 70% of time
        'n_bootstrap': 20,          # Number of bootstrap samples (default: 20)
        'sample_fraction': 0.8      # Fraction of data per bootstrap (default: 0.8)
    }
}
```

**Key parameters:**
- `min_selection_rate`: Minimum rate a feature should be significant (p < 0.05) across bootstraps
- `n_bootstrap`: Number of bootstrap iterations
- `sample_fraction`: Fraction of data to sample in each bootstrap
- Note: Computationally expensive; use sparingly or with small `n_bootstrap`

---

### Interpretability Constraints

These constraints help ensure models are interpretable and follow domain conventions.

#### Feature Name Patterns

Include or exclude features based on regex patterns in their names.

```python
constraints={
    'feature_name_patterns': {
        'exclude': [
            r'_raw$',               # Don't use features ending in _raw
            r'^temp_',              # Don't use temporary features
            r'^debug_'              # Don't use debug features
        ],
        'include': [
            r'^clean_',             # Must match at least one include pattern
            r'^processed_'
        ],
        'require_all': False        # If True, must match ALL include patterns
    }
}

# Strict: require ALL include patterns:
constraints={
    'feature_name_patterns': {
        'include': [r'^(?!temp_)', r'^(?!debug_)'],  # Not temp_ AND not debug_
        'require_all': True
    }
}
```

**Key parameters:**
- `exclude`: List of regex patterns that features must NOT match
- `include`: List of regex patterns (feature must match at least one, or all if `require_all=True`)
- `require_all`: If True, feature must match ALL include patterns (default: False)

#### Coefficient Magnitude Bounds

Enforce coefficient bounds and sign constraints.

```python
constraints={
    'coefficient_magnitude_bounds': {
        'bounds': {
            'price': (0, 10),           # Price coefficient must be in [0, 10]
            'quantity': (-5, 5)         # Quantity coefficient in [-5, 5]
        },
        'global_min': -100,             # Global minimum for all coefficients
        'global_max': 100,              # Global maximum for all coefficients
        'check_sign': {
            'price': 'positive',        # Price must have positive coefficient
            'discount': 'negative'      # Discount must have negative coefficient
        }
    }
}
```

**Key parameters:**
- `bounds`: Dict mapping feature names to (min, max) coefficient bounds
- `global_min`: Global minimum coefficient value (optional)
- `global_max`: Global maximum coefficient value (optional)
- `check_sign`: Dict mapping feature names to expected sign (`'positive'` or `'negative'`)

---

### Robustness Constraints

These constraints ensure features produce stable, reliable predictions.

#### Outlier Influence

Penalize features sensitive to outliers.

```python
constraints={
    'outlier_influence': {
        'method': 'cooks',              # 'cooks' or 'coefficient_change'
        'threshold': 0.5,               # Max Cook's D (default: 0.5 for cooks)
        'outlier_fraction': 0.05        # Top 5% as outliers (default: 0.05)
    }
}

# Coefficient change method:
constraints={
    'outlier_influence': {
        'method': 'coefficient_change',
        'threshold': 0.2,               # Max 20% coefficient change when outliers removed
        'outlier_fraction': 0.05
    }
}
```

**Key parameters:**
- `method`: `'cooks'` (Cook's distance) or `'coefficient_change'` (coefficient stability)
- `threshold`: Maximum allowed influence measure
- `outlier_fraction`: Fraction of observations treated as potential outliers

#### Distribution Shift Sensitivity

Penalize features whose distributions change over time.

```python
constraints={
    'distribution_shift_sensitivity': {
        'n_windows': 4,                 # Split data into 4 time windows
        'max_drift': 0.3,               # Max KS statistic (default: 0.3)
        'method': 'ks'                  # 'ks' (Kolmogorov-Smirnov) or 'psi' (PSI)
    }
}
```

**Key parameters:**
- `n_windows`: Number of time windows to split data into
- `max_drift`: Maximum allowed drift statistic (KS statistic or PSI)
- `method`: `'ks'` for Kolmogorov-Smirnov test or `'psi'` for Population Stability Index

#### Variance Stability

Penalize features with unstable variance across time.

```python
constraints={
    'variance_stability': {
        'n_windows': 4,                 # Split data into 4 time windows
        'max_cv': 0.5                   # Max CV of variances across windows
    }
}
```

**Key parameters:**
- `n_windows`: Number of time windows to compute variance in
- `max_cv`: Maximum coefficient of variation of window variances

#### Scale Sensitivity

Penalize features whose coefficients are sensitive to input scaling.

```python
constraints={
    'scale_sensitivity': {
        'test_scales': [0.1, 10.0],     # Scale factors to test
        'max_change': 0.1               # Max 10% relative change (default: 0.1)
    }
}
```

**Key parameters:**
- `test_scales`: List of scale factors to test (e.g., [0.1, 10.0] tests 10x smaller and larger)
- `max_change`: Maximum allowed relative change in coefficients when features are scaled
- Note: For linear models, scaling feature by k should scale coefficient by 1/k

---

### Causal/Fairness Constraints

These constraints help build models that respect causal relationships and fairness requirements.

#### Causal Ordering

Enforce DAG-based causal relationships between features.

```python
constraints={
    'causal_ordering': {
        'dag': {
            'income': ['spending', 'savings'],   # income causes spending and savings
            'education': ['income']              # education causes income
        },
        'forbidden_pairs': [
            ('raw_score', 'normalized_score'),   # Can't use both representations
            ('actual', 'predicted')
        ],
        'require_ancestors': False               # If True, selecting node requires ancestors
    }
}

# Strict: require ancestors when selecting descendants:
constraints={
    'causal_ordering': {
        'dag': {'income': ['spending']},
        'require_ancestors': True               # If 'spending' selected, 'income' required
    }
}
```

**Key parameters:**
- `dag`: Adjacency list representing causal graph {parent: [children]}
- `forbidden_pairs`: List of feature pairs that cannot be selected together
- `require_ancestors`: If True, selecting a descendant requires its ancestors

#### Protected Attributes

Prevent use of protected/sensitive attributes for fair ML.

```python
constraints={
    'protected_attributes': {
        'forbidden': ['race', 'gender', 'age', 'religion'],  # Completely forbidden
        'proxy_patterns': [
            r'zip_?code',                    # Potential proxy for race/income
            r'postal',
            r'neighborhood',
            r'school_district'
        ],
        'restricted': {
            'race': 0.3,                     # Features with >0.3 correlation penalized
            'gender': 0.3
        }
    }
}
```

**Key parameters:**
- `forbidden`: List of feature names that are completely forbidden (heavy penalty)
- `proxy_patterns`: Regex patterns to detect potential proxies for protected attributes
- `restricted`: Dict mapping protected attributes to max allowed correlation with selected features

---

### Constraint Relaxation

When constraints are too strict, enable relaxation:

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    constraints={
        'p_value': {'max': 0.01, 'method': 'bonferroni'}  # Strict
    },
    relax_constraints_after=50,  # Start relaxing at generation 50
    relaxation_rate=0.05,        # Relax 5% per generation
    generations=200
)
```

---

## NSGA-II Multi-Objective Optimization

### Overview

NSGA-II (Non-dominated Sorting Genetic Algorithm II) optimizes multiple objectives simultaneously, returning a Pareto front of non-dominated solutions.

### Available Objectives

| Objective | Description | Direction |
|-----------|-------------|-----------|
| `'performance'` | Model performance metric | Minimize (or maximize based on metric) |
| `'sparsity'` | Number of features | Minimize (fewer is better) |
| `'cost'` | Total feature cost | Minimize (requires feature_costs) |

### Basic NSGA-II Usage

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    use_nsga2=True,
    nsga2_objectives=['performance', 'sparsity'],
    population_size=100,  # Must be even
    generations=200
)
```

### Three-Objective Optimization

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Define feature costs
feature_costs = {
    'expensive_sensor': 100.0,
    'cheap_measurement': 1.0,
    'moderate_feature': 10.0
}

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    use_nsga2=True,
    nsga2_objectives=['performance', 'sparsity', 'cost'],
    feature_costs=feature_costs,
    nsga2_selection_method='knee_point',
    population_size=100,
    generations=150
)
```

### Pareto Front Selection Methods

| Method | Description |
|--------|-------------|
| `'knee_point'` | Best trade-off point (maximum perpendicular distance from extreme line) |
| `'min_features'` | Solution with fewest features |
| `'best_performance'` | Solution with best model performance |
| `'index'` | Select by index (use nsga2_selection_index) |

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Select solution with fewest features
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    use_nsga2=True,
    nsga2_selection_method='min_features'
)

# Select specific solution by index
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    use_nsga2=True,
    nsga2_selection_method='index',
    nsga2_selection_index=5  # 6th solution on Pareto front
)
```

### Accessing Pareto Front Results

```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
prepared = rec.prep(data)

# Get all Pareto front solutions
pareto_chromosomes = prepared.steps[0]._pareto_front  # Binary arrays
pareto_objectives = prepared.steps[0]._pareto_objectives  # Objective values

# Visualize
fig = prepared.steps[0].plot_pareto_front(
    show_knee=True,
    objective_labels=['RMSE', 'Num Features', 'Cost']
)
```

### NSGA-II Limitations

- Population size must be even
- Incompatible with ensemble mode (n_ensemble > 1)
- Requires at least 2 objectives
- More computationally expensive than single-objective GA
- Performance degrades with 4+ objectives (use NSGA-III instead)

---

## NSGA-III Many-Objective Optimization

### Overview

NSGA-III (Non-dominated Sorting Genetic Algorithm III) extends NSGA-II for **many-objective optimization** (4+ objectives). It uses reference point-based selection via the Das-Dennis method, providing better diversity and convergence for high-dimensional objective spaces.

**When to use NSGA-III vs NSGA-II:**

| Objectives | Recommended Algorithm | Reason |
|------------|----------------------|--------|
| 2 | NSGA-II | Simpler, well-tested |
| 3 | Either | NSGA-II works, NSGA-III offers better diversity |
| 4+ | **NSGA-III** | NSGA-II diversity maintenance fails at high dimensions |

### Key Concepts

**Reference Points (Das-Dennis Method):**
NSGA-III distributes reference points uniformly on the objective hyperplane using the Das-Dennis systematic approach. Solutions closest to reference points are preferred during selection, maintaining diversity.

```
3 objectives with 4 divisions:
Reference points form a triangular grid on the simplex
(0.00, 0.00, 1.00)
(0.00, 0.25, 0.75)
(0.00, 0.50, 0.50)
(0.00, 0.75, 0.25)
(0.00, 1.00, 0.00)
(0.25, 0.00, 0.75)
(0.25, 0.25, 0.50)
... (15 total points for 3 obj, 4 div)
```

**Two-Layer Reference Points:**
For many-objective problems (5+), use boundary + interior reference layers for better coverage.

### NSGA-III Usage

```python
import numpy as np
from py_recipes.utils.nsga2 import NSGAIII, NSGA3Config

def sparsity(chromosome):
    return float(np.sum(chromosome))

def density(chromosome):
    return float(np.mean(chromosome))

config = NSGA3Config(
    n_reference_divisions=2,
    generations=2,
    population_size=8,
    random_state=0,
)
optimizer = NSGAIII(
    n_features=6,
    objective_functions=[sparsity, density],
    config=config,
)
pareto_front, pareto_objectives, pareto_indices = optimizer.evolve()
print(pareto_front.shape[1], pareto_objectives.shape[1], len(pareto_indices))
```

The objective count is `len(objective_functions)`, not an `n_objectives` argument. `NSGA2Config` and `NSGA3Config` take `generations` and, for NSGA-III, `n_reference_divisions`. `evolve()` returns the front, the objective values, and the indices.

### Reference Point Configuration

| n_objectives | n_divisions | Reference Points | Recommended Pop Size |
|--------------|-------------|------------------|---------------------|
| 3 | 4 | 15 | 20-50 |
| 3 | 6 | 28 | 30-100 |
| 4 | 5 | 56 | 60-120 |
| 5 | 4 | 70 | 80-140 |
| 6 | 4 | 126 | 130-200 |

**Formula:** C(n_objectives + n_divisions - 1, n_divisions)

```python
from py_recipes.utils.nsga2 import generate_reference_points

# Generate reference points for visualization
ref_points = generate_reference_points(n_objectives=3, n_divisions=6)
print(f"Generated {len(ref_points)} reference points")
# Output: Generated 28 reference points
```

### Two-Layer Reference Points

For 5+ objectives, use two layers (boundary + interior) for better coverage:

```python
from py_recipes.utils.nsga2 import generate_two_layer_reference_points

# Two-layer approach for 5 objectives
ref_points = generate_two_layer_reference_points(
    n_objectives=5,
    outer_divisions=4,  # Outer layer
    inner_divisions=3      # Inner layer (scaled to 0.5)
)
print(f"Two-layer: {len(ref_points)} reference points")
# Combines boundary grid + interior grid for better coverage
```

### NSGA-III vs NSGA-II Comparison

```python
import numpy as np
from py_recipes.utils.nsga2 import (
    NSGAII,
    NSGAIII,
    NSGA2Config,
    NSGA3Config,
    calculate_hypervolume,
)

def sparsity(chromosome):
    return float(np.sum(chromosome))

def balance(chromosome):
    return float(abs(np.mean(chromosome) - 0.5))

objectives = [sparsity, balance]
nsga2 = NSGAII(
    6,
    objectives,
    NSGA2Config(population_size=8, generations=2, random_state=0),
)
_, obj2, _ = nsga2.evolve()
nsga3 = NSGAIII(
    6,
    objectives,
    NSGA3Config(
        population_size=8,
        generations=2,
        n_reference_divisions=2,
        random_state=0,
    ),
)
_, obj3, _ = nsga3.evolve()
reference = np.array([6.0, 1.0])
print(calculate_hypervolume(obj2, reference_point=reference))
print(calculate_hypervolume(obj3, reference_point=reference))
```

### Hypervolume Indicator

The hypervolume indicator measures Pareto front quality (higher = better coverage + convergence):

```python
from py_recipes.utils.nsga2 import calculate_hypervolume
import numpy as np

# Calculate hypervolume for Pareto front
pareto_objectives = np.array([
    [0.5, 10, 100],   # Solution 1: RMSE=0.5, features=10, cost=100
    [0.4, 15, 150],   # Solution 2: RMSE=0.4, features=15, cost=150
    [0.6, 8, 80],     # Solution 3: RMSE=0.6, features=8, cost=80
])

# Reference point should dominate all Pareto points (nadir point)
ref_point = np.array([1.0, 50, 500])  # Worst acceptable values

hv = calculate_hypervolume(pareto_objectives, ref_point)
print(f"Hypervolume: {hv:.4f}")
# Higher hypervolume = better Pareto front
```

### NSGA-III Limitations

- Requires careful reference point configuration
- Population size should be close to number of reference points
- Computationally more expensive than NSGA-II
- Overkill for 2-3 objectives (use NSGA-II)

---

## Ensemble Mode

### Overview

Ensemble mode runs multiple GA instances with different random seeds and combines results for more robust feature selection.

### Enabling Ensemble Mode

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    n_ensemble=5,              # Run 5 GA instances
    ensemble_strategy='voting',
    ensemble_threshold=0.6,    # Feature must appear in 60% of runs
    random_state=42
)
```

### Ensemble Strategies

| Strategy | Description |
|----------|-------------|
| `'voting'` | Select features appearing in >= threshold proportion of runs |
| `'frequency'` | Same as voting |
| `'union'` | Select features appearing in any run |
| `'intersection'` | Select only features appearing in all runs |

### Strategy Examples

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Conservative: features must appear in all runs
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_ensemble=5,
    ensemble_strategy='intersection'
)

# Liberal: features from any run
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_ensemble=5,
    ensemble_strategy='union'
)

# Balanced: 80% agreement required
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_ensemble=5,
    ensemble_strategy='voting',
    ensemble_threshold=0.8
)
```

### Accessing Ensemble Results

```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
prepared = rec.prep(data)
step = prepared.steps[0]

# Feature frequencies across runs
frequencies = step._feature_frequencies  # {'feature1': 5, 'feature2': 3, ...}

# Individual run results
for result in step._ensemble_results:
    print(f"Run {result['run_idx']}: {result['features']}")
    print(f"  Fitness: {result['fitness']:.6f}")
    print(f"  Converged: {result['converged']}")
```

---

## Island Model Parallelization

### Overview

The Island Model (also called "distributed GA" or "coarse-grained parallel GA") runs multiple independent GA populations ("islands") that periodically exchange individuals through **migration**. This approach:

- **Escapes local optima**: Different islands explore different regions of solution space
- **Exploits parallelism**: Islands evolve concurrently on multiple CPU cores
- **Increases diversity**: Migration introduces new genetic material
- **Improves robustness**: Less sensitive to random initialization

### When to Use Island Model

| Scenario | Recommendation |
|----------|---------------|
| Large feature sets (100+) | ✅ Island model |
| Complex fitness landscapes | ✅ Island model |
| Single-core environment | ❌ Standard GA |
| Quick experiments | ❌ Standard GA |
| Premature convergence issues | ✅ Island model |
| Need reproducibility | ⚠️ Set all random seeds |

### Basic Island Model Usage

```python title="Illustrative: NameError. NameError: name 'score' is not defined"
from py_recipes.utils.genetic_algorithm import IslandGeneticAlgorithm, IslandConfig, GAConfig

# Configure GA parameters (per island)
ga_config = GAConfig(
    population_size=50,             # Per island population
    generations=100,
    mutation_rate=0.1,
    crossover_rate=0.8
)

# Configure island model
island_config = IslandConfig(
    n_islands=4,                    # Number of islands (typically 4-16)
    migration_rate=0.1,             # Proportion of population that migrates (10%)
    migration_interval=10,          # Migrate every 10 generations
    migration_topology='ring',      # How islands are connected
    selection_policy='best',        # Which individuals migrate
    replacement_policy='worst',     # Which individuals are replaced
    n_jobs=-1                       # Use all CPU cores
)

# Define fitness function
def fitness_func(chromosome):
    # Your fitness evaluation here
    return score

# Create island GA
island_ga = IslandGeneticAlgorithm(
    n_features=100,                 # Number of features
    fitness_function=fitness_func,
    ga_config=ga_config,
    island_config=island_config
)

# Run optimization
best_chromosome, best_fitness, history = island_ga.evolve()
```

### Migration Topologies

Migration topology defines which islands can exchange individuals:

| Topology | Description | Use Case |
|----------|-------------|----------|
| `'ring'` | Each island sends to one neighbor | Slow mixing, preserves diversity |
| `'star'` | All islands exchange through central hub | Fast mixing, good coordination |
| `'random'` | Random migration pairs each interval | Balanced exploration |
| `'fully_connected'` | All islands can exchange with all | Maximum mixing, fast convergence |

```
RING TOPOLOGY (n_islands=4):
    Island 0 → Island 1
         ↑         ↓
    Island 3 ← Island 2

STAR TOPOLOGY (n_islands=4):
    Island 1
         ↑
Island 0 ← Hub → Island 2
         ↓
    Island 3

FULLY CONNECTED (n_islands=3):
    Island 0 ↔ Island 1
         ↘   ↙
       Island 2
```

```python title="Illustrative: NameError. NameError: name 'IslandConfig' is not defined"
# Ring: slow mixing, good for complex problems
config = IslandConfig(n_islands=8, migration_topology='ring')

# Star: fast coordination, good for related subproblems
config = IslandConfig(n_islands=4, migration_topology='star')

# Fully connected: maximum information sharing
config = IslandConfig(n_islands=4, migration_topology='fully_connected')
```

### Migration Policies

**Selection Policy** (which individuals emigrate):

| Policy | Description |
|--------|-------------|
| `'best'` | Best individuals from source island migrate |
| `'random'` | Random individuals migrate |
| `'tournament'` | Tournament selection for migrants |

**Replacement Policy** (which individuals are replaced):

| Policy | Description |
|--------|-------------|
| `'worst'` | Replace worst individuals in destination |
| `'random'` | Replace random individuals |
| `'tournament'` | Tournament for replacement candidates |

```python title="Illustrative: NameError. NameError: name 'IslandConfig' is not defined"
# Conservative: best migrate, replace worst
config = IslandConfig(
    selection_policy='best',
    replacement_policy='worst'
)

# Aggressive: tournament selection for both
config = IslandConfig(
    selection_policy='tournament',
    replacement_policy='tournament'
)
```

### Migration Parameters

```python title="Illustrative: NameError. NameError: name 'IslandConfig' is not defined"
# Low migration: preserve island diversity
config = IslandConfig(
    migration_rate=0.05,        # 5% of population migrates
    migration_interval=20       # Every 20 generations
)

# High migration: fast convergence
config = IslandConfig(
    migration_rate=0.2,         # 20% of population migrates
    migration_interval=5        # Every 5 generations
)

# Recommended defaults
config = IslandConfig(
    migration_rate=0.1,         # 10% (good balance)
    migration_interval=10       # Every 10 generations
)
```

### Parallelization

```python title="Illustrative: NameError. NameError: name 'IslandConfig' is not defined"
# Use all available cores
config = IslandConfig(n_jobs=-1)

# Use specific number of cores
config = IslandConfig(n_jobs=4)

# Sequential (debugging)
config = IslandConfig(n_jobs=1)
```

**Performance Scaling:**

| Islands | Cores | Speedup |
|---------|-------|---------|
| 4 | 4 | ~3.5× |
| 8 | 8 | ~6× |
| 16 | 16 | ~10× |

### Complete Island Model Example

```python title="Illustrative: timeout. timeout 25s"
import numpy as np
import pandas as pd
from py_recipes.utils.genetic_algorithm import IslandGeneticAlgorithm, IslandConfig, GAConfig
from py_recipes.utils.model_fitness import create_model_fitness_evaluator
from py_parsnip import linear_reg

# Sample data
np.random.seed(42)
n_samples, n_features = 1000, 100
data = pd.DataFrame(np.random.randn(n_samples, n_features),
                    columns=[f'x{i}' for i in range(n_features)])
data['y'] = 2*data['x0'] + 3*data['x5'] + 0.5*data['x10'] + np.random.randn(n_samples)*0.1

# Create fitness function
fitness_func = create_model_fitness_evaluator(
    data=data,
    outcome_col='y',
    model_spec=linear_reg(),
    metric='rmse',
    cv_folds=5
)

# GA configuration (per island)
ga_config = GAConfig(
    population_size=30,
    generations=50,
    mutation_rate=0.1
)

# Island model configuration
island_config = IslandConfig(
    n_islands=4,
    migration_rate=0.1,
    migration_interval=10,
    migration_topology='ring',
    n_jobs=-1
)

# Run optimization
island_ga = IslandGeneticAlgorithm(
    n_features=n_features,
    fitness_function=fitness_func,
    ga_config=ga_config,
    island_config=island_config
)

best, fitness, history = island_ga.evolve()

# Results
selected_features = [f'x{i}' for i, v in enumerate(best) if v]
print(f"Selected {len(selected_features)} features: {selected_features}")
print(f"Best fitness: {fitness:.6f}")
```

### Island Model vs Standard GA

```python title="Illustrative: NameError. NameError: name 'fitness_func' is not defined"
# Comparison experiment
from py_recipes.utils.genetic_algorithm import GeneticAlgorithm, IslandGeneticAlgorithm, GAConfig

# Standard GA
ga_config = GAConfig(population_size=100, generations=100)
standard_ga = GeneticAlgorithm(
    n_features=100,
    fitness_function=fitness_func,
    config=ga_config
)
best_std, fitness_std, _ = standard_ga.evolve()

# Island model (equivalent total evaluations)
island_ga_config = GAConfig(population_size=25, generations=100)  # 25 × 4 islands = 100 total
island_config = IslandConfig(n_islands=4, n_jobs=-1)
island_ga = IslandGeneticAlgorithm(
    n_features=100,
    fitness_function=fitness_func,
    ga_config=island_ga_config,
    island_config=island_config
)
best_island, fitness_island, _ = island_ga.evolve()

print(f"Standard GA: {fitness_std:.6f}")
print(f"Island Model: {fitness_island:.6f}")
# Island model typically achieves better fitness with same compute budget
```

---

## Advanced Configuration

### Warm Start Strategies

Initialize population with informed seeds for faster convergence.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Seed with high-importance features
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    warm_start='importance'
)

# Seed with low inter-correlation features
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    warm_start='low_correlation'
)

# Custom seed chromosomes
import numpy as np
custom_seeds = np.array([
    [1, 1, 0, 0, 1, 0, 0, 1, 0, 0],  # Seed 1
    [0, 1, 1, 0, 0, 1, 0, 0, 1, 0],  # Seed 2
])
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    warm_start=custom_seeds
)
```

### Diversity Maintenance

Prevent premature convergence by maintaining population diversity.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    maintain_diversity=True,
    diversity_threshold=0.3,       # Min diversity level
    fitness_sharing_sigma=0.5,     # Niche radius
    adaptive_mutation=True,        # Auto-adjust mutation
    adaptive_crossover=True        # Auto-adjust crossover
)
```

### Crossover and Selection Methods

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# Two-point crossover with rank selection
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    crossover_method='two_point',  # 'single_point', 'two_point', 'uniform'
    selection_method='rank',       # 'tournament', 'roulette', 'rank'
    tournament_size=5              # Only for tournament selection
)
```

---

## Cross-Validation Options

### Time Series CV (Default)

Preserves temporal ordering to prevent data leakage.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cv_type='timeseries',  # Default
    cv_folds=5
)
```

### Blocked CV with Gap

Adds a gap between train and test sets.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cv_type='blocked',
    cv_gap=10,  # 10-sample gap
    cv_folds=5
)
```

### Standard K-Fold

For non-time-series data only.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
# WARNING: Only use for non-temporal data!
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cv_type='kfold',
    cv_folds=5
)
```

---

## Integration with Workflows

### Recipe Pipeline Integration

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes import recipe
from py_recipes.steps import step_select_genetic_algorithm  # step_normalize is a Recipe method
from py_parsnip import linear_reg
from py_workflows import workflow

# Create recipe with preprocessing and GA selection
rec = (
    recipe(data, "y ~ .")
    .step_normalize(all_numeric_predictors())
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        top_n=10
    )
)

# Create workflow
wf = workflow().add_recipe(rec).add_model(linear_reg())

# Fit
fit = wf.fit(train_data)
predictions = fit.predict(test_data)
```

### WorkflowSet Comparison

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from py_workflowsets import WorkflowSet

# Compare GA selection with different parameters
wf_set = WorkflowSet.from_cross(
    preproc={
        'ga_5': recipe(data, "y ~ .").step_select_genetic_algorithm(
            outcome='y', model=linear_reg(), top_n=5
        ),
        'ga_10': recipe(data, "y ~ .").step_select_genetic_algorithm(
            outcome='y', model=linear_reg(), top_n=10
        ),
        'ga_15': recipe(data, "y ~ .").step_select_genetic_algorithm(
            outcome='y', model=linear_reg(), top_n=15
        )
    },
    models={'linear': linear_reg()}
)

# First argument is a resamples object (e.g. folds = vfold_cv(data, v=5))
results = wf_set.fit_resamples(folds)
results.rank_results(metric="rmse")  # rank_results requires a metric
```

### Accessing Selected Features from Workflow

```python title="Illustrative: NameError. NameError: name 'wf' is not defined"
fit = wf.fit(data)

# Get the prepared recipe
prepared_recipe = fit.workflow._preprocessor

# Access GA step results
ga_step = prepared_recipe.steps[-1]  # Assuming GA is last step
selected_features = ga_step.get_selected_features()
fitness_history = ga_step.get_fitness_history()
```

---

## Visualization Methods

### Convergence Plot

```python title="Illustrative: NameError. NameError: name 'rec' is not defined"
prepared = rec.prep(data)
ga_step = prepared.steps[0]

# Plot fitness convergence
fig = ga_step.plot_convergence()
```

### Pareto Front Plot (NSGA-II)

```python title="Illustrative: NameError. NameError: name 'ga_step' is not defined"
# 2D Pareto front
fig = ga_step.plot_pareto_front(
    show_knee=True,
    show_selected=True,
    objective_labels=['RMSE', 'Num Features']
)

# 3D Pareto front (3 objectives)
fig = ga_step.plot_pareto_front(
    objective_labels=['RMSE', 'Num Features', 'Cost']
)
```

### Custom Visualization

```python title="Illustrative: NameError. NameError: name 'ga_step' is not defined"
import matplotlib.pyplot as plt

# Fitness history
history = ga_step.get_fitness_history()
plt.figure(figsize=(10, 6))
plt.plot(history)
plt.xlabel('Generation')
plt.ylabel('Best Fitness')
plt.title('GA Convergence')
plt.show()

# Feature frequencies (ensemble mode)
frequencies = ga_step._feature_frequencies
plt.figure(figsize=(12, 6))
plt.bar(frequencies.keys(), frequencies.values())
plt.xlabel('Feature')
plt.ylabel('Selection Frequency')
plt.xticks(rotation=45)
plt.title('Feature Selection Frequency Across Ensemble')
plt.tight_layout()
plt.show()
```

---

## Performance Optimization

### RawFitnessEvaluator (7x Speedup)

For simple `y ~ x1 + x2 + ...` formulas, the `RawFitnessEvaluator` bypasses the formulaic mold/forge pipeline entirely, using direct numpy array slicing instead. This eliminates the 80% of GA runtime spent on formula parsing and provides approximately **7.1x speedup**.

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes.utils.model_fitness import RawFitnessEvaluator

# Create a raw evaluator (bypasses formulaic mold/forge)
raw_eval = RawFitnessEvaluator(
    X=data,
    y=data['y'],
    feature_names=[c for c in data.columns if c != 'y'],
    model_spec=linear_reg(),
    metric='rmse',
    cv_folds=5
)

# Use with GA directly
ga = GeneticAlgorithm(
    n_features=len(feature_names),
    fitness_function=raw_eval,
    config=ga_config
)
```

**When to use:** Simple additive formulas (no interactions, polynomials, or formula transformations). The evaluator constructs X/y arrays directly from the DataFrame columns selected by the chromosome.

**When NOT to use:** Formulas with `I()` transformations, interactions (`x1:x2`), or non-standard preprocessing.

### Fitness Caching (LRU Cache)

Enabled by default, caches evaluations for duplicate chromosomes using an LRU cache. Since the GA often evaluates the same chromosome multiple times (especially with elitism), this provides significant speedup without extra computation.

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    cache_fitness=True  # Default - uses LRU cache for repeated chromosomes
)
```

The cache key is the chromosome's binary tuple representation. Cache hits are common when:
- Elitism preserves top individuals across generations
- Crossover produces offspring identical to existing solutions
- Population converges and many individuals become similar

### Parallel Processing

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    n_jobs=-1  # Use all CPU cores
)
```

### Reproducibility: Local RNG

The GA uses `np.random.default_rng(seed)` for local random number generation instead of the global `np.random.seed()`. This ensures:
- Reproducible results when `random_state` is set
- No interference with other random state in the application
- Thread-safe random number generation for parallel processing

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    random_state=42  # Uses np.random.default_rng(42) internally
)
```

### Population and Generation Sizing

| Data Size | Recommended Population | Recommended Generations |
|-----------|----------------------|------------------------|
| < 1,000 samples | 30-50 | 50-100 |
| 1,000-10,000 samples | 50-100 | 100-200 |
| > 10,000 samples | 100-200 | 150-300 |

| Feature Count | Adjustment |
|---------------|------------|
| < 50 features | Use defaults |
| 50-200 features | Increase population to 100+ |
| > 200 features | Consider pre-filtering first |

### Early Stopping

```python title="Illustrative: syntax. invalid syntax. Perhaps you forgot a comma?"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...
    convergence_threshold=1e-4,  # Stop if improvement < threshold
    convergence_patience=10      # Generations without improvement
)
```

---

## Feature Screening Pre-filter

### Overview

Feature screening reduces the search space before running the full GA by quickly eliminating obviously irrelevant features. This **dramatically speeds up GA optimization** for high-dimensional problems (100+ features).

**Benefits:**
- 10-100× speedup for large feature sets
- Removes noise features that would slow convergence
- Reduces memory requirements
- Preserves GA's ability to find interactions among remaining features

### When to Use Screening

| Feature Count | Recommendation |
|---------------|---------------|
| < 50 | Skip screening |
| 50-200 | Optional (variance + correlation) |
| 200-1000 | Recommended (keep top 50-100) |
| > 1000 | **Essential** (keep top 100-200) |

### Screening Methods

| Method | Speed | Best For |
|--------|-------|----------|
| `variance` | Very fast | Removing constant/near-constant features |
| `correlation` | Fast | Removing redundant features |
| `mutual_information` | Medium | Nonlinear relationships |
| `f_statistic` | Fast | Linear relationships |
| `combined` | Medium | Two-stage filtering |

### Basic Usage

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes.utils.model_fitness import FeatureScreener, screen_features_for_ga

# Quick screening with defaults
screened_features, mask, summary = screen_features_for_ga(
    data=data,                # DataFrame with features + outcome
    outcome_col='y',          # Outcome column name
    keep_ratio=0.5,           # Keep top 50% of features
    method='correlation'
)

# Apply screening
print(f"Reduced to {len(screened_features)} features")
print(f"Kept: {screened_features}")
```

### FeatureScreener Class

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes.utils.model_fitness import FeatureScreener

# Create screener (pass DataFrame and outcome column name)
screener = FeatureScreener(data, outcome_col='y')

# Method 1: Variance filter (removes constant features)
mask = screener.screen_by_variance(
    min_variance=0.01,    # Minimum variance threshold
    relative=True         # Relative to mean variance
)

# Method 2: Correlation-based (keeps features with highest correlation to outcome)
mask = screener.screen_by_correlation(
    keep_ratio=0.5        # Keep the half most correlated with the outcome
)

# Method 3: Mutual information (captures nonlinear relationships)
mask = screener.screen_by_mutual_information(
    keep_ratio=0.5,
    n_neighbors=5,        # For MI estimation
    random_state=42
)

# Method 4: F-statistic (fast linear screening)
mask = screener.screen_by_f_statistic(
    keep_ratio=0.5
)

# Method 5: Combined (variance filter + scoring method)
mask = screener.screen_combined(
    variance_threshold=0.01,  # First remove low-variance
    keep_ratio=0.5,           # Then keep top 50% by score
    method='correlation'      # 'correlation', 'mutual_info', 'f_statistic'
)

# Get selected feature names
selected = screener.selected_features_
```

### Integrating Screening with GA

```python title="Illustrative: ValueError. Screened: 500 → 0 features"
import numpy as np
import pandas as pd
from py_recipes.utils.model_fitness import FeatureScreener, create_model_fitness_evaluator
from py_recipes.utils.genetic_algorithm import GeneticAlgorithm, GAConfig
from py_parsnip import linear_reg

# Large feature set
n_samples, n_features = 1000, 500
data = pd.DataFrame(np.random.randn(n_samples, n_features),
                    columns=[f'x{i}' for i in range(n_features)])
# Only 5 features are actually relevant
data['y'] = 2*data['x0'] + 3*data['x5'] + data['x10'] - 0.5*data['x15'] + data['x20'] + np.random.randn(n_samples)*0.1

# Step 1: Screen to top 100 features
screener = FeatureScreener(data, outcome_col='y')
mask = screener.screen_combined(
    variance_threshold=0.01,
    keep_ratio=0.2,  # Keep top 20% = 100 features
    method='f_statistic'
)
feature_names_kept = screener.selected_features_
print(f"Screened: {n_features} → {len(feature_names_kept)} features")

# Step 2: Create screened data
data_screened = data[feature_names_kept + ['y']].copy()

# Step 3: Create fitness function for GA
fitness_func = create_model_fitness_evaluator(
    data=data_screened,
    outcome_col='y',
    model_spec=linear_reg(),
    metric='rmse',
    cv_folds=5
)

# Step 4: Run GA on screened features
ga_config = GAConfig(population_size=50, generations=50)
ga = GeneticAlgorithm(
    n_features=len(feature_names_kept),
    fitness_function=fitness_func,
    config=ga_config
)
best, fitness, _ = ga.evolve()

# Map back to original feature names
selected = [feature_names_kept[i] for i, v in enumerate(best) if v]
print(f"Selected features: {selected}")
```

### Screening Recommendations

**For linear problems:**
```python title="Illustrative: NameError. NameError: name 'screener' is not defined"
# Fast and effective
kept = screener.screen_combined(
    variance_threshold=0.01,
    keep_ratio=0.3,
    method='f_statistic'  # Fast, captures linear relationships
)
```

**For nonlinear problems:**
```python title="Illustrative: NameError. NameError: name 'screener' is not defined"
# Captures nonlinear dependencies
kept = screener.screen_combined(
    variance_threshold=0.01,
    keep_ratio=0.3,
    method='mutual_information'
)
```

**For highly correlated features:**
```python title="Illustrative: NameError. NameError: name 'screener' is not defined"
# Removes redundancy first
kept = screener.screen_combined(
    variance_threshold=0.01,
    keep_ratio=0.3,
    method='correlation'  # Removes highly correlated pairs
)
```

---

## Multi-fidelity CV Evaluation

### Overview

Multi-fidelity evaluation uses **progressive fidelity levels** to speed up GA fitness evaluation. The key insight: cheaper evaluations (fewer CV folds, less data) can distinguish good from bad solutions, saving computation for the full evaluation.

**Fidelity Levels:**
1. **Low fidelity**: 2 CV folds, 30% of data (fast but noisy)
2. **Medium fidelity**: 3 CV folds, 50% of data (balanced)
3. **High fidelity**: 5 CV folds, 100% of data (accurate)

**Benefits:**
- Faster initial exploration with cheap evaluations
- Full accuracy for final selection
- Flexible fidelity scheduling based on search progress

### Basic Usage

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes.utils.model_fitness import MultiFidelityEvaluator, create_multi_fidelity_fitness
from py_parsnip import linear_reg

# Quick setup with convenience function
evaluator = create_multi_fidelity_fitness(
    data=data,                # DataFrame with features + outcome
    outcome_col='y',
    model_spec=linear_reg(),
    metric='rmse',
    n_fidelity_levels=3       # Creates 3 default levels
)

# Create fitness function at desired fidelity
fitness_low = evaluator.create_fitness_function(fidelity=0)   # Fast
fitness_high = evaluator.create_fitness_function(fidelity=2)  # Accurate
```

### MultiFidelityEvaluator Class

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes.utils.model_fitness import MultiFidelityEvaluator

# Create evaluator with custom fidelity levels
evaluator = MultiFidelityEvaluator(
    data=data,
    outcome_col='y',
    model_spec=linear_reg(),
    metric='rmse',
    maximize=False,
    fidelity_levels=[
        {'cv_folds': 2, 'data_fraction': 0.3},  # Level 0: Fast
        {'cv_folds': 3, 'data_fraction': 0.5},  # Level 1: Medium
        {'cv_folds': 5, 'data_fraction': 1.0},  # Level 2: Full
    ],
    cv_type='timeseries',
    random_state=42
)

# Create fitness functions at different fidelities
fitness_fast = evaluator.create_fitness_function(fidelity=0)
fitness_medium = evaluator.create_fitness_function(fidelity=1)
fitness_full = evaluator.create_fitness_function(fidelity=2)
```

### Fidelity Level Configuration

Each fidelity level is a dict with:
- `cv_folds`: Number of cross-validation folds
- `data_fraction`: Fraction of training data to use (0.0-1.0)

**Conservative (maximize accuracy):**
```python
fidelity_levels = [
    {'cv_folds': 3, 'data_fraction': 0.5},
    {'cv_folds': 5, 'data_fraction': 0.8},
    {'cv_folds': 10, 'data_fraction': 1.0},
]
```

**Aggressive (maximize speed):**
```python
fidelity_levels = [
    {'cv_folds': 2, 'data_fraction': 0.2},
    {'cv_folds': 3, 'data_fraction': 0.4},
    {'cv_folds': 5, 'data_fraction': 1.0},
]
```

### Complete Multi-fidelity Example

```python title="Illustrative: timeout. timeout 25s"
import numpy as np
import pandas as pd
from py_recipes.utils.model_fitness import MultiFidelityEvaluator
from py_recipes.utils.genetic_algorithm import GeneticAlgorithm, GAConfig
from py_parsnip import linear_reg

# Sample data
np.random.seed(42)
n_samples, n_features = 1000, 100
data = pd.DataFrame(np.random.randn(n_samples, n_features),
                    columns=[f'x{i}' for i in range(n_features)])
data['y'] = 2*data['x0'] + 3*data['x5'] + 0.5*data['x10'] + np.random.randn(n_samples)*0.1

# Multi-fidelity evaluator
evaluator = MultiFidelityEvaluator(
    data=data,
    outcome_col='y',
    model_spec=linear_reg(),
    metric='rmse',
    fidelity_levels=[
        {'cv_folds': 2, 'data_fraction': 0.3},
        {'cv_folds': 3, 'data_fraction': 0.5},
        {'cv_folds': 5, 'data_fraction': 1.0},
    ]
)

# Use low fidelity for initial exploration, high fidelity for final evaluation
fitness_explore = evaluator.create_fitness_function(fidelity=0)
fitness_final = evaluator.create_fitness_function(fidelity=2)

# Run GA with exploration fitness
ga_config = GAConfig(population_size=100, generations=50)
ga = GeneticAlgorithm(
    n_features=n_features,
    fitness_function=fitness_explore,
    config=ga_config
)
best, fitness, _ = ga.evolve()

# Re-evaluate best with full fidelity
final_fitness = fitness_final(best)

# Results
selected = [f'x{i}' for i, v in enumerate(best) if v]
print(f"Selected: {selected}")
print(f"Exploration fitness: {fitness:.6f}")
print(f"Final fitness: {final_fitness:.6f}")
```

### Combining Screening + Multi-fidelity

For maximum performance on large feature sets:

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_recipes.utils.model_fitness import FeatureScreener, MultiFidelityEvaluator
from py_recipes.utils.genetic_algorithm import GeneticAlgorithm, GAConfig

# Large feature set
n_features = 500

# Step 1: Screen to manageable size
screener = FeatureScreener(data, outcome_col='y')
mask = screener.screen_combined(
    variance_threshold=0.01,
    keep_ratio=0.2,  # Keep 100 features
    method='f_statistic'
)
feature_names_kept = screener.selected_features_
data_screened = data[feature_names_kept + ['y']].copy()

# Step 2: Multi-fidelity evaluation on screened features
evaluator = MultiFidelityEvaluator(
    data=data_screened,
    outcome_col='y',
    model_spec=linear_reg(),
    metric='rmse'
)
fitness_func = evaluator.create_fitness_function(fidelity=0)  # Fast exploration

# Step 3: Run GA
ga_config = GAConfig(population_size=100, generations=50)
ga = GeneticAlgorithm(
    n_features=len(feature_names_kept),
    fitness_function=fitness_func,
    config=ga_config
)
best, fitness, _ = ga.evolve()

# Combined speedup: 5× (screening) × 2× (low fidelity) = ~10× total
```

---

## Comparison with Other Selection Methods

| Method | Global Search | Constraints | Multi-Objective | Speed | Best For |
|--------|--------------|-------------|-----------------|-------|----------|
| **Genetic Algorithm** | Yes | Yes | Yes (NSGA-II) | Slow | Complex constraints, interactions |
| **Boruta** | No | No | No | Medium | Statistical importance |
| **RFE** | No | No | No | Fast | Quick baseline |
| **Permutation** | No | No | No | Fast | Model-agnostic importance |
| **SHAP Selection** | No | No | No | Medium | Interpretable importance |
| **Correlation Filter** | No | No | No | Very Fast | Removing redundant features |

### When to Choose GA

✅ **Use GA when:**
- You need statistical constraints (p-value, VIF)
- Feature interactions are important
- You want to balance multiple objectives
- Robust selection is needed (ensemble mode)
- You have computational budget

❌ **Avoid GA when:**
- Quick results needed
- Very large feature sets (10,000+)
- Simple importance ranking suffices
- No constraints or trade-offs needed

---

## Troubleshooting

### Issue 1: Slow Convergence

**Symptoms:** GA runs for all generations without convergence

**Solutions:**
```python
# Increase population size
population_size=100

# Enable adaptive operators
adaptive_mutation=True
adaptive_crossover=True

# Use warm start
warm_start='importance'

# Relax convergence threshold
convergence_threshold=1e-3
convergence_patience=15
```

### Issue 2: No Feasible Solutions (Constraints Too Strict)

**Symptoms:** All solutions penalized by constraints

**Solutions:**
```python
# Enable constraint relaxation
relax_constraints_after=50
relaxation_rate=0.05

# Loosen constraints
constraints={'p_value': {'max': 0.10, 'method': 'none'}}  # More lenient

# Start without constraints
constraints={}  # Add constraints after baseline
```

### Issue 3: Memory Issues

**Symptoms:** Out of memory with large populations

**Solutions:**
```python
# Reduce population size
population_size=30

# Reduce CV folds
cv_folds=3

# Pre-filter features
# First use correlation filter, then GA on remaining
```

### Issue 4: Premature Convergence

**Symptoms:** GA converges to suboptimal solution quickly

**Solutions:**
```python
# Enable diversity maintenance
maintain_diversity=True
diversity_threshold=0.4
fitness_sharing_sigma=0.3

# Increase mutation rate
mutation_rate=0.2

# Use ensemble mode
n_ensemble=5
ensemble_strategy='voting'
```

### Issue 5: NSGA-II Errors

**Symptoms:** "population_size must be even" error

**Solutions:**
```python
# Ensure even population
population_size=50  # Not 51

# Can't use with ensemble
n_ensemble=1  # Not > 1 with NSGA-II
```

### Issue 6: Time Series Data Leakage

**Symptoms:** Overfitting on time series data

**Solutions:**
```python
# Use time series CV (default)
cv_type='timeseries'

# Or blocked CV with gap
cv_type='blocked'
cv_gap=10
```

---

## Complete Examples

### Example 1: Basic Feature Selection

```python
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps import step_select_genetic_algorithm
from py_parsnip import linear_reg

# Create sample data
np.random.seed(42)
n = 500
data = pd.DataFrame({
    'y': np.random.randn(n),
    'relevant1': np.random.randn(n),
    'relevant2': np.random.randn(n),
    'noise1': np.random.randn(n),
    'noise2': np.random.randn(n),
    'noise3': np.random.randn(n)
})
data['y'] = 2 * data['relevant1'] + 3 * data['relevant2'] + 0.5 * np.random.randn(n)

# GA feature selection
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    top_n=2,
    population_size=30,
    generations=50,
    random_state=42,
    verbose=True
)

prepared = rec.prep(data)
selected = prepared.steps[0].get_selected_features()
print(f"Selected features: {selected}")
```

### Example 2: Constrained Selection

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    constraints={
        'p_value': {'max': 0.05, 'method': 'bonferroni'},
        'vif': {'max': 5.0, 'exclude_if_exceeded': True},
        'coef_stability': {'min': 0.7, 'method': 'correlation', 'cv_folds': 5}
    },
    population_size=50,
    generations=100,
    cv_folds=5,
    random_state=42,
    verbose=True
)

prepared = rec.prep(data)
```

### Example 3: Multi-Objective NSGA-II

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
# Define feature costs
feature_costs = {col: np.random.uniform(1, 10) for col in data.columns if col != 'y'}

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    use_nsga2=True,
    nsga2_objectives=['performance', 'sparsity', 'cost'],
    nsga2_selection_method='knee_point',
    feature_costs=feature_costs,
    population_size=50,
    generations=100,
    random_state=42,
    verbose=True
)

prepared = rec.prep(data)

# Visualize Pareto front
ga_step = prepared.steps[0]
fig = ga_step.plot_pareto_front(
    show_knee=True,
    objective_labels=['RMSE', 'Num Features', 'Cost']
)
```

### Example 4: Ensemble Mode

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    n_ensemble=5,
    ensemble_strategy='voting',
    ensemble_threshold=0.6,
    population_size=30,
    generations=50,
    random_state=42,
    verbose=True
)

prepared = rec.prep(data)

# Check feature frequencies
frequencies = prepared.steps[0]._feature_frequencies
for feat, count in sorted(frequencies.items(), key=lambda x: -x[1]):
    print(f"{feat}: {count}/5 runs")
```

### Example 5: Custom Fitness Function

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
def custom_metric(y_true, y_pred):
    """Custom MAPE with zero handling."""
    mask = y_true != 0
    if mask.sum() == 0:
        return np.inf
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric=custom_metric,
    maximize=False,  # Lower is better
    top_n=3,
    random_state=42
)
```

---

## Best Practices

### 1. Start Simple, Add Complexity

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# First: baseline without constraints
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y', model=linear_reg(), top_n=10
)

# Then: add constraints if needed
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y', model=linear_reg(), top_n=10,
    constraints={'p_value': {'max': 0.05}}
)
```

### 2. Use Time Series CV for Temporal Data

```python
# Always use timeseries CV for time-ordered data
cv_type='timeseries'  # Default, prevents leakage
```

### 3. Enable Caching for Efficiency

```python
cache_fitness=True  # Default, significantly improves speed
```

### 4. Monitor with Verbose Mode

```python
verbose=True  # See progress and diagnostics
```

### 5. Use Reproducible Seeds

```python
random_state=42  # For reproducibility
```

### 6. Validate with Ensemble Mode

```python
# For production, use ensemble for robustness
n_ensemble=5
ensemble_strategy='voting'
ensemble_threshold=0.6
```

### 7. Consider Pre-filtering for Large Feature Sets

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# For 1000+ features, pre-filter first
rec = (
    recipe(data, "y ~ .")
    .step_select_corr(threshold=0.1, outcome='y')  # Remove low-correlation features
    .step_select_genetic_algorithm(...)  # GA on remaining
)
```

---

## Practical Scenarios

This section provides complete, production-ready configurations for common real-world use cases.

### Scenario 1: Time Series Forecasting (Sales Prediction)

**Problem:** Select features for a sales forecasting model with 50+ lag features and calendar variables.

```python title="Illustrative: NameError. NameError: name 'sales_data' is not defined"
from py_recipes import recipe
from py_recipes.steps import step_select_genetic_algorithm  # step_lag is a Recipe method
from py_parsnip import linear_reg

# Create recipe with lag features and GA selection
rec = (
    recipe(sales_data, "sales ~ .")
    .step_lag(["price", "promotions"], lags=[1, 7, 14, 28])  # Creates lag_* features
    .step_select_genetic_algorithm(
        outcome='sales',
        model=linear_reg(),
        metric='mape',
        maximize=False,

        # Time series specific
        cv_type='blocked',
        cv_gap=7,           # 7-day forecast horizon
        cv_folds=5,

        # Feature constraints
        mandatory_features=['price_lag1', 'promotions_lag1'],  # Always include recent
        top_n=15,           # Select best 15 features

        # GA settings
        population_size=50,
        generations=100,
        warm_start='importance',

        # Robustness
        n_ensemble=5,
        ensemble_strategy='voting',
        ensemble_threshold=0.6,

        random_state=42,
        verbose=True,
        n_jobs=-1
    )
)
```

**Key considerations:**
- Use `cv_type='blocked'` with gap matching forecast horizon
- Include recent lags as mandatory features
- Ensemble mode reduces variance in feature selection

### Scenario 2: Financial Credit Risk Model (Regulatory Requirements)

**Problem:** Build an interpretable credit scoring model with strict statistical requirements for regulatory compliance.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(credit_data, "default ~ .").step_select_genetic_algorithm(
    outcome='default',
    model=linear_reg(),  # Logistic would be better for production
    metric='auc_roc',
    maximize=True,

    # Strict statistical constraints
    constraints={
        'p_value': {
            'max': 0.05,
            'method': 'bonferroni'  # Conservative correction
        },
        'vif': {
            'max': 5.0,
            'exclude_if_exceeded': True  # Hard constraint
        },
        'coef_stability': {
            'min': 0.8,
            'method': 'correlation',
            'cv_folds': 5
        },
        'effect_size': {
            'min': 0.02,
            'method': 'cohens_f2'
        }
    },

    # Forbidden features (fairness)
    forbidden_features=['gender', 'race', 'zip_code', 'age'],

    # Feature limits
    max_features=15,      # Regulatory: model must be interpretable

    # Constraint relaxation (if no feasible solution)
    relax_constraints_after=100,
    relaxation_rate=0.02,

    # GA settings
    population_size=100,
    generations=200,
    cv_folds=10,          # More folds for stable estimates
    cv_type='kfold',      # Cross-sectional data, not time series

    # High confidence
    n_ensemble=10,
    ensemble_strategy='voting',
    ensemble_threshold=0.8,  # 80% agreement required

    random_state=42,
    verbose=True
)
```

**Key considerations:**
- Use Bonferroni correction for conservative p-values
- VIF constraint prevents multicollinearity
- Coefficient stability ensures robust features
- Forbidden features for fairness compliance
- High ensemble threshold for regulatory confidence

### Scenario 3: Manufacturing Sensor Optimization (Cost-Constrained)

**Problem:** Select sensors for predictive maintenance with budget constraints.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Define sensor costs
sensor_costs = {
    'temperature_basic': 50,
    'temperature_precision': 500,
    'vibration_accelerometer': 1000,
    'vibration_piezo': 2000,
    'acoustic_microphone': 200,
    'acoustic_ultrasonic': 3000,
    'current_sensor': 100,
    'oil_particle_counter': 5000,
    'thermal_camera': 10000
}

rec = recipe(sensor_data, "failure ~ .").step_select_genetic_algorithm(
    outcome='failure',
    model=rand_forest(n_estimators=50),  # Captures sensor interactions
    metric='f1',
    maximize=True,

    # Cost optimization with NSGA-II
    use_nsga2=True,
    nsga2_objectives=['performance', 'cost'],  # Optimize both
    nsga2_selection_method='knee_point',       # Best trade-off
    feature_costs=sensor_costs,

    # Budget constraint
    max_total_cost=15000,  # $15,000 budget

    # Time series CV for maintenance data
    cv_type='timeseries',
    cv_folds=5,

    # NSGA-II settings
    population_size=100,  # Must be even
    generations=150,

    random_state=42,
    verbose=True,
    n_jobs=-1
)
```

**Key considerations:**
- NSGA-II balances performance vs cost
- `max_total_cost` enforces budget constraint
- Knee point selection finds optimal trade-off
- Tree-based model captures sensor interactions

### Scenario 4: High-Dimensional Genomics Data

**Problem:** Select predictive genes from 10,000+ gene expression features.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
from py_recipes.steps import step_select_genetic_algorithm  # step_select_corr is a Recipe method

# Two-stage selection for high dimensionality
rec = (
    recipe(gene_data, "disease ~ .")
    # Stage 1: Pre-filter to reduce dimensionality
    .step_select_corr(outcome='disease', threshold=0.1)  # Keep correlated genes
    # Stage 2: GA on remaining features
    .step_select_genetic_algorithm(
        outcome='disease',
        model=rand_forest(n_estimators=50),
        metric='auc_roc',
        maximize=True,

        # Sparse solution expected
        initial_selection_rate=0.1,  # Start sparse
        min_features=5,
        max_features=50,
        sparsity_weight=0.02,        # Prefer fewer genes

        # GA settings for complex landscape
        population_size=150,
        generations=200,

        # Adaptive for complex problem
        adaptive_mutation=True,
        adaptive_crossover=True,
        maintain_diversity=True,
        diversity_threshold=0.3,

        # Convergence
        convergence_threshold=1e-5,
        convergence_patience=20,

        # Reproducibility
        random_state=42,
        cv_type='kfold',  # Cross-sectional patient data
        cv_folds=5,

        n_jobs=-1,
        verbose=True
    )
)
```

**Key considerations:**
- Two-stage selection for high dimensionality
- Sparse initialization when few features expected
- Adaptive operators for complex fitness landscapes
- Diversity maintenance prevents premature convergence

### Scenario 5: Quick Exploration (Prototyping)

**Problem:** Rapidly explore which features matter without extensive computation.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
# Fast prototype configuration
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),  # Fastest model
    metric='rmse',

    # Quick settings
    population_size=20,
    generations=30,
    cv_folds=3,

    # Early stopping
    convergence_patience=5,

    # No ensemble (single run)
    n_ensemble=1,

    random_state=42,
    verbose=True
)

# Runs in ~1 minute for 100 features, 1000 samples
```

**Key considerations:**
- Small population and few generations
- Fewer CV folds
- No ensemble (faster but less stable)
- Good for initial exploration, not production

### Scenario 6: Production Pipeline with Full Validation

**Problem:** Build a robust, validated feature selection for production deployment.

```python title="Illustrative: NameError. NameError: name 'recipe' is not defined"
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome='y',
    model=linear_reg(),
    metric='rmse',
    maximize=False,

    # Statistical validation
    constraints={
        'p_value': {'max': 0.05, 'method': 'fdr_bh'},
        'vif': {'max': 10.0, 'exclude_if_exceeded': True},
        'coef_stability': {'min': 0.7, 'method': 'correlation'},
        'outcome_correlation': {'min': 0.05, 'method': 'spearman'}
    },

    # Feature limits
    top_n=20,
    min_features=5,

    # Thorough search
    population_size=100,
    generations=150,

    # Time series awareness
    cv_type='timeseries',
    cv_folds=5,

    # Full adaptive suite
    adaptive_mutation=True,
    adaptive_crossover=True,
    maintain_diversity=True,

    # Warm start for efficiency
    warm_start='importance',

    # Maximum robustness
    n_ensemble=10,
    ensemble_strategy='voting',
    ensemble_threshold=0.7,

    # Performance
    cache_fitness=True,
    n_jobs=-1,

    random_state=42,
    verbose=True
)
```

**Key considerations:**
- Multiple statistical constraints
- Large ensemble with high threshold
- Full adaptive operators
- Warm start for efficiency
- Comprehensive settings for production reliability

---

## Related Guides

**Core References:**
- [COMPLETE_RECIPE_REFERENCE.md](./COMPLETE_RECIPE_REFERENCE.md) - All 184 recipe step methods
- [COMPLETE_MODEL_REFERENCE.md](./COMPLETE_MODEL_REFERENCE.md) - 78 model spec files
- [COMPLETE_WORKFLOW_REFERENCE.md](./COMPLETE_WORKFLOW_REFERENCE.md) - Workflow composition

**Feature Selection:**
- Step selection methods: `step_boruta`, `step_rfe`, `step_select_permutation`, `step_select_shap`
- Causal selection: `step_select_pcmci`, `step_select_granger`, `step_select_varlingam`

**Tuning:**
- [COMPLETE_TUNING_REFERENCE.md](./COMPLETE_TUNING_REFERENCE.md) - Hyperparameter tuning

**Troubleshooting:**
- [TROUBLESHOOTING_GUIDE.md](./TROUBLESHOOTING_GUIDE.md) - Common issues and solutions

---

## Summary Statistics

**Genetic Algorithm Features:**
- 60+ configurable parameters
- 5 statistical constraint types
- 3 NSGA-II objectives
- NSGA-III for many-objective (4+) optimization
- 4 ensemble strategies
- 4 island model migration topologies
- 5 feature screening methods
- Multi-fidelity CV evaluation (2-5× speedup)
- 3 CV types
- 3 crossover methods
- 3 selection methods
- 3 warm start strategies

**Code References:**
- Implementation: `py_recipes/steps/genetic_selection.py`
- NSGA-II/NSGA-III: `py_recipes/utils/nsga2.py`
- Island Model: `py_recipes/utils/genetic_algorithm.py`
- Feature Screening: `py_recipes/utils/model_fitness.py`
- Multi-fidelity: `py_recipes/utils/model_fitness.py`
- Tests: `tests/test_recipes/test_genetic_selection.py`

---

**End of Guide** | *Genetic Algorithm Feature Selection Reference* | py-tidymodels v1.1.0
