# Genetic Algorithm Feature Selection

**See also:** textbook Chapter 73 compares the genetic algorithm with the other embedded selectors.

py-tidymodels provides a powerful genetic algorithm (GA) framework for feature selection that optimizes model performance while satisfying optional statistical constraints. The implementation supports single-objective optimization, multi-objective optimization via NSGA-II, and ensemble mode for robust selection.

## Overview

Genetic algorithm feature selection treats feature subsets as chromosomes in an evolutionary process:

1. **Population**: Each individual is a binary vector indicating which features are selected
2. **Fitness**: Evaluated via cross-validated model performance
3. **Evolution**: Selection, crossover, and mutation produce new generations
4. **Convergence**: The best solution is returned after convergence or max generations

**Advantages over greedy methods:**

* Explores the feature space more broadly than stepwise or greedy search
* Can find feature combinations that interact synergistically
* Supports statistical constraints as soft penalties
* Multi-objective optimization finds Pareto-optimal trade-offs

## Basic Usage

### Single-Objective Optimization

The simplest usage optimizes a single metric (e.g., RMSE):

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(8)})
train_data["y"] = 1.5 * train_data["x0"] - 0.8 * train_data["x1"] + rng.normal(scale=0.2, size=n)
test_data = train_data.copy()

# A production search uses a larger population and more generations.
rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    top_n=4,
    population_size=6,
    generations=2,
    cv_folds=2,
    cv_type="kfold",
    random_state=42,
)
rec_prepped = rec.prep(train_data)
train_baked = rec_prepped.bake(train_data)
test_baked = rec_prepped.bake(test_data)
print(train_baked.shape, test_baked.shape)
```

### Let the GA Determine Feature Count

Omit `top_n` to let the GA find the optimal number of features:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(8)})
train_data["y"] = train_data["x0"] + 0.4 * train_data["x1"] + rng.normal(scale=0.2, size=n)

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    min_features=2,
    max_features=5,
    population_size=6,
    generations=2,
    cv_folds=2,
    cv_type="kfold",
    random_state=0,
)
rec_prepped = rec.prep(train_data)
train_baked = rec_prepped.bake(train_data)
print(train_baked.columns.tolist())
```

## Metrics and Optimization Direction

Built-in metrics include both regression and classification options:

```python
from py_recipes import recipe
from py_parsnip import linear_reg, boost_tree

# Minimize RMSE (default)
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        maximize=False  # Minimize
    )
)

# Maximize R-squared
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='r_squared',
        maximize=True  # Maximize
    )
)

# Custom metric function
def weighted_mae(y_true, y_pred):
    weights = 1.0 / (1.0 + abs(y_true))
    return (weights * abs(y_true - y_pred)).mean()

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric=weighted_mae,
        maximize=False
    )
)
```

**Available built-in metrics:**

* **Regression**: `'rmse'`, `'mae'`, `'mape'`, `'smape'`, `'r_squared'`, `'adjusted_r_squared'`
* **Classification**: `'accuracy'`, `'f1'`, `'precision'`, `'recall'`, `'auc_roc'`, `'log_loss'`, `'brier_score'`

## Statistical Constraints

Constraints are implemented as soft penalties. The GA penalizes solutions that violate constraints but may still select them if the performance benefit outweighs the penalty.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = 1.2 * train_data["x0"] - 0.5 * train_data["x1"] + rng.normal(scale=0.2, size=n)

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    top_n=3,
    constraints={
        "p_value": {"max": 0.05, "method": "bonferroni"},
        "vif": {"max": 5.0, "exclude_if_exceeded": True},
        "outcome_correlation": {"min": 0.1, "method": "spearman"},
    },
    population_size=6,
    generations=2,
    cv_folds=2,
    cv_type="kfold",
    random_state=0,
)
rec_prepped = rec.prep(train_data)
print(rec_prepped.bake(train_data).columns.tolist())
```

**Available constraints:**

* `'p_value'`: P-value significance. Methods: `'bonferroni'`, `'fdr_bh'`, `'none'`.
* `'coef_stability'`: Coefficient stability across CV folds. Methods: `'correlation'`, `'cv'`.
* `'vif'`: VIF multicollinearity threshold.
* `'effect_size'`: Minimum effect size. Methods: `'cohens_f2'`.
* `'outcome_correlation'`: Minimum correlation with outcome. Methods: `'pearson'`, `'spearman'`, `'kendall'`.

### Constraint Relaxation

If constraints are too strict for convergence, you can relax them over time:

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        constraints={
            'p_value': {'max': 0.05},
            'vif': {'max': 5.0}
        },
        relax_constraints_after=50,  # Start relaxing after 50 generations
        relaxation_rate=0.05,        # 5% relaxation per generation
        generations=200
    )
)
```

## Multi-Objective Optimization (NSGA-II)

NSGA-II finds Pareto-optimal solutions trading off multiple objectives simultaneously:

### Basic Multi-Objective

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = train_data["x0"] + 0.3 * train_data["x1"] + rng.normal(scale=0.2, size=n)

# NSGA-II needs an even population. A production search uses a larger one.
rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    use_nsga2=True,
    nsga2_objectives=["performance", "sparsity"],
    nsga2_selection_method="knee_point",
    population_size=6,
    generations=2,
    cv_folds=2,
    cv_type="kfold",
    random_state=0,
)
rec_prepped = rec.prep(train_data)
train_baked = rec_prepped.bake(train_data)
print(train_baked.columns.tolist())
```

### Three-Objective Optimization with Costs

```python
from py_recipes import recipe
from py_parsnip import linear_reg

# Trade off performance, sparsity, and feature acquisition cost
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        use_nsga2=True,
        nsga2_objectives=['performance', 'sparsity', 'cost'],
        nsga2_selection_method='knee_point',
        feature_costs={
            'expensive_feature': 10.0,
            'cheap_feature': 1.0,
            'medium_feature': 5.0
        },
        population_size=50,
        generations=100
    )
)
```

### Pareto Front Selection Methods

```python
from py_recipes import recipe
from py_parsnip import linear_reg

# Knee point: best trade-off between objectives
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y', model=linear_reg(), metric='rmse',
        use_nsga2=True,
        nsga2_selection_method='knee_point'
    )
)

# Fewest features from Pareto front
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y', model=linear_reg(), metric='rmse',
        use_nsga2=True,
        nsga2_selection_method='min_features'
    )
)

# Best performance from Pareto front
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y', model=linear_reg(), metric='rmse',
        use_nsga2=True,
        nsga2_selection_method='best_performance'
    )
)

# Select by index on Pareto front
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y', model=linear_reg(), metric='rmse',
        use_nsga2=True,
        nsga2_selection_method='index',
        nsga2_selection_index=2
    )
)
```

### Visualizing the Pareto Front

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = train_data["x0"] - 0.4 * train_data["x2"] + rng.normal(scale=0.2, size=n)

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    use_nsga2=True,
    nsga2_objectives=["performance", "sparsity"],
    population_size=6,
    generations=2,
    cv_folds=2,
    cv_type="kfold",
    random_state=42,
)
rec_prepped = rec.prep(train_data)
ga_step = rec_prepped.steps[-1]
fig = ga_step.plot_pareto_front()
print(type(fig).__name__)
plt.close(fig)
```

## GA Configuration Options

### Population and Generations

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        population_size=100,       # Larger population = more diversity
        generations=200,           # More generations = longer search
        mutation_rate=0.1,         # Probability of bit-flip per gene
        crossover_rate=0.8,        # Probability of crossover
        elitism=0.1,              # Top 10% preserved unchanged
        tournament_size=3,         # Tournament selection pressure
        random_state=42
    )
)
```

### Crossover and Selection Methods

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        # Crossover method: 'single_point', 'two_point', 'uniform'
        crossover_method='two_point',
        # Parent selection: 'tournament', 'roulette', 'rank'
        selection_method='tournament',
        tournament_size=5
    )
)
```

### Adaptive Rates

Dynamically adjust mutation and crossover rates based on population diversity:

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        adaptive_mutation=True,     # Auto-adjust mutation rate
        adaptive_crossover=True,    # Auto-adjust crossover rate
        maintain_diversity=True,    # Use fitness sharing
        diversity_threshold=0.3,    # Minimum population diversity
        fitness_sharing_sigma=0.5   # Niche radius
    )
)
```

### Early Stopping

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        convergence_threshold=1e-4,  # Minimum fitness improvement
        convergence_patience=10,     # Generations without improvement
        generations=500              # Max generations (may stop early)
    )
)
```

### Warm Starting

Seed the initial population with good starting points:

```python
from py_recipes import recipe
from py_parsnip import linear_reg

# Seed with high-importance features
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        warm_start='importance'  # Seed from feature importances
    )
)

# Seed with low inter-correlation features
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        warm_start='low_correlation'
    )
)
```

## Cross-Validation Options

```python
from py_recipes import recipe
from py_parsnip import linear_reg

# Time series CV (default, prevents temporal leakage)
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        cv_folds=5,
        cv_type='timeseries'  # Default
    )
)

# Blocked time series CV with gap
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        cv_folds=5,
        cv_type='blocked',
        cv_gap=10  # 10-sample gap between train and test
    )
)

# Standard k-fold (only for non-time-series data)
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        cv_folds=5,
        cv_type='kfold'
    )
)
```

## Feature Constraints

### Mandatory and Forbidden Features

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        mandatory_features=['gdp', 'inflation'],  # Always include
        forbidden_features=['temp_id', 'debug_col'],  # Never include
        top_n=10
    )
)
```

### Feature Costs

Assign costs to features (e.g., data acquisition cost, computational cost):

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        feature_costs={
            'satellite_data': 100.0,
            'survey_data': 50.0,
            'public_data': 1.0
        },
        max_total_cost=200.0,  # Budget constraint
        cost_weight=0.1        # Weight for cost penalty in fitness
    )
)
```

### Sparsity Preference

Add a penalty for selecting more features:

```python
from py_recipes import recipe
from py_parsnip import linear_reg

rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        sparsity_weight=0.1  # Prefer fewer features
    )
)
```

## Ensemble Mode

Run multiple GA instances with different random seeds and combine results for more robust selection:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = train_data["x0"] + 0.5 * train_data["x1"] + rng.normal(scale=0.2, size=n)

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    n_ensemble=2,
    ensemble_strategy="voting",
    ensemble_threshold=0.5,
    population_size=4,
    generations=1,
    cv_folds=2,
    cv_type="kfold",
    random_state=42,
)
rec_prepped = rec.prep(train_data)
train_baked = rec_prepped.bake(train_data)
print(train_baked.columns.tolist())
```

**Ensemble strategies:**

* `'voting'` / `'frequency'`: Select features appearing in >= threshold proportion of runs (default)
* `'union'`: Select features appearing in any run
* `'intersection'`: Select only features appearing in all runs

!!! note

    Ensemble mode is incompatible with NSGA-II (`use_nsga2=True`). Use one or the other.
## NaN Handling

```python
from py_recipes import recipe
from py_parsnip import linear_reg

# Raise error on NaN (default, safest)
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        nan_handling='error'
    )
)

# Drop rows with NaN
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        nan_handling='drop'
    )
)

# Impute NaN with column medians
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        nan_handling='impute'
    )
)
```

## Parallel Processing

```python
from py_recipes import recipe
from py_parsnip import linear_reg

# Use all CPU cores for fitness evaluation
rec = (
    recipe()
    .step_select_genetic_algorithm(
        outcome='y',
        model=linear_reg(),
        metric='rmse',
        n_jobs=-1,            # All cores
        cache_fitness=True,   # Cache duplicate evaluations (default)
        population_size=100,
        generations=200
    )
)
```

## Visualizing Results

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 36
train_data = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
train_data["y"] = train_data["x0"] + rng.normal(scale=0.2, size=n)

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    population_size=6,
    generations=2,
    cv_folds=2,
    cv_type="kfold",
    random_state=42,
)
rec_prepped = rec.prep(train_data)
ga_step = rec_prepped.steps[-1]
fig = ga_step.plot_convergence()
plt.close(fig)
print("Selected features:", ga_step._selected_features)
print("Final fitness:", ga_step._final_fitness)
print("Converged early:", ga_step._converged)
print("GA history length:", len(ga_step._ga_history))
```

## Complete Example

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 36
p = 8
train = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(p)})
train["y"] = (
    3 * train["x0"]
    - 2 * train["x1"]
    + 1.5 * train["x2"]
    + rng.normal(scale=0.3, size=n)
)
test = train.copy()

rec = recipe().step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    maximize=False,
    top_n=4,
    constraints={
        "p_value": {"max": 0.05, "method": "bonferroni"},
        "vif": {"max": 5.0},
    },
    population_size=6,
    generations=2,
    cv_type="kfold",
    cv_folds=2,
    random_state=42,
)
rec_prepped = rec.prep(train)
train_selected = rec_prepped.bake(train)
test_selected = rec_prepped.bake(test)
print(f"Selected {train_selected.shape[1] - 1} features from {p} candidates")

fit = workflow().add_formula("y ~ .").add_model(linear_reg()).fit(train_selected)
fit = fit.evaluate(test_selected, inplace=True)
outputs, coefs, stats = fit.extract_outputs()
rmse = stats.loc[stats["metric"] == "rmse", "value"].iloc[0]
r2 = stats.loc[stats["metric"] == "r_squared", "value"].iloc[0]
print(f"RMSE: {rmse:.4f}")
print(f"R-squared: {r2:.4f}")
```

## Parameter Reference

**Core Parameters:**

* `outcome` (str): Name of outcome variable.
* `model`: Parsnip model specification for fitness evaluation.
* `metric` (str or callable, default='rmse'): Metric to optimize.
* `maximize` (bool, default=False): Whether to maximize the metric.
* `top_n` (int, optional): Exact number of features to select.
* `min_features` (int, default=1): Minimum features.
* `max_features` (int, optional): Maximum features.
* `columns` (optional): Which columns to consider.

**GA Parameters:**

* `population_size` (int, default=50): Population size (must be even for NSGA-II).
* `generations` (int, default=100): Maximum generations.
* `mutation_rate` (float, default=0.1): Mutation probability per gene.
* `crossover_rate` (float, default=0.8): Crossover probability.
* `elitism` (float, default=0.1): Proportion preserved unchanged.
* `tournament_size` (int, default=3): Tournament selection size.
* `crossover_method` (str, default='single_point'): `'single_point'`, `'two_point'`, or `'uniform'`.
* `selection_method` (str, default='tournament'): `'tournament'`, `'roulette'`, or `'rank'`.
* `initial_selection_rate` (float, default=0.5): Initial probability of feature selection.

**CV Parameters:**

* `cv_folds` (int, default=5): Number of CV folds.
* `cv_type` (str, default='timeseries'): CV type -- `'timeseries'`, `'blocked'`, or `'kfold'`.
* `cv_gap` (int, default=0): Gap for blocked CV.

**Convergence Parameters:**

* `convergence_threshold` (float, default=1e-4): Minimum fitness improvement.
* `convergence_patience` (int, default=10): Generations without improvement before stopping.

**NSGA-II Parameters:**

* `use_nsga2` (bool, default=False): Enable multi-objective optimization.
* `nsga2_objectives` (list, default=['performance', 'sparsity']): Objectives to optimize.
* `nsga2_selection_method` (str, default='knee_point'): How to pick from Pareto front.
* `nsga2_selection_index` (int, default=0): Index for `'index'` selection method.

**Ensemble Parameters:**

* `n_ensemble` (int, default=1): Number of GA runs.
* `ensemble_strategy` (str, default='voting'): `'voting'`, `'frequency'`, `'union'`, `'intersection'`.
* `ensemble_threshold` (float, default=0.5): Threshold for voting strategies.

**Other Parameters:**

* `constraints` (dict, default={}): Statistical constraints.
* `mandatory_features` (list, default=[]): Always included features.
* `forbidden_features` (list, default=[]): Never included features.
* `feature_costs` (dict, default={}): Per-feature costs.
* `warm_start` (None, str, or ndarray): Initial population seeding.
* `nan_handling` (str, default='error'): NaN handling -- `'error'`, `'drop'`, `'impute'`.
* `n_jobs` (int, default=1): Parallel jobs (-1 = all cores).
* `cache_fitness` (bool, default=True): Cache duplicate fitness evaluations.
* `verbose` (bool, default=False): Print progress.
* `random_state` (int, optional): Random seed.

## Next Steps

* [supervised feature selection](supervised_feature_selection.md) -- Supervised feature selection methods
* [causal feature selection](causal_feature_selection.md) -- Causal feature selection methods
* [recipes](recipes.md) -- Complete recipe guide
* [tuning](tuning.md) -- Hyperparameter tuning guide
