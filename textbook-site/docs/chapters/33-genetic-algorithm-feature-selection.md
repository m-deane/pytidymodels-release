# Chapter 78: Genetic Algorithm Feature Selection

> **See also:** [Chapter 73](154-embedded-and-search-selectors.md) puts the genetic algorithm next to the other embedded and search selectors, and [Chapter 69](150-feature-selection-deep-dive-catalogue.md) has the full catalogue.

When-to-use vs filters / wrappers / RL-GA: [Chapter 68](47-feature-selection-playbook.md). `tune_genetic` tunes hyperparameters and stays in Chapter 22; it does not search masks.

![Style A: chromosome mask → CV fitness → next generation → keep the best mask. This is not tune_genetic.](../images/style-a/sa_ch33_ga_loop.png)

## Learning Objectives

- Understand how genetic algorithms encode feature selection as a combinatorial optimization problem
- Configure `step_select_genetic_algorithm` with appropriate GA operators, population sizes, and convergence settings
- Apply statistical constraints (VIF, p-value, coefficient stability, effect size) as soft penalties during evolution
- Use NSGA-II multi-objective optimization to balance performance against sparsity and cost
- Seed the initial population with warm-start strategies for faster convergence
- Combine multiple GA runs with ensemble mode for stable feature selection
- Tune GA hyperparameters --- mutation rate, crossover method, selection pressure --- for different problem types

## Why Genetic Algorithms for Feature Selection?

Chapter 77 introduced py-tidymodels' feature selection toolkit: statistical filters like `step_vif`, supervised methods like `step_select_shap` and `step_boruta`, and causal methods like `step_select_granger`. Each of these evaluates features individually or in a fixed order. None of them directly searches the combinatorial space of feature subsets.

The genetic algorithm (GA) takes a fundamentally different approach. Given *p* candidate features, there are 2^*p* possible subsets. A GA explores this space by evolving a population of candidate solutions --- each one a binary mask indicating which features are included --- using the same operators that drive biological evolution: selection, crossover, and mutation.

This matters because feature interactions can be powerful: two features that are individually weak may be highly informative together. A GA can discover these joint effects because it evaluates complete feature subsets and never scores features in isolation.

The trade-off is computational cost. Every fitness evaluation requires fitting a model and scoring it via cross-validation. A GA with 50 individuals running for 100 generations performs 5,000 model fits (minus cache hits). The rest of this chapter shows how to make that investment worthwhile --- and how to control the cost.

> **Not hyperparameter search.** `tune_genetic` / `control_genetic` (Chapter 22) evolves **model hyperparameters**, not feature masks. Same vocabulary; different object. This chapter is only `step_select_genetic_algorithm`.

## The Basics

### Encoding: Binary Chromosomes

Each individual in the GA population is a binary chromosome of length *p*, where *p* is the number of candidate features. Gene *i* is 1 if feature *i* is included, 0 if excluded:

```
Features:     [price, sqft, bedrooms, age, garage, pool]
Chromosome:   [  1,    1,      0,      1,    0,     1  ]
Selected:      price, sqft,         age,          pool
```

### Fitness: Cross-Validated Model Performance

The fitness of a chromosome is the cross-validated performance of the specified model trained on only the selected features. The GA minimizes (or maximizes) this metric across generations.

### A Minimal Example

The examples below use a seeded frame of 24 numeric predictors. Four of them drive `price`, and `x24` is a noisy copy of `x1`. The last 80 rows are held out.

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe
from py_parsnip.models.linear_reg import linear_reg

rng = np.random.default_rng(42)
n = 400
data = pd.DataFrame(rng.normal(size=(n, 24)), columns=[f"x{i}" for i in range(1, 25)])
data["x24"] = 0.9 * data["x1"] + rng.normal(scale=0.3, size=n)   # near-copy of x1
data["price"] = (3 * data["x1"] - 2 * data["x2"] + 1.5 * data["x3"] + data["x4"]
                 + rng.normal(scale=1.0, size=n))
train, test = data.iloc[:320], data.iloc[320:]

rec = (
    recipe(train, "price ~ .")
    .step_select_genetic_algorithm(
        outcome="price",
        model=linear_reg(),
        metric="rmse",
        maximize=False,
        population_size=50,
        generations=100,
        random_state=42,
    )
)

prepped = rec.prep(train)
baked = prepped.bake(test)
print(f"Selected {len(baked.columns) - 1} features from {len(train.columns) - 1}")
print(prepped.steps[-1]._selected_features)
```

```text
Selected 10 features from 24
['x1', 'x2', 'x3', 'x4', 'x7', 'x10', 'x14', 'x15', 'x21', 'x22']
```

The four true drivers are all in the set, along with six noise columns that a 5-fold cross-validated RMSE cannot tell apart from zero. `x24` was dropped. The GA ran with 50 individuals for up to 100 generations (it stopped early, as the inspection section below shows), evaluating each feature subset by fitting a linear regression and computing RMSE via 5-fold time series cross-validation. The result is a recipe step that, when baked, retains only the features the GA selected.

```mermaid
graph TD
    POP[Initial Population<br/>Random chromosomes] --> EVAL[Fitness Evaluation<br/>CV RMSE per chromosome]
    EVAL --> SEL[Selection<br/>Tournament / Roulette]
    SEL --> CROSS[Crossover<br/>Combine parents]
    CROSS --> MUT[Mutation<br/>Random bit flips]
    MUT --> ELITE[Elitism<br/>Keep top N]
    ELITE --> |Next Generation| EVAL
    ELITE --> |Converged?| BEST[Best Chromosome<br/>Selected Features]
    style POP fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style EVAL fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style BEST fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

## GA Operators in Depth

The GA evolves the population through three operators applied each generation: selection, crossover, and mutation. py-tidymodels implements multiple variants of each.

### Selection: Choosing Parents

Selection determines which individuals reproduce. Higher-fitness individuals should be selected more often, but not exclusively --- maintaining diversity prevents premature convergence.

```python
# Tournament selection (default) --- fast, tunable pressure
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    selection_method="tournament",
    tournament_size=3,   # Higher = more pressure toward best individuals
    ...
)
```

Four selection methods are available:

| Method | How It Works | Selection Pressure | Best For |
|--------|-------------|-------------------|----------|
| `"tournament"` | Pick *k* random individuals, keep the best | Controlled by `tournament_size` | Most problems (default) |
| `"roulette"` | Probability proportional to fitness | High (dominated by top individuals) | Small populations |
| `"rank"` | Probability proportional to rank, not raw fitness | Moderate, scale-independent | Mixed-quality populations |
| `"sus"` | Evenly-spaced pointers on fitness wheel | Low bias, low variance | Ensemble mode |

![Selection Pressure: Fitness Distribution Shift](../images/ch33_selection.png)

The paired histograms show the fitness distribution before and after tournament selection (k=3). Before selection (blue), fitness values are spread across a wide range with a low mean. After selection (green), the distribution shifts right --- higher-fitness individuals are selected more frequently, increasing the mean while preserving some diversity. This selective pressure drives the population toward better solutions each generation.

**Tournament selection** is the default because it is fast, easy to tune (just change `tournament_size`), and works well across problem types. Increasing `tournament_size` from 3 to 5 increases selection pressure --- good individuals are chosen more often --- which speeds convergence but reduces diversity.

**Stochastic Universal Sampling (SUS)** deserves special mention. Unlike roulette, which draws each parent independently (potentially picking the same individual repeatedly), SUS uses a single random starting point and evenly-spaced pointers. This guarantees low selection bias and low variance, making it particularly useful in ensemble mode where you want each run to produce slightly different but high-quality solutions.

### Crossover: Combining Parents

Crossover combines two parent chromosomes to produce offspring. It is the primary exploration operator --- it creates new feature subsets by mixing parts of two good solutions.

```python
# Two-point crossover --- better for longer chromosomes
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    crossover_method="two_point",
    crossover_rate=0.8,  # 80% of parent pairs undergo crossover
    ...
)
```

Three crossover operators are available:

**Single-point crossover** (default): Choose a random split point. Offspring 1 gets the left segment from parent 1 and the right segment from parent 2. Offspring 2 gets the reverse.

```
Parent 1: [1 1 0 | 1 0 1]    Offspring 1: [1 1 0 | 0 1 0]
Parent 2: [0 0 1 | 0 1 0]    Offspring 2: [0 0 1 | 1 0 1]
                ^                                   ^
           split point                         split point
```

**Two-point crossover**: Choose two split points. The middle segment is swapped. This produces more recombination than single-point, which is beneficial for longer chromosomes (more features).

```
Parent 1: [1 | 1 0 1 | 0 1]    Offspring 1: [1 | 0 1 0 | 0 1]
Parent 2: [0 | 0 1 0 | 1 0]    Offspring 2: [0 | 1 0 1 | 1 0]
              ^       ^                         ^       ^
```

**Uniform crossover**: Each gene is independently drawn from either parent with equal probability. This produces maximum recombination but can disrupt beneficial gene combinations (features that work well together).

**Which to choose?** Single-point is the safe default. Use two-point for problems with 30+ features. Use uniform when you want aggressive exploration and suspect that feature interactions are not positional (i.e., which features matter is independent of their column order).

![GA Crossover Operators](../images/ch33_crossover.png)

The three panels illustrate the crossover operators. **Single-point**: a red dashed line marks the split --- the child inherits the left segment from Parent A (green) and the right segment from Parent B (blue). **Two-point**: two split points define a middle segment that is swapped between parents, producing more recombination. **Uniform**: each gene is independently drawn from either parent, producing maximum mixing but potentially disrupting beneficial gene combinations.

### Mutation: Random Perturbation

Mutation flips individual genes (0 → 1 or 1 → 0) with probability `mutation_rate`. It is the exploration operator that prevents the population from losing diversity.

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    mutation_rate=0.1,  # 10% chance of flipping each gene
    ...
)
```

A `mutation_rate` of 0.1 means each gene in each offspring has a 10% chance of being flipped. For a chromosome of length 20, this means roughly 2 genes flip per mutation event.

**Guidelines:**
- **0.01--0.05**: Low mutation. Good for fine-tuning when you are near the optimum.
- **0.05--0.15**: Moderate mutation (default range). Balances exploration and exploitation.
- **0.15--0.30**: High mutation. Useful when the population is converging too quickly or the fitness landscape has many local optima.

Mutation always respects mandatory and forbidden features --- these genes are never flipped.

### Elitism: Preserving the Best

Elitism copies the top fraction of the population unchanged into the next generation:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    elitism=0.1,  # Preserve top 10% of population
    ...
)
```

With `population_size=50` and `elitism=0.1`, the best 5 individuals survive to the next generation without modification. This guarantees that fitness never decreases across generations. Without elitism, crossover and mutation could destroy the current best solution.

## Cross-Validation Options

Every fitness evaluation trains a model and scores it via cross-validation. The `cv_type` parameter controls how folds are constructed:

```python
# Time series CV (default) --- expanding window, prevents data leakage
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    cv_type="timeseries",
    cv_folds=5,
    ...
)

# Blocked CV with gap --- for time series with autocorrelation
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    cv_type="blocked",
    cv_folds=5,
    cv_gap=10,  # 10 rows between train and test
    ...
)

# Standard k-fold --- for non-time-series data
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    cv_type="kfold",
    cv_folds=5,
    ...
)
```

| CV Type | Temporal Order | Leakage Prevention | Best For |
|---------|---------------|-------------------|----------|
| `"timeseries"` | Preserved (expanding window) | Yes | Time series data (default) |
| `"blocked"` | Preserved with gap | Yes, with buffer zone | Autocorrelated time series |
| `"kfold"` | Shuffled | No | Cross-sectional data |

The default is `"timeseries"` because py-tidymodels is designed for time series forecasting. Using k-fold CV on time series data causes temporal data leakage --- the model sees future data during training --- which inflates feature importance scores and leads to overfitting. Only use `"kfold"` when your data has no temporal structure.

## Controlling the Number of Features

### Let the GA Decide

By default, the GA decides how many features to select. The optimal chromosome might include 5 features or 50 --- whatever maximizes the fitness metric.

### `top_n`: Exact Feature Count

When you need exactly *N* features, set `top_n`:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    top_n=10,  # Always select exactly 10 features
    ...
)
```

How this works internally: the GA runs normally and finds the best chromosome (which might select, say, 18 features). Then a **drop-one ablation analysis** ranks the 18 features by their individual contribution to fitness --- removing the least impactful feature, re-evaluating, and repeating --- and keeps the top 10.

This ablation-based ranking is more accurate than simply picking the 10 features with the highest individual importance, because it accounts for feature interactions. A feature might be individually weak but critical when combined with others.

### `min_features` and `max_features`: Soft Bounds

For soft constraints on feature count without fixing an exact number:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    min_features=5,     # At least 5 features
    max_features=20,    # At most 20 features
    ...
)
```

`min_features` is enforced during initialization and mutation --- chromosomes always have at least this many genes set to 1. `max_features` is also enforced during mutation --- if a flip would exceed the limit, it is blocked.

### `sparsity_weight`: Penalizing Feature Count

For a smooth preference toward fewer features without a hard cap:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    sparsity_weight=0.01,  # Small penalty per feature
    ...
)
```

The fitness function becomes: `fitness = base_metric - sparsity_weight * n_selected_features`. This creates a soft incentive to drop features that provide marginal benefit.

## Mandatory and Forbidden Features

Domain knowledge often dictates that certain features must be included or excluded:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    mandatory_features=["price", "population"],  # Always include
    forbidden_features=["internal_id", "row_number"],  # Never include
    ...
)
```

**Mandatory features** have their genes permanently set to 1. They are included in every chromosome, every generation, and cannot be removed by crossover or mutation.

**Forbidden features** have their genes permanently set to 0. They are excluded from every chromosome and never evaluated.

This is implemented as a hard constraint and carries no penalty. The GA never wastes fitness evaluations on solutions that include forbidden features or exclude mandatory ones.

## Feature Costs

In production, not all features are free. Some require expensive API calls, sensor readings, or complex preprocessing. The GA can account for these costs:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    feature_costs={
        "satellite_imagery": 10.0,
        "weather_api": 5.0,
        "manual_survey": 20.0,
        "internal_metric": 0.1,
    },
    cost_weight=0.05,        # Weight cost in fitness function
    max_total_cost=50.0,     # Hard budget constraint
    ...
)
```

With `cost_weight > 0`, the fitness function becomes:

```
fitness = base_metric - cost_weight * total_cost_of_selected_features
```

The `max_total_cost` parameter adds a hard constraint: chromosomes exceeding the budget are heavily penalized.

Feature costs can also be used as a third NSGA-II objective (see the multi-objective section below).

## Statistical Constraints

The `constraints` parameter adds soft penalties that guide the GA toward statistically sound feature subsets. These are not hard filters --- the GA penalizes solutions that violate constraints but may still select them if the performance benefit outweighs the penalty.

### Available Constraint Types

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    constraints={
        # Multicollinearity: penalize high VIF
        "vif": {
            "max": 5.0,
            "exclude_if_exceeded": False,  # True for hard penalty
        },

        # Statistical significance: penalize high p-values
        "p_value": {
            "max": 0.05,
            "method": "bonferroni",  # "none", "bonferroni", or "fdr_bh"
        },

        # Coefficient stability: penalize unstable coefficients
        "coef_stability": {
            "min": 0.7,
            "method": "correlation",  # "correlation" or "cv"
            "cv_folds": 5,
        },

        # Effect size: penalize trivially small effects
        "effect_size": {
            "min": 0.1,
            "method": "cohens_f2",
        },

        # Outcome correlation: penalize features uncorrelated with outcome
        "outcome_correlation": {
            "min": 0.1,
            "method": "pearson",  # "pearson", "spearman", or "kendall"
        },
    },
    ...
)
```

### Constraint Details

**VIF (Variance Inflation Factor):** Penalizes feature subsets where predictors are highly correlated with each other. A VIF of 5 means a feature's variance is inflated 5x due to multicollinearity. Setting `"exclude_if_exceeded": True` imposes a very large penalty (effectively a hard constraint).

**P-value:** Fits the specified model on the selected features and checks whether each coefficient is statistically significant. The `"method"` parameter controls multiple testing correction:
- `"none"`: Raw p-values (liberal)
- `"bonferroni"`: Family-wise error rate correction (conservative)
- `"fdr_bh"`: Benjamini-Hochberg false discovery rate control (moderate)

**Coefficient stability:** Fits the model across CV folds and measures how much coefficients vary. The `"correlation"` method computes the correlation between coefficient vectors from different folds. The `"cv"` method computes the coefficient of variation. Stable coefficients (high correlation or low CV) indicate that the feature's effect is reliable and no fluke of the training data.

**Effect size:** Computes Cohen's *f*^2 for each feature and penalizes those with trivially small effects. Even a statistically significant feature can have a negligibly small effect size in practice.

**Outcome correlation:** Penalizes features that have low correlation with the outcome variable. This is a fast pre-screening heuristic --- if a feature is not even correlated with the outcome, it is unlikely to be useful.

### Constraint Relaxation

If constraints are too strict, the GA may fail to find good solutions. Constraint relaxation gradually reduces the penalty strength after a specified generation:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    constraints={"vif": {"max": 5.0}},
    relax_constraints_after=50,  # Start relaxing after generation 50
    relaxation_rate=0.05,        # Reduce penalty by 5% per generation
    ...
)
```

This lets the GA initially respect constraints tightly, then gradually explore solutions that might violate them if the performance benefit is substantial.

## Convergence and Early Stopping

The GA includes convergence detection to avoid wasting computation when the population has stopped improving:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    generations=200,
    convergence_threshold=1e-4,  # Minimum fitness improvement
    convergence_patience=10,     # Generations without improvement
    verbose=True,                # Print progress
    ...
)
```

The GA stops early when the best fitness has not improved by more than `convergence_threshold` for `convergence_patience` consecutive generations. With `verbose=True`, you see progress like:

```
Generation 1: best_fitness=1.234, avg_fitness=2.567, n_features=15
Generation 10: best_fitness=0.892, avg_fitness=1.234, n_features=12
...
Generation 47: converged after 10 generations without improvement
```

### Self-Adjusting Operators

When enabled, the mutation and crossover rates adjust themselves based on population state:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    adaptive_mutation=True,   # Adjust mutation rate automatically
    adaptive_crossover=True,  # Adjust crossover rate automatically
    ...
)
```

![Population Diversity: Fitness vs Similarity Across Generations](../images/ch33_diversity.png)

The scatter plot visualizes the evolution of the GA population across generations (color-coded from purple=early to yellow=late). Early generations show diverse solutions with low fitness (bottom-left). As evolution progresses, the population converges toward high fitness but reduced diversity (top-right). This trade-off between exploration and exploitation is the central tension in GA design --- fitness sharing and self-adjusting operators help maintain diversity.

**Self-adjusting mutation** follows the 1/5 success rule (Rechenberg): if fewer than 20% of offspring are better than their parents, increase the mutation rate (more exploration needed). If more than 20% are better, decrease it (exploitation is working).

**Self-adjusting crossover** adjusts the crossover rate based on population diversity. When diversity is high, lower crossover preserves good solutions. When diversity is low, higher crossover creates more variation.

### Fitness Sharing for Diversity

Fitness sharing prevents the population from converging to a single region of the search space:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    maintain_diversity=True,
    diversity_threshold=0.3,
    fitness_sharing_sigma=0.5,
    ...
)
```

The mechanism: if two individuals are similar (measured by Hamming distance between their chromosomes), their fitness is reduced. This discourages the population from clustering around a single solution and encourages exploring diverse regions. The `fitness_sharing_sigma` parameter controls the niche radius --- how close two individuals need to be before sharing kicks in.

## Warm Start Strategies

Instead of starting from a completely random population, warm starting seeds the initial population with informed guesses:

```python
# Seed with feature importance rankings
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    warm_start="importance",
    ...
)

# Seed with low inter-correlation features
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    warm_start="low_correlation",
    ...
)

# Seed with a custom chromosome
import numpy as np
seed = np.array([1, 1, 0, 1, 0, 0, 1, 1, 0, 1])  # Your best guess
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    warm_start=seed,
    ...
)
```

**`"importance"`**: Fits the specified model once, extracts feature importances, and creates chromosomes biased toward high-importance features. Good when you have a prior expectation about which features matter.

**`"low_correlation"`**: Analyzes the correlation matrix and creates chromosomes that prefer features with low inter-correlation. Good when multicollinearity is a concern.

**Custom array**: You provide binary chromosomes directly. Useful when you have results from a previous GA run, a domain expert's feature list, or another selection method's output.

In all cases, the seeded individuals replace only the first few members of the population. The rest are randomly generated, ensuring diversity.

## Multi-Objective Optimization with NSGA-II

Single-objective GAs target one thing: model performance. But in practice, you often want to simultaneously minimize error *and* minimize the number of features (or their cost). These objectives conflict --- more features generally improve performance, but at the cost of complexity.

NSGA-II (Non-dominated Sorting Genetic Algorithm II) handles multiple conflicting objectives by finding the **Pareto front**: the set of solutions where no objective can be improved without worsening another.

![Step plot of R squared against number of selected features for the Pareto front found by NSGA-II. R squared climbs from 0.44 with one feature to 0.93 with four features and then stays flat.](../images/ch33_nsga2_pareto.png)

*Pareto front from `step_select_genetic_algorithm(use_nsga2=True)` on the seeded 24-predictor frame from the minimal example (eight distinct non-dominated points, population 100, 200 generations). The plateau from four features onward is the signal that extra columns buy nothing.*

All points on the front are equally optimal; the user chooses based on the complexity and accuracy preference.

### Basic NSGA-II Usage

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric="rmse",
    use_nsga2=True,
    nsga2_objectives=["performance", "sparsity"],
    population_size=100,  # Must be even for NSGA-II
    generations=200,
    random_state=42,
)
```

### Available Objectives

| Objective | Direction | Meaning |
|-----------|-----------|---------|
| `"performance"` | Minimize or maximize (per `maximize` param) | Cross-validated model metric |
| `"sparsity"` | Minimize | Number of selected features |
| `"cost"` | Minimize | Total cost of selected features (requires `feature_costs`) |

!!! warning "Two limits of NSGA-II in this version"
    **Minimised metrics.** The `"performance"` objective is built from the same internal score the single-objective GA maximises, which is the *negative* RMSE for a minimised metric. With `metric="rmse"` and `maximize=False` the NSGA-II objective therefore drives RMSE up. Use a maximised metric (`metric="r_squared"`, `maximize=True`) until this is fixed. The check below runs both on the minimal example's frame.

    **Mandatory features.** `mandatory_features=[...]` was not honoured under `use_nsga2=True` in a test on a lagged demand series (`demand_lag_1` was missing from the chosen subset with two and with three objectives). The single-objective GA kept it.

```python
from sklearn.linear_model import LinearRegression

for metric, maximize in [("rmse", False), ("r_squared", True)]:
    rec_nsga = recipe(train, "price ~ .").step_select_genetic_algorithm(
        outcome="price", model=linear_reg(), metric=metric, maximize=maximize,
        use_nsga2=True, nsga2_objectives=["performance", "sparsity"],
        population_size=40, generations=40, random_state=42)
    cols = rec_nsga.prep(train).steps[-1]._selected_features
    fit = LinearRegression().fit(train[cols], train["price"])
    err = np.sqrt(np.mean((fit.predict(train[cols]) - train["price"]) ** 2))
    print(f"{metric:10s} {len(cols):2d} columns, train RMSE {err:.2f}, "
          f"true drivers kept: {sorted(set(cols) & {'x1', 'x2', 'x3', 'x4'})}")
```

```text
rmse       10 columns, train RMSE 3.89, true drivers kept: []
r_squared   3 columns, train RMSE 1.27, true drivers kept: ['x1', 'x2', 'x3']
```

You can target 2 or 3 objectives simultaneously:

```python
# Three objectives: performance, sparsity, and cost
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    use_nsga2=True,
    nsga2_objectives=["performance", "sparsity", "cost"],
    feature_costs={"api_feature": 10, "sensor_feature": 5, "derived_feature": 0.1},
    population_size=100,
    generations=200,
)
```

### How NSGA-II Works

1. **Non-dominated sorting**: Individuals are ranked into fronts. Front 1 contains individuals not dominated by any other (the current Pareto front). Front 2 contains individuals dominated only by Front 1. And so on.

2. **Crowding distance**: Within each front, individuals are scored by how far apart they are from their neighbors in objective space. More isolated individuals (higher crowding distance) are preferred, maintaining diversity along the Pareto front.

3. **Selection**: Parents are selected by (front rank, crowding distance) --- lower front is better; within the same front, higher crowding distance is better.

4. **Result**: After all generations, the final Front 1 is the Pareto front.

### Selecting from the Pareto Front

The Pareto front contains many solutions. You need to pick one. Four selection methods are available:

```python
# Knee point (default) --- best trade-off between objectives
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(), use_nsga2=True,
    nsga2_selection_method="knee_point"
)

# Minimum features --- sparsest solution on the front
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(), use_nsga2=True,
    nsga2_selection_method="min_features"
)

# Best performance --- highest-performance solution on the front
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(), use_nsga2=True,
    nsga2_selection_method="best_performance"
)

# Manual selection by index
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(), use_nsga2=True,
    nsga2_selection_method="index", nsga2_selection_index=3
)
```

**Knee point detection** is the default and usually the best choice. It finds the solution at the "elbow" of the Pareto front --- the point where the marginal cost of adding one more feature yields the largest marginal benefit. For 2 objectives, this is computed as the maximum perpendicular distance from the line connecting the front's extremes. For 3+ objectives, an angle-based method detects the sharpest bend.

### Visualizing the Pareto Front

After fitting, inspect the trade-off curve:

```python
prepped = rec.prep(train)
step = prepped.steps[-1]  # The GA step

# Access Pareto front data
pareto_front = step._pareto_front          # Binary chromosomes
pareto_objectives = step._pareto_objectives  # Objective values

# Plot (if plot_pareto_front method available)
step.plot_pareto_front()
```

![NSGA-II Pareto Frontier: RMSE vs feature count with knee point and dominated solutions](../images/ch33_code_pareto_front.png)

### NSGA-II Constraints

**Population size must be even** for NSGA-II (the binary tournament pairing requires it). The minimum population size is 4.

NSGA-II and ensemble mode are mutually exclusive --- you cannot set both `use_nsga2=True` and `n_ensemble > 1`.

## Ensemble Mode: Combining Multiple GA Runs

A single GA run can be sensitive to its random initialization. Ensemble mode runs the GA multiple times with different random seeds and combines the results:

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    n_ensemble=5,             # Run 5 independent GAs
    ensemble_strategy="voting",
    ensemble_threshold=0.6,   # Feature must appear in 60%+ of runs
    random_state=42,          # Base seed (each run uses seed + run_index)
    ...
)
```

### Aggregation Strategies

**Voting / Frequency** (default): Count how many runs selected each feature. Keep features selected by at least `ensemble_threshold` proportion of runs.

```
Run 1: [price, sqft, age, pool]
Run 2: [price, sqft, bedrooms, garage]
Run 3: [price, sqft, age, garage, pool]
Run 4: [price, bedrooms, age]
Run 5: [price, sqft, age, pool]

With threshold=0.6 (3 of 5 runs):
  price: 5/5 = 1.0  ✓
  sqft:  4/5 = 0.8  ✓
  age:   4/5 = 0.8  ✓
  pool:  3/5 = 0.6  ✓
  bedrooms: 2/5 = 0.4  ✗
  garage: 2/5 = 0.4  ✗

Selected: [price, sqft, age, pool]
```

**Union**: Keep any feature selected by at least one run. Produces the largest feature set. Conservative in the sense that it does not discard potentially useful features, but it also retains noisy ones.

**Intersection**: Keep only features selected by *every* run. Produces the smallest, highest-confidence feature set. Aggressive filtering --- use when you want only the most stable features.

### When to Use Ensemble Mode

Ensemble mode pays off most when:
- You have enough compute budget for multiple GA runs
- Reproducibility matters (ensemble results are more stable than single runs)
- You want confidence estimates for each feature (the selection frequency is a natural confidence score)

## Performance Optimization

The GA's main bottleneck is fitness evaluation --- fitting and scoring a model for every individual in every generation. py-tidymodels includes several optimizations.

### Fitness Caching

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    cache_fitness=True,  # Default: enabled
    ...
)
```

Many chromosomes in the population may be identical (especially in later generations when the population converges). Caching avoids re-evaluating duplicates. The cache uses LRU eviction with a capacity of 10 × `population_size`. This can provide 2--3x speedup in practice.

### Raw Evaluator Fast Path

When the model is sklearn-compatible and no constraints are specified, the GA automatically uses a fast evaluation path that bypasses the full py-parsnip pipeline. This provides roughly 6x speedup over the standard path.

The fast path is selected automatically --- you do not need to configure it.

### Parallel Evaluation

```python
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    n_jobs=-1,  # Use all CPU cores
    ...
)
```

Fitness evaluations within each generation are independent and can run in parallel. This scales well with the number of CPU cores for models that are not already parallelized internally.

## NaN Handling

Real-world data often contains missing values. The `nan_handling` parameter controls behavior:

```python
# Raise error if NaN found (default, safest)
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    nan_handling="error",
    ...
)

# Drop rows with NaN before evaluation
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    nan_handling="drop",
    ...
)

# Impute NaN with column medians
rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(),
    nan_handling="impute",
    ...
)
```

The default `"error"` is the safest option --- it forces you to handle missing data explicitly in earlier recipe steps (e.g., `step_impute_median()`). Use `"drop"` or `"impute"` only when the GA step is the first step in the pipeline and you want built-in handling.

## Custom Metrics

Beyond the built-in metrics (`"rmse"`, `"mae"`, `"mape"`, `"smape"`, `"r_squared"`, `"adjusted_r_squared"`, `"accuracy"`, `"f1"`, `"precision"`, `"recall"`, `"auc_roc"`, `"log_loss"`, `"brier_score"`), you can provide a custom callable:

```python
import numpy as np

def weighted_mae(y_true, y_pred):
    """Custom metric: MAE weighted by recency."""
    weights = np.linspace(0.5, 1.5, len(y_true))
    return np.average(np.abs(y_true - y_pred), weights=weights)

rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    outcome="y",
    model=linear_reg(),
    metric=weighted_mae,
    maximize=False,  # Lower is better
    ...
)
```

The custom function must accept `(y_true, y_pred)` and return a scalar. Set `maximize=True` if higher is better, `maximize=False` if lower is better.

## Inspecting Results

After preparation, the GA step exposes several attributes:

```python
import numpy as np

prepped = rec.prep(train)             # `rec` is the minimal example's recipe
step = prepped.steps[-1]              # The GA step

print(step._selected_features)        # selected features
print([round(float(v), 3) for v in step._ga_history])   # best fitness per generation
print(round(float(step._final_fitness), 3))             # final best fitness
print(step._converged, step._n_generations)             # early stop?
print(step._pareto_front)             # None unless use_nsga2=True
```

```text
['x1', 'x2', 'x3', 'x4', 'x7', 'x10', 'x14', 'x15', 'x21', 'x22']
[-1.078, -1.06, -1.06, -1.041, -1.035, -1.033, -1.025, -1.025, -1.025, -1.024, -1.024, -1.024, -1.019, -1.019, -1.019, -1.019, -1.019, -1.019, -1.019, -1.019, -1.019, -1.019, -1.019]
-1.019
True 22
None
```

Fitness is stored as a score to maximise, so for RMSE it is the negative RMSE: the history rises toward zero as the GA finds better subsets, and the final value of -1.019 is a cross-validated RMSE of 1.019. This run stopped after 22 of 100 generations because the best fitness did not improve for 10 generations. With `use_nsga2=True` the same step also holds `_pareto_front` (the final population as 0/1 chromosomes) and `_pareto_objectives` (one row per chromosome, one column per objective, both minimised, so a maximised R squared shows as its negative). The population repeats chromosomes, so take unique rows before counting a front:

```python
rec_nsga = recipe(train, "price ~ .").step_select_genetic_algorithm(
    outcome="price", model=linear_reg(), metric="r_squared", maximize=True,
    use_nsga2=True, nsga2_objectives=["performance", "sparsity"],
    population_size=100, generations=200, random_state=42)
step = rec_nsga.prep(train).steps[-1]
front = np.unique(np.asarray(step._pareto_objectives), axis=0)
print(step._selected_features)
print("distinct points:", len(front))
print(np.round(front[np.argsort(front[:, 1])], 3).tolist())
```

```text
['x1', 'x2', 'x3']
distinct points: 8
[[-0.44, 1.0], [-0.712, 2.0], [-0.881, 3.0], [-0.928, 4.0], [-0.928, 5.0], [-0.928, 6.0], [-0.928, 7.0], [-0.928, 8.0]]
```

The knee point is three features. Going from three to four buys 0.047 of R squared and adding a fifth to eighth buys nothing.

### Convergence Plot

```python
step.plot_convergence()
```

![GA Convergence: Best and mean fitness curves across generations with population diversity band](../images/ch33_code_convergence.png)

![Genetic Algorithm Convergence](../images/ch33_ga_convergence.png)

The convergence plot shows the best fitness (green) and mean fitness (blue) across generations. Both curves descend rapidly in early generations as the GA discovers good feature subsets, then plateau as the population converges. The shaded region around the mean fitness represents population diversity --- a narrow band indicates convergence.

## Integration with Workflows and WorkflowSets

The GA step integrates naturally with the py-tidymodels pipeline:

### In a Workflow

```python
from py_workflows.workflow import workflow
from py_parsnip.models.boost_tree import boost_tree

# GA selects features, then boost_tree uses them
rec = (
    recipe(train, "demand ~ .")
    .step_normalize(all_numeric_predictors())
    .step_select_genetic_algorithm(
        outcome="demand",
        model=linear_reg(),  # Use a fast model for feature selection
        metric="rmse",
        top_n=15,
        population_size=50,
        generations=100,
    )
)

# The final model can be different from the GA's evaluation model
wf = workflow().add_recipe(rec).add_model(boost_tree(trees=300))
wf_fit = wf.fit(train)
```

A common pattern: use a fast model (like `linear_reg()`) inside the GA for feature selection, then fit a more powerful model (like `boost_tree()`) on the selected features. The GA's job is to find *which* features matter. It is never the final model.

### In a WorkflowSet

```python
from py_workflowsets.workflowset import WorkflowSet

# Compare GA-selected features vs other selection methods
rec_ga = (
    recipe(train, "demand ~ .")
    .step_select_genetic_algorithm(
        outcome="demand", model=linear_reg(),
        top_n=10, population_size=30, generations=50,
    )
)

rec_boruta = (
    recipe(train, "demand ~ .")
    .step_boruta(outcome="demand", max_iter=50)
)

rec_shap = (
    recipe(train, "demand ~ .")
    .step_select_shap(
        outcome="demand",
        model=RandomForestRegressor(n_estimators=100),
        top_n=10,
    )
)

models = [linear_reg(), boost_tree(trees=200)]

wf_set = WorkflowSet.from_cross(
    preproc=[rec_ga, rec_boruta, rec_shap],
    models=models,
)
```

## Putting It All Together: A Realistic Example

Here is a complete example for a time series forecasting problem with feature costs, statistical constraints, mandatory and forbidden features, and a gradient boosted model fitted on the selected columns. It uses the single-objective GA with a cost penalty (`cost_weight`), because the NSGA-II `"cost"` objective ignores `mandatory_features` in this version (see the warning in the NSGA-II section). The data are a seeded daily series of 600 rows: demand follows a temperature and price effect plus an autoregressive level, and `satellite_index` and `weather_api_precip` are expensive columns that carry no signal.

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.boost_tree import boost_tree
from py_rsample.initial_split import initial_time_split

rng = np.random.default_rng(42)
n = 600
data = pd.DataFrame({
    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
    "weather_api_temp": rng.normal(15, 8, n),
    "weather_api_precip": rng.gamma(1.5, 2.0, n),
    "satellite_index": rng.normal(size=n),
    "internal_id": np.arange(n, dtype=float),
    "price": rng.normal(10, 2, n),
})
level = np.zeros(n)
for t in range(1, n):
    level[t] = 0.8 * level[t - 1] + rng.normal(scale=1.0)
data["demand"] = (50 + level + 1.2 * data["weather_api_temp"]
                  - 3.0 * data["price"] + rng.normal(scale=1.0, size=n))

# Split data
split = initial_time_split(data, prop=0.8, date_column="date")
train, test = split.training(), split.testing()

# Build recipe with feature engineering + GA selection
rec = (
    recipe(train, "demand ~ .")
    .step_lag(["demand"], lags=[1, 7, 14, 28])
    .step_rolling(["demand"], window=7, stats=["mean", "std"])
    .step_naomit()
    .step_normalize(all_numeric_predictors())
    .step_select_genetic_algorithm(
        outcome="demand",
        model=linear_reg(),
        metric="rmse",
        maximize=False,

        # Feature costs (API calls are expensive), charged through cost_weight
        cost_weight=0.05,
        feature_costs={
            "weather_api_temp": 5.0,
            "weather_api_precip": 5.0,
            "satellite_index": 15.0,
        },

        # Statistical constraints
        constraints={
            "vif": {"max": 5.0},
            "p_value": {"max": 0.05, "method": "fdr_bh"},
        },

        # GA configuration
        population_size=50,
        generations=100,
        crossover_method="two_point",
        mutation_rate=0.1,
        convergence_patience=15,

        # Must-have and must-exclude features
        mandatory_features=["demand_lag_1"],
        forbidden_features=["internal_id"],

        # Reproducibility
        random_state=42,
    )
)

# Use GA-selected features with a gradient boosted model
wf = workflow().add_recipe(rec).add_model(boost_tree(trees=300, learn_rate=0.1))
wf_fit = wf.fit(train)

# Evaluate on the held-out rows, then read the test-split metrics
wf_fit = wf_fit.evaluate(test)
outputs, coefs, stats = wf_fit.extract_outputs()
print(stats[(stats["split"] == "test") & stats["metric"].isin(["rmse", "mae"])][["metric", "value"]].to_string(index=False))

# Inspect what the GA selected
ga_step = wf_fit.extract_preprocessor().steps[-1]
print(f"Selected features: {ga_step._selected_features}")
print(f"Converged: {ga_step._converged}")
print(f"Final fitness: {ga_step._final_fitness:.4f}")
```

```text
metric     value
  rmse  2.636154
   mae  2.034191
Selected features: ['weather_api_temp', 'price', 'demand_lag_1', 'demand_lag_7']
Converged: True
Final fitness: -2.3351
```

The GA kept the two true drivers and the mandatory lag, added `demand_lag_7`, and left both expensive columns with no signal out. The final fitness includes the cost penalty, so it is not the cross-validated RMSE alone. Note the evaluation call: `WorkflowFit.evaluate(test)` takes the held-out frame and returns the fit with test rows attached; the metrics come from `extract_outputs()`.

## Hyperparameter Guidelines

| Scenario | Population | Generations | Mutation | Crossover | CV |
|----------|-----------|-------------|----------|-----------|-----|
| Quick exploration (< 20 features) | 30 | 50 | 0.1 | 0.8, single_point | 3 folds |
| Standard (20--50 features) | 50 | 100 | 0.1 | 0.8, single_point | 5 folds |
| Thorough (50--100 features) | 100 | 200 | 0.08 | 0.85, two_point | 5 folds |
| Very wide (100+ features) | 200 | 300 | 0.05 | 0.9, uniform | 3 folds |
| NSGA-II | 100 (even) | 200 | 0.1 | 0.8 | 5 folds |
| Ensemble (5 runs) | 30 | 50 | 0.1 | 0.8 | 5 folds |

**General rules of thumb:**
- Larger populations find better solutions but cost more per generation.
- More generations give more time to converge but have diminishing returns.
- Lower mutation rates with larger populations; higher mutation with smaller populations.
- Always enable `convergence_patience` to avoid wasting generations after convergence.
- Use `verbose=True` during development to monitor progress; disable in production.

## Common Pitfalls

**1. Using k-fold CV on time series data.** The default `cv_type="timeseries"` exists for a reason. K-fold shuffles temporal order, causing data leakage. Features that appear important with k-fold may be useless with proper time series CV.

**2. Too small a population for NSGA-II.** NSGA-II needs a large population to produce a well-distributed Pareto front. With `population_size=20`, you might get only 3--4 solutions on the front. Use at least 50, preferably 100.

**3. Ignoring convergence.** Without `convergence_patience`, the GA runs for all `generations` even if it converged at generation 30. Always set `convergence_patience` --- it saves significant computation.

**4. Using the GA's evaluation model as the final model.** The model in `step_select_genetic_algorithm(model=...)` is used to *evaluate* feature subsets and never makes final predictions. Use a fast model (linear regression) for evaluation, then fit a more powerful model on the selected features.

**5. Expecting hard constraint enforcement.** Constraints are soft penalties. A solution that violates constraints but has excellent performance may still be selected. If you need strict enforcement, use `"exclude_if_exceeded": True` in the constraint config or add post-selection filtering.

## Summary

`step_select_genetic_algorithm` searches the combinatorial space of feature subsets using evolutionary optimization. Its key capabilities:

- **Evaluation**: Cross-validated model performance with time series-aware CV (preventing data leakage)
- **Single-objective**: Target one metric with optional statistical constraints as soft penalties
- **Multi-objective (NSGA-II)**: Balance performance, sparsity, and cost on a Pareto front with automatic knee-point selection
- **Ensemble mode**: Combine multiple GA runs for stable, reproducible feature selection
- **Domain knowledge**: Mandatory/forbidden features, feature costs, and warm-start seeding
- **Adaptation**: Self-adjusting mutation/crossover rates, fitness sharing for diversity, convergence detection with early stopping

The computational cost is higher than filter or wrapper methods, but the GA's ability to discover feature interactions and navigate a combinatorial search space makes it worth the cost when the feature set is complex and interactions matter.

## Exercises

1. **Convergence Behavior**: Run `step_select_genetic_algorithm` with `verbose=True` on a dataset with 30 features. Record the best fitness at each generation. Plot the convergence curve. At what generation does the GA effectively converge? How does increasing `population_size` from 30 to 100 affect the convergence generation and final fitness?

2. **Crossover Comparison**: Run the GA three times on the same data with `crossover_method="single_point"`, `"two_point"`, and `"uniform"`, keeping all other parameters identical. Compare: (a) final fitness, (b) number of features selected, (c) which features are selected. Does the crossover method change the result?

3. **Constraint Impact**: Run the GA twice: once without constraints, and once with `constraints={"vif": {"max": 5.0}, "p_value": {"max": 0.05}}`. Compare the selected features. Does the constrained GA produce a different set? Check the VIF and p-values of the unconstrained solution --- would it have passed the constraints anyway?

4. **NSGA-II Pareto Front**: Run with `use_nsga2=True` and `nsga2_objectives=["performance", "sparsity"]`. Access `_pareto_front` and `_pareto_objectives`. Plot the Pareto front (number of features vs. RMSE). Identify the knee point. Compare the knee-point solution to the `min_features` and `best_performance` solutions --- how much performance do you give up for fewer features?

5. **Ensemble Stability**: Run the GA 10 times individually with different random seeds. For each run, record the selected features. Compute the selection frequency of each feature. Now run with `n_ensemble=10, ensemble_strategy="voting", ensemble_threshold=0.7`. Does the ensemble result match the features that were selected in 7+ out of 10 individual runs?

6. **Feature Costs**: Assign realistic costs to your features (e.g., based on data acquisition difficulty). Run with `feature_costs` and `cost_weight=0.05`. Compare to a run without costs. Which expensive features were dropped? Was the performance loss worth the cost savings?

7. **Warm Start**: Compare three runs: (a) random initialization (`warm_start=None`), (b) importance-based (`warm_start="importance"`), (c) low-correlation-based (`warm_start="low_correlation"`). Does warm starting improve convergence speed? Does it change the final solution?

---

## See Also

**`StepSelectGeneticRL`**: a reinforcement-learning complement to the genetic algorithm approach. Unlike the GA, which uses evolutionary heuristics (selection, crossover, mutation) to search the feature-subset space, `StepSelectGeneticRL` trains a policy network using offline RL algorithms (Conservative Q-Learning (CQL), Implicit Q-Learning (IQL), or Behavioural Cloning (BC)) that learns *which* features to select based on historical selection trajectories and their associated rewards. This makes it particularly effective when you have prior selection runs to learn from, or when feature-set diversity matters more than guaranteed convergence speed. See the user guide section on `StepSelectGeneticRL` (`docs/user_guide/rl_feature_selection.md`) for configuration details and a comparison of the three policy trainers.
