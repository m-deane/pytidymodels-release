Genetic Algorithm Feature Selection
=====================================

py-tidymodels provides a powerful genetic algorithm (GA) framework for feature selection that optimizes model performance while satisfying optional statistical constraints. The implementation supports single-objective optimization, multi-objective optimization via NSGA-II, and ensemble mode for robust selection.

.. contents:: On This Page
   :local:
   :depth: 2

Overview
--------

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

Basic Usage
-----------

Single-Objective Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The simplest usage optimizes a single metric (e.g., RMSE):

.. code-block:: python

   from py_recipes import recipe
   from py_parsnip import linear_reg

   # Select top 10 features optimizing RMSE
   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           top_n=10,
           population_size=50,
           generations=100,
           random_state=42
       )
   )

   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)
   test_baked = rec_prepped.bake(test_data)

Let the GA Determine Feature Count
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Omit ``top_n`` to let the GA find the optimal number of features:

.. code-block:: python

   from py_recipes import recipe
   from py_parsnip import linear_reg

   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           min_features=3,
           max_features=20,
           population_size=50,
           generations=100
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Metrics and Optimization Direction
------------------------------------

Built-in metrics include both regression and classification options:

.. code-block:: python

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

**Available built-in metrics:**

* **Regression**: ``'rmse'``, ``'mae'``, ``'mape'``, ``'smape'``, ``'r_squared'``, ``'adjusted_r_squared'``
* **Classification**: ``'accuracy'``, ``'f1'``, ``'precision'``, ``'recall'``, ``'auc_roc'``, ``'log_loss'``, ``'brier_score'``

Statistical Constraints
------------------------

Constraints are implemented as soft penalties. The GA penalizes solutions that violate constraints but may still select them if the performance benefit outweighs the penalty.

.. code-block:: python

   from py_recipes import recipe
   from py_parsnip import linear_reg

   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           top_n=15,
           constraints={
               # Only keep features with significant p-values
               'p_value': {
                   'max': 0.05,
                   'method': 'bonferroni'  # Multiple comparison correction
               },
               # Ensure selected features are not multicollinear
               'vif': {
                   'max': 5.0,
                   'exclude_if_exceeded': True
               },
               # Require stable coefficients across CV folds
               'coef_stability': {
                   'min': 0.7,
                   'method': 'correlation',
                   'cv_folds': 5
               },
               # Minimum effect size
               'effect_size': {
                   'min': 0.1,
                   'method': 'cohens_f2'
               },
               # Minimum correlation with outcome
               'outcome_correlation': {
                   'min': 0.1,
                   'method': 'spearman'
               }
           },
           verbose=True
       )
   )
   rec_prepped = rec.prep(train_data)

**Available constraints:**

* ``'p_value'``: P-value significance. Methods: ``'bonferroni'``, ``'fdr_bh'``, ``'none'``.
* ``'coef_stability'``: Coefficient stability across CV folds. Methods: ``'correlation'``, ``'cv'``.
* ``'vif'``: VIF multicollinearity threshold.
* ``'effect_size'``: Minimum effect size. Methods: ``'cohens_f2'``.
* ``'outcome_correlation'``: Minimum correlation with outcome. Methods: ``'pearson'``, ``'spearman'``, ``'kendall'``.

Constraint Relaxation
~~~~~~~~~~~~~~~~~~~~~~

If constraints are too strict for convergence, you can relax them over time:

.. code-block:: python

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

Multi-Objective Optimization (NSGA-II)
----------------------------------------

NSGA-II finds Pareto-optimal solutions trading off multiple objectives simultaneously:

Basic Multi-Objective
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe
   from py_parsnip import linear_reg

   # Trade off performance vs sparsity
   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           use_nsga2=True,
           nsga2_objectives=['performance', 'sparsity'],
           nsga2_selection_method='knee_point',  # Best trade-off point
           population_size=50,
           generations=100
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

Three-Objective Optimization with Costs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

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

Pareto Front Selection Methods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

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

Visualizing the Pareto Front
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_recipes import recipe
   from py_parsnip import linear_reg

   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           use_nsga2=True,
           nsga2_objectives=['performance', 'sparsity'],
           population_size=50,
           generations=100,
           random_state=42
       )
   )
   rec_prepped = rec.prep(train_data)

   # Access the prepared step and plot
   ga_step = rec_prepped._steps[-1]
   ga_step.plot_pareto_front()  # Plotly visualization

GA Configuration Options
--------------------------

Population and Generations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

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

Crossover and Selection Methods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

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

Adaptive Rates
~~~~~~~~~~~~~~~

Dynamically adjust mutation and crossover rates based on population diversity:

.. code-block:: python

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

Early Stopping
~~~~~~~~~~~~~~~

.. code-block:: python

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

Warm Starting
~~~~~~~~~~~~~~

Seed the initial population with good starting points:

.. code-block:: python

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

Cross-Validation Options
--------------------------

.. code-block:: python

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

Feature Constraints
--------------------

Mandatory and Forbidden Features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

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

Feature Costs
~~~~~~~~~~~~~~

Assign costs to features (e.g., data acquisition cost, computational cost):

.. code-block:: python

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

Sparsity Preference
~~~~~~~~~~~~~~~~~~~~

Add a penalty for selecting more features:

.. code-block:: python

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

Ensemble Mode
--------------

Run multiple GA instances with different random seeds and combine results for more robust selection:

.. code-block:: python

   from py_recipes import recipe
   from py_parsnip import linear_reg

   # Run 5 GAs and keep features selected by majority
   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           n_ensemble=5,                    # 5 independent GA runs
           ensemble_strategy='voting',      # Majority voting
           ensemble_threshold=0.6,          # Selected in >= 60% of runs
           population_size=50,
           generations=100,
           random_state=42
       )
   )
   rec_prepped = rec.prep(train_data)
   train_baked = rec_prepped.bake(train_data)

**Ensemble strategies:**

* ``'voting'`` / ``'frequency'``: Select features appearing in >= threshold proportion of runs (default)
* ``'union'``: Select features appearing in any run
* ``'intersection'``: Select only features appearing in all runs

.. note::

   Ensemble mode is incompatible with NSGA-II (``use_nsga2=True``). Use one or the other.

NaN Handling
-------------

.. code-block:: python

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

Parallel Processing
--------------------

.. code-block:: python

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

Visualizing Results
--------------------

.. code-block:: python

   from py_recipes import recipe
   from py_parsnip import linear_reg

   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           population_size=50,
           generations=100,
           random_state=42,
           verbose=True  # Print progress
       )
   )
   rec_prepped = rec.prep(train_data)

   # Access the prepared step
   ga_step = rec_prepped._steps[-1]

   # Plot fitness convergence over generations
   ga_step.plot_convergence()

   # Check convergence info
   print("Selected features:", ga_step._selected_features)
   print("Final fitness:", ga_step._final_fitness)
   print("Converged early:", ga_step._converged)
   print("GA history length:", len(ga_step._ga_history))

Complete Example
-----------------

.. code-block:: python

   import pandas as pd
   import numpy as np
   from py_recipes import recipe
   from py_parsnip import linear_reg
   from py_workflows import workflow
   from py_yardstick import rmse, r_squared

   # Generate sample data
   np.random.seed(42)
   n = 200
   p = 30  # 30 candidate features

   X = pd.DataFrame(
       np.random.randn(n, p),
       columns=[f'x{i}' for i in range(p)]
   )
   # Only 5 features are truly predictive
   y = 3 * X['x0'] - 2 * X['x1'] + 1.5 * X['x2'] + X['x3'] - 0.5 * X['x4']
   y += np.random.randn(n) * 0.5
   data = pd.concat([X, pd.Series(y, name='y')], axis=1)

   train = data.iloc[:150]
   test = data.iloc[150:]

   # GA feature selection with constraints
   rec = (
       recipe()
       .step_select_genetic_algorithm(
           outcome='y',
           model=linear_reg(),
           metric='rmse',
           maximize=False,
           top_n=10,
           constraints={
               'p_value': {'max': 0.05, 'method': 'bonferroni'},
               'vif': {'max': 5.0}
           },
           population_size=50,
           generations=100,
           cv_type='kfold',  # Non-time-series data
           cv_folds=5,
           verbose=True,
           random_state=42
       )
   )

   rec_prepped = rec.prep(train)
   train_selected = rec_prepped.bake(train)
   test_selected = rec_prepped.bake(test)

   print(f"Selected {train_selected.shape[1] - 1} features from {p} candidates")
   print(f"Columns: {[c for c in train_selected.columns if c != 'y']}")

   # Use selected features in a workflow
   wf = (
       workflow()
       .add_formula("y ~ .")
       .add_model(linear_reg())
   )
   fit = wf.fit(train_selected)
   fit = fit.evaluate(test_selected)
   outputs, coefs, stats = fit.extract_outputs()
   # stats is long-format (columns: metric / value)
   print(f"RMSE: {stats.loc[stats['metric'] == 'rmse', 'value'].values[0]:.4f}")
   print(f"R-squared: {stats.loc[stats['metric'] == 'r_squared', 'value'].values[0]:.4f}")

Parameter Reference
--------------------

**Core Parameters:**

* ``outcome`` (str): Name of outcome variable.
* ``model``: Parsnip model specification for fitness evaluation.
* ``metric`` (str or callable, default='rmse'): Metric to optimize.
* ``maximize`` (bool, default=False): Whether to maximize the metric.
* ``top_n`` (int, optional): Exact number of features to select.
* ``min_features`` (int, default=1): Minimum features.
* ``max_features`` (int, optional): Maximum features.
* ``columns`` (optional): Which columns to consider.

**GA Parameters:**

* ``population_size`` (int, default=50): Population size (must be even for NSGA-II).
* ``generations`` (int, default=100): Maximum generations.
* ``mutation_rate`` (float, default=0.1): Mutation probability per gene.
* ``crossover_rate`` (float, default=0.8): Crossover probability.
* ``elitism`` (float, default=0.1): Proportion preserved unchanged.
* ``tournament_size`` (int, default=3): Tournament selection size.
* ``crossover_method`` (str, default='single_point'): ``'single_point'``, ``'two_point'``, or ``'uniform'``.
* ``selection_method`` (str, default='tournament'): ``'tournament'``, ``'roulette'``, or ``'rank'``.
* ``initial_selection_rate`` (float, default=0.5): Initial probability of feature selection.

**CV Parameters:**

* ``cv_folds`` (int, default=5): Number of CV folds.
* ``cv_type`` (str, default='timeseries'): CV type -- ``'timeseries'``, ``'blocked'``, or ``'kfold'``.
* ``cv_gap`` (int, default=0): Gap for blocked CV.

**Convergence Parameters:**

* ``convergence_threshold`` (float, default=1e-4): Minimum fitness improvement.
* ``convergence_patience`` (int, default=10): Generations without improvement before stopping.

**NSGA-II Parameters:**

* ``use_nsga2`` (bool, default=False): Enable multi-objective optimization.
* ``nsga2_objectives`` (list, default=['performance', 'sparsity']): Objectives to optimize.
* ``nsga2_selection_method`` (str, default='knee_point'): How to pick from Pareto front.
* ``nsga2_selection_index`` (int, default=0): Index for ``'index'`` selection method.

**Ensemble Parameters:**

* ``n_ensemble`` (int, default=1): Number of GA runs.
* ``ensemble_strategy`` (str, default='voting'): ``'voting'``, ``'frequency'``, ``'union'``, ``'intersection'``.
* ``ensemble_threshold`` (float, default=0.5): Threshold for voting strategies.

**Other Parameters:**

* ``constraints`` (dict, default={}): Statistical constraints.
* ``mandatory_features`` (list, default=[]): Always included features.
* ``forbidden_features`` (list, default=[]): Never included features.
* ``feature_costs`` (dict, default={}): Per-feature costs.
* ``warm_start`` (None, str, or ndarray): Initial population seeding.
* ``nan_handling`` (str, default='error'): NaN handling -- ``'error'``, ``'drop'``, ``'impute'``.
* ``n_jobs`` (int, default=1): Parallel jobs (-1 = all cores).
* ``cache_fitness`` (bool, default=True): Cache duplicate fitness evaluations.
* ``verbose`` (bool, default=False): Print progress.
* ``random_state`` (int, optional): Random seed.

Next Steps
----------

* :doc:`supervised_feature_selection` -- Supervised feature selection methods
* :doc:`causal_feature_selection` -- Causal feature selection methods
* :doc:`recipes` -- Complete recipe guide
* :doc:`tuning` -- Hyperparameter tuning guide
