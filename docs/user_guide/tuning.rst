Hyperparameter Tuning
======================

This guide covers hyperparameter optimization including grid search, racing methods, simulated annealing, and Bayesian optimization.

Available Methods
-----------------

py-tidymodels provides 8 tuning methods:

1. **tune_grid()** - Exhaustive grid search
2. **fit_resamples()** - Evaluate without tuning
3. **tune_random()** - Random hyperparameter search (faster alternative to full grid)
4. **tune_race_anova()** - Statistical racing with ANOVA elimination (50-80% faster)
5. **tune_race_win_loss()** - Bradley-Terry racing model (robust to outliers)
6. **tune_sim_anneal()** - Simulated annealing optimization (continuous spaces)
7. **tune_bayes()** - Gaussian Process Bayesian optimization (expensive evaluations)

Quick Start
-----------

.. code-block:: python

   from py_tune import tune, tune_grid, grid_regular, finalize_workflow
   from py_workflows import workflow
   from py_parsnip import linear_reg
   from py_rsample import vfold_cv
   from py_yardstick import metric_set, rmse, r_squared

   # Mark parameters for tuning
   spec = linear_reg(penalty=tune(), mixture=tune())

   # Create workflow
   wf = workflow().add_formula("y ~ .").add_model(spec)

   # Create parameter grid
   grid = grid_regular({
       "penalty": {"range": (0.001, 1.0), "trans": "log"},
       "mixture": {"range": (0, 1)}
   }, levels=5)

   # Create CV folds
   folds = vfold_cv(train, v=5)

   # Tune
   results = tune_grid(wf, resamples=folds, grid=grid, 
                       metrics=metric_set(rmse, r_squared))

   # Get best parameters
   best = results.select_best("rmse", maximize=False)

   # Finalize workflow
   final_wf = finalize_workflow(wf, best)
   final_fit = final_wf.fit(train)

Random Search
-------------

``tune_random()`` generates a random grid and evaluates it using ``tune_grid()``. It is
a faster alternative when the full Cartesian grid is too large to enumerate:

.. code-block:: python

   from py_tune import tune_random

   results = tune_random(
       workflow=wf,
       resamples=folds,
       param_info={
           "trees": {"type": "int", "min": 50, "max": 500},
           "min_n": {"type": "int", "min": 2, "max": 20},
           "learn_rate": {"type": "float", "min": 0.01, "max": 0.3},
       },
       size=20,     # Number of random combinations to evaluate
       seed=42,
       metrics=metric_set(rmse, r_squared),
   )

   results.show_best(metric="rmse")

Returns a :class:`~py_tune.TuneResults` object identical to ``tune_grid`` output.

Grid Types
----------

Regular Grid
~~~~~~~~~~~~

Evenly-spaced grid:

.. code-block:: python

   from py_tune import grid_regular

   grid = grid_regular({
       "penalty": {"range": (0.001, 1.0), "trans": "log"},
       "mixture": {"range": (0, 1)},
       "tree_depth": {"range": (3, 10)}
   }, levels=5)  # 5 values per parameter = 5^3 = 125 combinations

Random Grid
~~~~~~~~~~~

Random sampling:

.. code-block:: python

   from py_tune import grid_random

   grid = grid_random({
       "penalty": {"range": (0.001, 1.0), "trans": "log"},
       "mixture": {"range": (0, 1)},
       "tree_depth": {"range": (3, 10)}
   }, size=50, seed=123)  # 50 random combinations

.. image:: ../_static/images/examples/tuning_heatmap.png
   :alt: Heatmap showing RMSE values across a grid of trees and min_n hyperparameter combinations for Random Forest
   :width: 100%
   :align: center

Analyzing Results
-----------------

.. code-block:: python

   # Show best models
   top_5 = results.show_best("rmse", n=5, maximize=False)

   # Select best by metric
   best_params = results.select_best("rmse", maximize=False)

   # Select by one-standard-error rule (simpler model)
   simple_params = results.select_by_one_std_err(
       "rmse", maximize=False, metric="penalty"
   )

Time Series Tuning
------------------

Use time series CV:

.. code-block:: python

   from py_rsample import time_series_cv

   folds = time_series_cv(
       data,
       date_column="date",
       initial="6 months",
       assess="1 month",
       cumulative=True  # Expanding window
   )

   results = tune_grid(wf, resamples=folds, grid=grid, metrics=metrics)

Advanced Tuning Methods
-----------------------

Racing Methods
~~~~~~~~~~~~~~

Racing eliminates poor configurations early, achieving 50-80% speedup:

.. code-block:: python

   from py_tune import tune_race_anova, tune_race_win_loss, control_race

   # ANOVA racing (parametric)
   ctrl = control_race(burn_in=3, alpha=0.05, randomize_order=True)
   results = tune_race_anova(wf, resamples=folds, grid=grid,
                             metrics=metric_set(rmse), control=ctrl)

   # Bradley-Terry racing (non-parametric, robust to outliers)
   results = tune_race_win_loss(wf, resamples=folds, grid=grid,
                                metrics=metric_set(rmse), control=ctrl)

Simulated Annealing
~~~~~~~~~~~~~~~~~~~

Explores continuous parameter spaces efficiently:

.. code-block:: python

   from py_tune import tune_sim_anneal, SimAnnealControl

   ctrl = SimAnnealControl(
       no_improve=10,    # Stop after 10 non-improving iterations
       restart=5,        # Restart from best after 5 non-improvements
       cooling_coef=0.02 # Temperature decay
   )

   results = tune_sim_anneal(wf, resamples=folds, iter=50,
                             metrics=metric_set(rmse), control=ctrl)

Bayesian Optimization
~~~~~~~~~~~~~~~~~~~~~

Best for expensive evaluations with few iterations:

.. code-block:: python

   from py_tune import tune_bayes, BayesControl

   ctrl = BayesControl(
       no_improve=15,  # Stop after 15 non-improving iterations
       uncertain=5     # Explore uncertain regions
   )

   results = tune_bayes(wf, resamples=folds, iter=30,
                        metrics=metric_set(rmse), control=ctrl)

Parallel Processing
~~~~~~~~~~~~~~~~~~~

All tuning methods support parallel execution:

.. code-block:: python

   # Use all CPU cores
   results = tune_grid(wf, resamples=folds, grid=grid,
                       metrics=metric_set(rmse), n_jobs=-1)

   # Specify number of workers
   results = tune_race_anova(wf, resamples=folds, grid=grid,
                             metrics=metric_set(rmse), n_jobs=4)

When to Use Which Method
------------------------

+---------------------+------------------------+-----------------------------+
| Method              | Best For               | Trade-offs                  |
+=====================+========================+=============================+
| tune_grid           | Small grids, all       | Exhaustive, slowest         |
|                     | combinations needed    |                             |
+---------------------+------------------------+-----------------------------+
| tune_random         | Large grids, quick     | May miss optimal config;    |
|                     | exploration            | no convergence guarantee    |
+---------------------+------------------------+-----------------------------+
| tune_race_anova     | Large grids, fast      | May miss good configs if    |
|                     | elimination            | early variance is high      |
+---------------------+------------------------+-----------------------------+
| tune_race_win_loss  | Large grids, robust    | More conservative than      |
|                     | to outliers            | ANOVA                       |
+---------------------+------------------------+-----------------------------+
| tune_sim_anneal     | Continuous spaces,     | May get stuck in local      |
|                     | local search           | optima                      |
+---------------------+------------------------+-----------------------------+
| tune_bayes          | Expensive evaluations, | Overhead for small grids    |
|                     | few iterations         |                             |
+---------------------+------------------------+-----------------------------+

Best Practices
--------------

1. **Use appropriate CV**: Time series → time_series_cv, Classification → stratified vfold_cv
2. **Log transform**: Use "trans": "log" for penalty-like parameters
3. **Start coarse**: Begin with levels=3, then refine around best region
4. **Check multiple metrics**: Don't optimize for just one metric
5. **Validate on holdout**: Always test on separate test set
6. **Use racing for large grids**: >50 configurations benefit from racing
7. **Use Bayesian for expensive models**: Deep learning, large datasets
8. **Enable parallel processing**: Use n_jobs=-1 for faster tuning

See Also
--------

* :doc:`../api/tune` - Complete API reference
* :doc:`time_series` - Time series specific tuning
* :doc:`../examples/hyperparameter_tuning` - More examples
