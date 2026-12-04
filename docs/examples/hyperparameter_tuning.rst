Hyperparameter Tuning Examples
===============================

Complete examples for hyperparameter optimization.

Grid Search
-----------

.. code-block:: python

   from py_tune import tune, tune_grid, grid_regular, finalize_workflow
   from py_workflows import workflow
   from py_parsnip import boost_tree
   from py_rsample import vfold_cv
   from py_yardstick import metric_set, rmse, mae

   # Mark for tuning
   spec = boost_tree(
       trees=tune(),
       tree_depth=tune(),
       learn_rate=tune()
   )

   wf = workflow().add_formula("y ~ .").add_model(spec)

   # Grid
   grid = grid_regular({
       "trees": {"range": (50, 200)},
       "tree_depth": {"range": (3, 10)},
       "learn_rate": {"range": (0.001, 0.1), "trans": "log"}
   }, levels=3)

   # CV and tune
   folds = vfold_cv(train, v=5)
   results = tune_grid(wf, folds, grid, metric_set(rmse, mae))

   # Finalize
   best = results.select_best("rmse")
   final_wf = finalize_workflow(wf, best)
   final_fit = final_wf.fit(train)

Racing (ANOVA)
--------------

50-80% faster for large grids by eliminating poor performers early:

.. code-block:: python

   from py_tune import tune_race_anova, control_race

   # Same workflow and grid as above
   results = tune_race_anova(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse),
       control=control_race(
           burn_in=3,          # Min folds before racing
           num_ties=10,        # Configurations to keep
           alpha=0.05          # Significance level
       )
   )

   # Analyze eliminated configurations
   print(f"Eliminated: {results.num_eliminated}")
   print(f"Best: {results.select_best('rmse')}")

Win/Loss Racing
---------------

Alternative racing based on Bradley-Terry model:

.. code-block:: python

   from py_tune import tune_race_win_loss

   results = tune_race_win_loss(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse)
   )

   best = results.select_best("rmse")

Simulated Annealing
-------------------

Gradient-free optimization for non-convex parameter spaces:

.. code-block:: python

   from py_tune import tune_sim_anneal, control_sim_anneal

   results = tune_sim_anneal(
       wf,
       resamples=folds,
       iter=50,
       metrics=metric_set(rmse),
       control=control_sim_anneal(
           cooling_coef=0.02,  # Cooling rate
           restart=3           # Restarts at local optima
       )
   )

   # Plot optimization path
   fig = results.autoplot()
   fig.show()

Bayesian Optimization
---------------------

Best for expensive-to-evaluate models:

.. code-block:: python

   from py_tune import tune_bayes, control_bayes

   results = tune_bayes(
       wf,
       resamples=folds,
       metrics=metric_set(rmse),
       control=control_bayes(
           n_iter=30,         # Guided picks after the random start
           acquisition="ei",  # One of "ei", "pi" or "ucb"
           kappa=2.0          # Used only by acquisition="ucb"; ignored with "ei"
       )
   )

   # View acquisition function progress
   results.show_notes()

   best = results.select_best("rmse")

Parallel Tuning
---------------

Speed up tuning with parallel processing:

.. code-block:: python

   # Grid search with parallel
   results = tune_grid(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse),
       n_jobs=4  # Parallel workers
   )

   # Racing with parallel
   results = tune_race_anova(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse),
       n_jobs=-1  # All available cores
   )

Selecting Best Model
--------------------

.. code-block:: python

   # Best by metric
   best = results.select_best("rmse", maximize=False)

   # One standard error rule (more conservative)
   best = results.select_by_one_std_err("rmse", maximize=False)

   # View top N
   top5 = results.show_best("rmse", n=5)
   print(top5)

See Also
--------

* :doc:`../user_guide/tuning` - Tuning guide
* :doc:`../api/tune` - Tuning API
