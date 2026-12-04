Quick Start Guide
=================

This guide will get you started with py-tidymodels in 5 minutes.

Basic Regression
----------------

.. code-block:: python

   import pandas as pd
   import numpy as np
   from py_workflows import workflow
   from py_parsnip import linear_reg
   from py_yardstick import rmse, mae, r_squared

   # Create sample data
   np.random.seed(42)
   df = pd.DataFrame({
       'price': np.random.rand(100) * 100,
       'advertising': np.random.rand(100) * 50,
       'sales': np.random.rand(100) * 1000
   })

   # Split data
   train = df.iloc[:80]
   test = df.iloc[80:]

   # Create workflow
   wf = (
       workflow()
       .add_formula("sales ~ price + advertising")
       .add_model(linear_reg())
   )

   # Fit model
   wf_fit = wf.fit(train)

   # Evaluate on test data
   wf_fit = wf_fit.evaluate(test)

   # Extract results
   outputs, coefs, stats = wf_fit.extract_outputs()

   print("Coefficients:")
   print(coefs[['variable', 'coefficient', 'p_value']])

   print("\nTest Metrics:")
   test_stats = stats[stats['split'] == 'test']
   print(test_stats[test_stats['metric'].isin(['rmse', 'mae', 'r_squared'])])

Time Series Forecasting
------------------------

.. code-block:: python

   import pandas as pd
   import numpy as np
   from py_parsnip import prophet_reg
   from py_rsample import initial_time_split, training, testing

   # Create time series data
   dates = pd.date_range('2020-01-01', periods=100, freq='D')
   df = pd.DataFrame({
       'date': dates,
       'sales': np.cumsum(np.random.randn(100)) + 100,
       'promotion': np.random.choice([0, 1], 100)
   })

   # Time series split
   split = initial_time_split(
       df,
       date_column="date",
       train_start="2020-01-01",
       train_end="2020-03-01",
       test_start="2020-03-02",
       test_end="2020-04-09"
   )

   train = training(split)
   test = testing(split)

   # Create Prophet model
   spec = prophet_reg(
       n_changepoints=25,
       seasonality_prior_scale=10.0
   )

   # Fit and evaluate
   fit = spec.fit(train, "sales ~ date + promotion")
   fit = fit.evaluate(test)

   # Extract outputs with dates
   outputs, coefs, stats = fit.extract_outputs()

   print("Forecast:")
   print(outputs[outputs['split'] == 'test'][['date', 'actuals', 'fitted', 'residuals']])

Robust and Specialised Regression Models
-----------------------------------------

Several additional regression models are available for cases where OLS or Ridge are insufficient:

.. code-block:: python

   from py_parsnip import bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm

   # Bayesian Ridge — automatic regularization, no penalty to tune
   spec = bayesian_ridge()
   fit = spec.fit(train, "sales ~ price + advertising")

   # Huber regression — robust to outliers
   spec = huber_reg(epsilon=1.35)   # smaller epsilon = more robust
   fit = spec.fit(train, "sales ~ price + advertising")

   # Quantile regression — predict the 90th percentile
   spec = quantile_reg(quantile=0.9)
   fit = spec.fit(train, "sales ~ price + advertising")

   # Robust regression (M-estimator) — down-weights high-leverage observations
   spec = robust_reg(m_estimator="huber")  # also "bisquare", "hampel", "cauchy"
   fit = spec.fit(train, "sales ~ price + advertising")

   # GLM — choose the right response family
   spec = glm(family="gaussian")     # OLS equivalent
   spec = glm(family="poisson")      # count data
   spec = glm(family="gamma")        # positive skewed continuous
   spec = glm(family="binomial")     # binary / proportions
   spec = glm(family="tweedie")      # mixed zero/positive (e.g. insurance)
   spec = glm(family="negativebinomial")  # overdispersed counts
   fit = spec.fit(train, "num_events ~ price + advertising")

   # All models return the same three-DataFrame output
   outputs, coefficients, stats = fit.extract_outputs()

Feature Engineering with Recipes
---------------------------------

.. code-block:: python

   from py_recipes import recipe
   from py_workflows import workflow
   from py_parsnip import linear_reg

   # Create recipe
   rec = (
       recipe()
       .step_impute_median()  # Fill missing values
       .step_normalize()  # Z-score normalization
       .step_dummy(["category"])  # One-hot encoding
       .step_interact([("price", "advertising")])  # Interaction
   )

   # Prep and bake
   rec_prepped = rec.prep(train)
   train_processed = rec_prepped.bake(train)
   test_processed = rec_prepped.bake(test)

   # Create workflow with processed data
   wf = (
       workflow()
       .add_formula("sales ~ .")
       .add_model(linear_reg())
   )

   # Fit and evaluate
   fit = wf.fit(train_processed)
   fit = fit.evaluate(test_processed)

   outputs, coefs, stats = fit.extract_outputs()

Hyperparameter Tuning
----------------------

.. code-block:: python

   from py_tune import tune, tune_grid, grid_regular, finalize_workflow
   from py_workflows import workflow
   from py_parsnip import linear_reg
   from py_rsample import vfold_cv
   from py_yardstick import metric_set, rmse, r_squared

   # Mark parameters for tuning
   spec = linear_reg(penalty=tune(), mixture=tune())

   # Create workflow
   wf = workflow().add_formula("sales ~ .").add_model(spec)

   # Create parameter grid
   grid = grid_regular({
       "penalty": {"range": (0.001, 1.0), "trans": "log"},
       "mixture": {"range": (0, 1)}
   }, levels=5)

   # Create CV folds
   folds = vfold_cv(train, v=5)

   # Tune
   results = tune_grid(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse, r_squared)
   )

   # Get best parameters
   best = results.select_best("rmse", maximize=False)
   print("Best parameters:", best)

   # Finalize workflow
   final_wf = finalize_workflow(wf, best)
   final_fit = final_wf.fit(train)

Multi-Model Comparison
-----------------------

.. code-block:: python

   from py_workflowsets import WorkflowSet
   from py_parsnip import linear_reg, rand_forest, boost_tree
   from py_rsample import vfold_cv
   from py_yardstick import metric_set, rmse, mae

   # Define formulas and models
   formulas = [
       "sales ~ price + advertising",
       "sales ~ price + advertising + I(price*advertising)",
   ]

   models = [
       linear_reg(),
       rand_forest(trees=50),
       boost_tree(trees=50)
   ]

   # Create workflow set (2 formulas × 3 models = 6 workflows)
   wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

   # Evaluate all workflows
   folds = vfold_cv(train, v=5)
   results = wf_set.fit_resamples(
       resamples=folds,
       metrics=metric_set(rmse, mae)
   )

   # Rank by performance
   top_models = results.rank_results("rmse", n=3)
   print("Top 3 Models:")
   print(top_models[['wflow_id', 'mean', 'std_err']])

   # Select and fit best model
   best_wf_id = top_models.iloc[0]["wflow_id"]
   best_wf = wf_set[best_wf_id]
   best_fit = best_wf.fit(train)

Model Stacking
--------------

.. code-block:: python

   import pandas as pd
   from py_stacks import stacks
   from py_parsnip import linear_reg, rand_forest, boost_tree

   # Fit base models
   fit1 = linear_reg().fit(train, "sales ~ .")
   fit2 = rand_forest(trees=100).fit(train, "sales ~ .")
   fit3 = boost_tree(trees=100).fit(train, "sales ~ .")

   # A candidate frame pairs each model's predictions with the observed target;
   # pass fitted_models so the blend can predict on new data.
   def candidate(fit):
       return pd.DataFrame({
           ".pred": fit.predict(train)[".pred"].values,
           "actual": train["sales"].values,
       })

   # Build the stack and blend with an elastic-net meta-learner
   stack_fit = (
       stacks()
       .add_candidates(candidate(fit1), name="linear_reg", fitted_models={"linear_reg": fit1})
       .add_candidates(candidate(fit2), name="rand_forest", fitted_models={"rand_forest": fit2})
       .add_candidates(candidate(fit3), name="boost_tree", fitted_models={"boost_tree": fit3})
       .blend_predictions(penalty=0.1, mixture=0.5, non_negative=True)
   )

   # Get model weights
   weights = stack_fit.get_model_weights()
   print("Model Weights:")
   print(weights)

   # Predict
   predictions = stack_fit.predict(test)

Conformal Prediction Intervals
------------------------------

Get distribution-free prediction intervals with finite-sample coverage guarantees:

.. code-block:: python

   # Fit model
   wf = workflow().add_formula("sales ~ .").add_model(linear_reg())
   fit = wf.fit(train).evaluate(test)

   # Get 95% conformal prediction intervals
   conformal_preds = fit.conformal_predict(test, alpha=0.05)
   print(conformal_preds[['.pred', '.pred_lower', '.pred_upper']])

   # Or integrate with extract_outputs
   outputs, coefs, stats = fit.extract_outputs(conformal_alpha=0.05)

Advanced Tuning Methods
-----------------------

Beyond grid search, use racing, simulated annealing, or Bayesian optimization:

.. code-block:: python

   from py_tune import tune_race_anova, tune_bayes, control_race

   # Racing (50-80% faster for large grids)
   results = tune_race_anova(
       wf, resamples=folds, grid=grid,
       metrics=metric_set(rmse),
       control=control_race(burn_in=3)
   )

   # Bayesian optimization (best for expensive models)
   results = tune_bayes(
       wf, resamples=folds, iter=30,
       metrics=metric_set(rmse)
   )

Next Steps
----------

* :doc:`concepts` - Learn core concepts and architecture
* :doc:`time_series` - Deep dive into time series modeling
* :doc:`recipes` - Master feature engineering with recipes
* :doc:`bayesian` - Bayesian modeling with PyMC
* :doc:`interpretability` - Model explanations with SHAP
* :doc:`conformal` - Distribution-free prediction intervals
* :doc:`../api/parsnip` - 78 model spec files (77 active, and the deprecated sarimax_reg)
* :doc:`../examples/basic_regression` - More detailed examples
