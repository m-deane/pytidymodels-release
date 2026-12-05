Bayesian Modeling Examples
===========================

Complete examples for Bayesian inference with PyMC.

Basic Bayesian Regression
-------------------------

.. code-block:: python

   from py_parsnip import linear_reg
   from py_bayes.priors import normal, student_t, half_cauchy
   import pandas as pd
   import numpy as np

   # Sample data
   np.random.seed(42)
   n = 100
   x1 = np.random.randn(n)
   x2 = np.random.randn(n)
   y = 2 + 3*x1 - 1.5*x2 + np.random.randn(n)*0.5

   data = pd.DataFrame({'x1': x1, 'x2': x2, 'y': y})
   train = data.iloc[:80]
   test = data.iloc[80:]

   # Bayesian linear regression with custom priors
   spec = linear_reg().set_engine("pymc", priors={
       'intercept': normal(mu=0, sigma=10),
       'coefficients': student_t(nu=3, mu=0, sigma=2.5),
       'sigma': half_cauchy(beta=5)
   })

   fit = spec.fit(train, 'y ~ x1 + x2')

   # Extract outputs
   outputs, coefs, stats = fit.extract_outputs()

   # PyMC engines name their coefficient columns term / estimate / std_error /
   # lower_ci / upper_ci (sklearn engines use variable / coefficient)
   print("Posterior means:")
   print(coefs[['term', 'estimate']])

Credible Intervals
------------------

.. code-block:: python

   # Point predictions (posterior mean)
   preds_point = fit.predict(test, type='numeric')

   # 95% credible intervals
   preds_ci = fit.predict(test, type='conf_int')
   print(preds_ci[['.pred', '.pred_lower', '.pred_upper']])

   # Full posterior samples
   preds_posterior = fit.predict(test, type='posterior')
   print(f"Posterior shape: {preds_posterior.shape}")

   # Posterior predictive (includes observation noise)
   preds_predictive = fit.predict(test, type='predictive')

Hierarchical Models
-------------------

.. code-block:: python

   # Panel data with multiple stores
   stores = pd.concat([
       pd.DataFrame({
           'store_id': f'store_{i}',
           'x1': np.random.randn(50),
           'x2': np.random.randn(50),
           'y': (i + np.random.randn(50)*0.5) + np.random.randn(50)*2
       }) for i in range(5)
   ])

   # Hierarchical model with partial pooling
   spec = linear_reg().set_engine("pymc_hierarchical",
       group_col='store_id',
       priors={
           'intercept': normal(mu=0, sigma=10),
           'coefficients': normal(mu=0, sigma=5),
           'sigma': half_cauchy(beta=5),
           'group_sigma': half_cauchy(beta=2)  # Group-level variance
       }
   )

   fit = spec.fit(stores, 'y ~ x1 + x2')

   # Per-group coefficients
   outputs, coefs, stats = fit.extract_outputs()
   print(coefs.groupby('group')[['term', 'estimate']].head())

MCMC Diagnostics
----------------

.. code-block:: python

   from py_bayes.diagnostics import check_convergence
   import arviz as az

   # Check convergence
   diagnostics = check_convergence(fit)
   print(diagnostics)

   # Access ArviZ InferenceData
   # (posterior_samples is the ArviZ InferenceData; fit_data['summary'] is a DataFrame)
   idata = fit.fit_data['posterior_samples']

   # ArviZ summary
   summary = az.summary(idata)
   print(summary)

   # Trace plots
   az.plot_trace(idata)

   # Posterior plots
   az.plot_posterior(idata)

Prior Sensitivity Analysis
--------------------------

.. code-block:: python

   from py_bayes.analysis import compare_priors

   # Define prior sets to compare
   prior_sets = {
       'weakly_informative': {
           'coefficients': normal(mu=0, sigma=10)
       },
       'regularizing': {
           'coefficients': student_t(nu=3, mu=0, sigma=2.5)
       },
       'strong': {
           'coefficients': normal(mu=0, sigma=1)
       }
   }

   # Compare across metrics
   comparison = compare_priors(
       train, 'y ~ x1 + x2',
       prior_sets=prior_sets,
       metrics=['rmse', 'mae']
   )

   print("Prior Comparison:")
   print(comparison)

Bayesian GLMs
-------------

.. code-block:: python

   from py_parsnip import poisson_bayes, logistic_bayes

   # Poisson regression for count data
   count_data = pd.DataFrame({
       'x1': np.random.randn(100),
       'x2': np.random.randn(100),
       'count': np.random.poisson(5, 100)
   })

   poisson_fit = poisson_bayes().fit(count_data, 'count ~ x1 + x2')
   outputs, coefs, stats = poisson_fit.extract_outputs()

   # Logistic regression for binary outcomes
   binary_data = pd.DataFrame({
       'x1': np.random.randn(100),
       'x2': np.random.randn(100),
       'outcome': np.random.binomial(1, 0.5, 100)
   })

   logistic_fit = logistic_bayes().fit(binary_data, 'outcome ~ x1 + x2')
   outputs, coefs, stats = logistic_fit.extract_outputs()

Workflow Integration
--------------------

.. code-block:: python

   from py_workflows import workflow

   # Create workflow with Bayesian model
   wf = (
       workflow()
       .add_formula("y ~ x1 + x2")
       .add_model(linear_reg().set_engine("pymc", priors={
           'intercept': normal(mu=0, sigma=10),
           'coefficients': normal(mu=0, sigma=5),
           'sigma': half_cauchy(beta=5)
       }))
   )

   # Fit and evaluate
   fit = wf.fit(train)
   fit = fit.evaluate(test)

   outputs, coefs, stats = fit.extract_outputs()

See Also
--------

* :doc:`../user_guide/bayesian` - Bayesian modeling guide
* :doc:`../api/bayes` - Bayesian API reference
