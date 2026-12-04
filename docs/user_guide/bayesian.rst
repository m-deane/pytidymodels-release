Bayesian Modeling
=================

py-tidymodels integrates with PyMC for Bayesian inference, providing probabilistic models with uncertainty quantification.

Overview
--------

The py-bayes package provides:

* Bayesian linear regression with custom priors
* Hierarchical models with partial pooling
* Bayesian Poisson GLM for count data
* Bayesian logistic regression
* Prior specification DSL
* MCMC diagnostics (Rhat, ESS, divergences)
* Prior sensitivity analysis

Quick Start
-----------

.. code-block:: python

   from py_parsnip import linear_reg
   from py_bayes.priors import normal, student_t, half_cauchy

   # Bayesian linear regression with custom priors
   spec = linear_reg().set_engine("pymc", priors={
       'intercept': normal(mu=0, sigma=10),
       'coefficients': student_t(nu=3, mu=0, sigma=2.5),
       'sigma': half_cauchy(beta=5)
   })

   fit = spec.fit(data, 'y ~ x1 + x2')

   # Get predictions with uncertainty
   preds = fit.predict(test, type='conf_int')  # 95% credible intervals

Available Engines
-----------------

pymc Engine
~~~~~~~~~~~

Standard Bayesian linear regression:

.. code-block:: python

   spec = linear_reg().set_engine("pymc", priors={
       'intercept': normal(mu=0, sigma=10),
       'coefficients': normal(mu=0, sigma=5),
       'sigma': half_cauchy(beta=5)
   })

   # MCMC sampling options
   spec = linear_reg().set_engine("pymc",
       priors={...},
       draws=2000,      # Number of samples
       tune=1000,       # Tuning samples
       chains=4,        # Number of chains
       target_accept=0.9
   )

pymc_hierarchical Engine
~~~~~~~~~~~~~~~~~~~~~~~~

Hierarchical models with partial pooling:

.. code-block:: python

   spec = linear_reg().set_engine("pymc_hierarchical",
       group_col='store_id',
       priors={
           'intercept': normal(mu=0, sigma=10),
           'coefficients': normal(mu=0, sigma=5),
           'sigma': half_cauchy(beta=5),
           'group_sigma': half_cauchy(beta=2)  # Group-level variance
       }
   )

   fit = spec.fit(data, 'sales ~ price + promotion')

   # Per-group coefficients
   outputs, coefs, stats = fit.extract_outputs()

Bayesian GLMs
~~~~~~~~~~~~~

.. code-block:: python

   from py_parsnip import poisson_bayes, logistic_bayes

   # Poisson regression for count data
   poisson_fit = poisson_bayes().fit(count_data, 'count ~ x1 + x2')

   # Logistic regression for binary outcomes
   logistic_fit = logistic_bayes().fit(binary_data, 'outcome ~ x1 + x2')

Prior Specification
-------------------

Available prior distributions:

.. code-block:: python

   from py_bayes.priors import (
       normal,       # Normal(mu, sigma)
       student_t,    # Student-t(nu, mu, sigma)
       half_cauchy,  # Half-Cauchy(beta)
       half_normal,  # Half-Normal(sigma)
       exponential,  # Exponential(lam)
       uniform,      # Uniform(lower, upper)
       gamma,        # Gamma(alpha, beta)
       beta          # Beta(alpha, beta)
   )

   priors = {
       'intercept': normal(mu=0, sigma=10),
       'coefficients': student_t(nu=3, mu=0, sigma=2.5),
       'sigma': half_cauchy(beta=5)
   }

Prediction Types
----------------

Four prediction types available:

.. code-block:: python

   # Point predictions (posterior mean)
   preds = fit.predict(test, type='numeric')

   # Credible intervals (95% by default)
   preds = fit.predict(test, type='conf_int')

   # Full posterior samples
   preds = fit.predict(test, type='posterior')

   # Posterior predictive samples (includes observation noise)
   preds = fit.predict(test, type='predictive')

MCMC Diagnostics
----------------

Check convergence:

.. code-block:: python

   from py_bayes.diagnostics import check_convergence

   # Check Rhat, ESS, divergences
   diagnostics = check_convergence(fit)
   print(diagnostics)

   # Access ArviZ InferenceData
   idata = fit.model_fit['idata']

   # ArviZ summary
   import arviz as az
   summary = az.summary(idata)

Prior Sensitivity Analysis
--------------------------

Compare models with different priors:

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

   # Compare
   comparison = compare_priors(
       data, 'y ~ x1 + x2',
       prior_sets=prior_sets,
       metrics=['rmse', 'mae']
   )

Workflow Integration
--------------------

Bayesian models work with workflows:

.. code-block:: python

   from py_workflows import workflow

   wf = (
       workflow()
       .add_formula("sales ~ price + promotion")
       .add_model(linear_reg().set_engine("pymc", priors={...}))
   )

   fit = wf.fit(train)
   fit = fit.evaluate(test)
   outputs, coefs, stats = fit.extract_outputs()

Best Practices
--------------

1. **Start with weakly informative priors**: Use student_t(nu=3) for coefficients
2. **Check convergence**: Rhat < 1.01, ESS > 400
3. **Use sufficient samples**: At least 1000 post-warmup per chain
4. **Run multiple chains**: 4 chains for convergence diagnostics
5. **Consider hierarchical models**: When data has group structure

See Also
--------

* :doc:`../api/bayes` - Complete API reference
* :doc:`../examples/bayesian_modeling` - Detailed examples
