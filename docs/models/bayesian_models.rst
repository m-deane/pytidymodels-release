Bayesian Models
===============

py-tidymodels provides 4 Bayesian modeling approaches via PyMC integration.

linear_reg() with pymc Engine
-----------------------------

**Purpose**: Bayesian linear regression with custom priors

**Engine**: pymc

**Parameters**:
- priors: Dictionary specifying priors for intercept, coefficients, sigma
- draws: Number of MCMC samples (default 2000)
- tune: Tuning samples (default 1000)
- chains: Number of chains (default 4)
- target_accept: Target acceptance rate (default 0.9)

**Example**:

.. code-block:: python

   from py_parsnip import linear_reg
   from py_bayes.priors import normal, student_t, half_cauchy

   spec = linear_reg().set_engine("pymc", priors={
       'intercept': normal(mu=0, sigma=10),
       'coefficients': student_t(nu=3, mu=0, sigma=2.5),
       'sigma': half_cauchy(beta=5)
   })

   fit = spec.fit(train, "y ~ x1 + x2")

   # Get credible intervals
   preds = fit.predict(test, type='conf_int')

linear_reg() with pymc_hierarchical Engine
------------------------------------------

**Purpose**: Hierarchical Bayesian models with partial pooling

**Engine**: pymc_hierarchical

**Use Cases**:
- Panel/grouped data
- Small sample sizes per group
- Shrinkage toward group mean

**Parameters**:
- group_col: Column defining groups
- priors: Dictionary including group_sigma

**Example**:

.. code-block:: python

   spec = linear_reg().set_engine("pymc_hierarchical",
       group_col='store_id',
       priors={
           'intercept': normal(mu=0, sigma=10),
           'coefficients': normal(mu=0, sigma=5),
           'sigma': half_cauchy(beta=5),
           'group_sigma': half_cauchy(beta=2)
       }
   )

   fit = spec.fit(panel_data, "sales ~ price")

poisson_bayes()
---------------

**Purpose**: Bayesian Poisson regression for count data

**Use Cases**:
- Count data with uncertainty quantification
- Rare events
- Credible intervals for rates

**Example**:

.. code-block:: python

   from py_parsnip import poisson_bayes

   spec = poisson_bayes()
   fit = spec.fit(count_data, "count ~ x1 + x2")

   # Full posterior for counts
   preds = fit.predict(test, type='predictive')

logistic_bayes()
----------------

**Purpose**: Bayesian logistic regression for binary outcomes

**Use Cases**:
- Binary classification with uncertainty
- Probability estimates with credible intervals
- Small sample classification

**Example**:

.. code-block:: python

   from py_parsnip import logistic_bayes

   spec = logistic_bayes()
   fit = spec.fit(binary_data, "outcome ~ x1 + x2")

   # Probability with intervals
   preds = fit.predict(test, type='conf_int')

Available Priors
----------------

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

Prediction Types
----------------

Four prediction types available:

1. **numeric**: Point predictions (posterior mean)
2. **conf_int**: Credible intervals (95% by default)
3. **posterior**: Full posterior samples
4. **predictive**: Posterior predictive (includes observation noise)

When to Use
-----------

**Bayesian linear regression**:
- Need uncertainty quantification
- Want to incorporate prior knowledge
- Small sample sizes
- Interested in parameter distributions

**Hierarchical models**:
- Panel/grouped data
- Varying coefficients by group
- Partial pooling benefits

**Bayesian GLMs**:
- Count/binary data with uncertainty
- Need credible intervals
- Prior knowledge about parameters

Comparison with Frequentist
---------------------------

.. list-table::
   :header-rows: 1

   * - Aspect
     - Bayesian
     - Frequentist
   * - Intervals
     - Credible (probability statements)
     - Confidence (coverage property)
   * - Priors
     - Explicit
     - None
   * - Small samples
     - Better behavior
     - May be unreliable
   * - Computation
     - MCMC (slower)
     - Direct (faster)
   * - Uncertainty
     - Full posterior
     - Point + SE

See Also
--------

* :doc:`../user_guide/bayesian` - Bayesian modeling guide
* :doc:`../api/bayes` - Complete API reference
* :doc:`../examples/bayesian_modeling` - Examples
