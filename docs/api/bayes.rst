py-bayes: Bayesian Modeling
===========================

Bayesian modeling with PyMC backend for probabilistic inference.

Overview
--------

The py-bayes package provides Bayesian modeling capabilities using PyMC, including:

* Bayesian linear regression with custom priors
* Hierarchical models with partial pooling
* Bayesian Poisson GLM for count data
* Bayesian logistic regression
* Prior specification DSL
* MCMC diagnostics (Rhat, ESS, divergences)
* Prior sensitivity analysis

Engines
-------

.. automodule:: py_bayes.engines.pymc_linear_reg
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_bayes.engines.pymc_hierarchical
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_bayes.engines.pymc_poisson
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_bayes.engines.pymc_logistic
   :members:
   :undoc-members:
   :show-inheritance:

Priors
------

.. automodule:: py_bayes.priors.prior_spec
   :members:
   :undoc-members:
   :show-inheritance:

Diagnostics
-----------

.. automodule:: py_bayes.diagnostics.convergence
   :members:
   :undoc-members:
   :show-inheritance:

Analysis
--------

.. automodule:: py_bayes.analysis.prior_sensitivity
   :members:
   :undoc-members:
   :show-inheritance:

Usage Example
-------------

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

   # Get posterior samples
   preds = fit.predict(test, type='posterior')

   # Hierarchical models
   hier_spec = linear_reg().set_engine("pymc_hierarchical", group_col='store_id')
   hier_fit = hier_spec.fit(data, 'sales ~ price + promotion')

Read next
---------

..
   api-read-next:start

The PyMC engines are ``pymc``, ``pymc_hierarchical``, and the Poisson and logistic specs.

* :doc:`Bayesian modeling <../user_guide/bayesian>`
* Textbook chapter ``22-bayesian-modeling`` (Bayesian modeling)
* Textbook chapter ``41-dynamic-reg-and-online-bayes`` (Time-varying regression and sequential Bayes update)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   PymcLinearRegEngine()
       PyMC engine for Bayesian linear regression. Supports: - Flexible prior specifications via string DSL - MCMC sampling with multiple chains - Credible intervals - Posterior and posterior predictive sampling - Comprehens...
   PymcHierarchicalEngine()
       PyMC engine for Hierarchical Bayesian linear regression. Implements partial pooling where each group has its own parameters drawn from common hyperprior distributions. This approach: - Shares information across groups...
   PymcPoissonEngine()
       PyMC engine for Bayesian Poisson regression. Models count data using Poisson likelihood with log link: log(λ) = α + βX y ~ Poisson(λ) where λ is the rate parameter (expected count).
   PymcLogisticEngine()
       PyMC engine for Bayesian Logistic regression. Models binary outcomes using Bernoulli likelihood with logit link: logit(p) = α + βX y ~ Bernoulli(p) where p is the probability of the positive class (y=1).
   parse_prior(prior_spec: str) -> Dict[str, Any]
       Parse prior specification string into dictionary. Args: prior_spec: Prior specification string (e.g., "normal(0, 10)") Returns: Dictionary with distribution name and parameters Examples: >>> parse_prior("normal(0, 10)...
   get_default_priors() -> Dict[str, str]
       Get default prior specifications for linear regression. Returns: Dictionary with default priors for intercept, coefs, and sigma
   check_convergence(fit, rhat_threshold: float = 1.01, ess_threshold: float = 400.0, warn: bool = True) -> Dict[str, Any]
       Check convergence diagnostics for Bayesian model fit. Args: fit: ModelFit object with Bayesian model rhat_threshold: Maximum acceptable Rhat value (default: 1.01) ess_threshold: Minimum acceptable ESS value (default:...
   compare_priors(model_spec: py_parsnip.model_spec.ModelSpec, data: pandas.core.frame.DataFrame, formula: str, priors: Dict[str, Dict[str, str]], test_data: Optional[pandas.core.frame.DataFrame] = None, metrics: Optional[Any] = None, draws: int = 1000, tune: int = 500, chains: int = 2, verbose: bool = True) -> pandas.core.frame.DataFrame
       Compare multiple prior specifications on the same model and data. Fits the same Bayesian model with different prior specifications and compares: - Posterior means and SDs - Prediction performance (if test_data provide...

..
   api-signature-catalog:end
