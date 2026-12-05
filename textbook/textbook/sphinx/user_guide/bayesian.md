# Bayesian Modeling

py-tidymodels integrates with PyMC for Bayesian inference, providing probabilistic models with uncertainty quantification.

## Overview

The py-bayes package provides:

* Bayesian linear regression with custom priors
* Hierarchical models with partial pooling
* Bayesian Poisson GLM for count data
* Bayesian logistic regression
* Prior specification DSL
* MCMC diagnostics (Rhat, ESS, divergences)
* Prior sensitivity analysis

## Quick Start

```python
from py_parsnip import linear_reg

# Priors are string specs parsed by py_bayes.priors.parse_prior.
spec = linear_reg().set_engine(
    "pymc",
    prior_intercept="normal(0, 10)",
    prior_coefs="student_t(3, 0, 2.5)",
    prior_sigma="half_cauchy(5)",
)
print(spec)
```

## Available Engines

### pymc Engine

Standard Bayesian linear regression. Sampling options (`draws`, `tune`, `chains`, `target_accept`) are engine arguments. This example only builds the spec:

```python
from py_parsnip import linear_reg

spec = linear_reg().set_engine(
    "pymc",
    prior_intercept="normal(0, 10)",
    prior_coefs="normal(0, 5)",
    prior_sigma="half_cauchy(5)",
)
print(spec)

spec = linear_reg().set_engine(
    "pymc",
    prior_coefs="normal(0, 5)",
    draws=2000,
    tune=1000,
    chains=4,
    target_accept=0.9,
)
print(spec.engine, spec.args["draws"], spec.args["chains"])
```

### pymc_hierarchical Engine

Hierarchical models with partial pooling. `group_col` names the grouping column used when the spec is fit:

```python
from py_parsnip import linear_reg

spec = linear_reg().set_engine(
    "pymc_hierarchical",
    group_col="store_id",
    prior_intercept="normal(0, 10)",
    prior_fixed_coefs="normal(0, 5)",
    prior_sigma="half_cauchy(5)",
    prior_group_intercept_sd="half_cauchy(2)",
)
print(spec)
print(spec.args["group_col"])
```

### Bayesian GLMs

`poisson_bayes` and `logistic_bayes` use the `pymc` engine. Constructing them does not sample:

```python
from py_parsnip import poisson_bayes, logistic_bayes

poisson_spec = poisson_bayes()
logistic_spec = logistic_bayes()
print(poisson_spec.model_type, poisson_spec.engine)
print(logistic_spec.model_type, logistic_spec.engine)
```

## Prior Specification

Available prior distributions:

```python
# Priors are string specs (py_bayes.priors.parse_prior). Supported:
#   "normal(mu, sigma)", "student_t(nu, mu, sigma)", "half_cauchy(beta)",
#   "exponential(lam)", "gamma(alpha, beta)", "beta(alpha, beta)",
#   "uniform(lower, upper)"

priors = {
    "prior_intercept": "normal(0, 10)",
    "prior_coefs": "student_t(3, 0, 2.5)",
    "prior_sigma": "half_cauchy(5)",
}
print(sorted(priors))
```

## Prediction Types

Four prediction types are available on a fitted Bayesian model: `numeric` (posterior mean), `conf_int` (credible intervals), `posterior`, and `predictive` (posterior predictive, including observation noise).

```python
from py_parsnip import linear_reg

spec = linear_reg().set_engine("pymc", prior_coefs="normal(0, 5)")
prediction_types = ("numeric", "conf_int", "posterior", "predictive")
print(spec.engine)
print(prediction_types)
```

## MCMC Diagnostics

`check_convergence` reads Rhat, ESS, and divergences from a fitted Bayesian model. It needs ArviZ and a posterior, so this snippet only shows the callable:

```python
import importlib.util
import inspect

from py_bayes.diagnostics import check_convergence

print(inspect.signature(check_convergence))
print("arviz installed:", importlib.util.find_spec("arviz") is not None)
```

## Prior Sensitivity Analysis

`compare_priors` fits one spec under several prior sets. Building the spec and the prior map does not sample:

```python
from py_bayes.analysis import compare_priors
from py_parsnip import linear_reg
from py_yardstick import metric_set, rmse, mae

prior_sets = {
    "weakly_informative": {"prior_coefs": "normal(0, 10)"},
    "regularizing": {"prior_coefs": "student_t(3, 0, 2.5)"},
    "strong": {"prior_coefs": "normal(0, 1)"},
}
spec = linear_reg().set_engine("pymc")
metrics = metric_set(rmse, mae)
print(spec)
print(sorted(prior_sets))
print(compare_priors.__name__, metrics)
```

## Workflow Integration

Bayesian models work with workflows. The workflow below is ready to fit; fitting it runs MCMC:

```python
from py_parsnip import linear_reg
from py_workflows import workflow

wf = (
    workflow()
    .add_formula("sales ~ price + promotion")
    .add_model(linear_reg().set_engine("pymc", prior_coefs="normal(0, 5)"))
)
print(wf)
```

## Best Practices

1. **Start with weakly informative priors**: Use student_t(nu=3) for coefficients
2. **Check convergence**: Rhat < 1.01, ESS > 400
3. **Use sufficient samples**: At least 1000 post-warmup per chain
4. **Run multiple chains**: 4 chains for convergence diagnostics
5. **Consider hierarchical models**: When data has group structure

## Deeper Dives

Chapter 49 (priors, diagnostics, predict types, posterior predictive checks, the hierarchical, Poisson and logistic engines) and Chapter 51 (`dynamic_reg`, sequential updating) run these engines with printed output. The default priors assume standardised data; on an unscaled target a default-prior fit converged yet had a test RMSE of 86.4 against 21.6 with scaled priors. Dashboard: `poisson_bayes` and `logistic_bayes` are in the model catalogue; SHAP for PyMC models is not available there.

## See Also

* [bayes](../api/bayes.md) - Complete API reference
* [bayesian modeling](../examples/bayesian_modeling.md) - Detailed examples
