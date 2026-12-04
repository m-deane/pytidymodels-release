"""Diagnostic tools for Bayesian models."""

from py_bayes.diagnostics.convergence import check_convergence
from py_bayes.diagnostics.posterior_predictive import posterior_predictive_check

__all__ = ["check_convergence", "posterior_predictive_check"]
