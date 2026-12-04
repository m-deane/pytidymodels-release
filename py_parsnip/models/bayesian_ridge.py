"""
Bayesian Ridge Regression model specification

Bayesian linear regression with automatic regularization through
prior distributions on coefficients.

Supports:
- sklearn: BayesianRidge

Parameters (tidymodels naming):
- alpha_1, alpha_2: Hyperparameters for prior on alpha (noise precision)
- lambda_1, lambda_2: Hyperparameters for prior on lambda (coefficient precision)
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def bayesian_ridge(
    alpha_1: float = 1e-6,
    alpha_2: float = 1e-6,
    lambda_1: float = 1e-6,
    lambda_2: float = 1e-6,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create a Bayesian Ridge regression model specification.

    Bayesian Ridge regression estimates a probabilistic model of the
    regression problem using priors on the precision of noise and
    coefficients. It automatically determines the optimal regularization
    through evidence maximization.

    Args:
        alpha_1: Shape parameter for Gamma prior on noise precision
        alpha_2: Inverse scale parameter for Gamma prior on noise precision
        lambda_1: Shape parameter for Gamma prior on coefficient precision
        lambda_2: Inverse scale parameter for Gamma prior on coefficient precision
        engine: Computational engine to use (default "sklearn")

    Returns:
        ModelSpec for Bayesian Ridge regression

    Examples:
        >>> # Default priors
        >>> spec = bayesian_ridge()

        >>> # Custom priors for more regularization
        >>> spec = bayesian_ridge(lambda_1=1e-4, lambda_2=1e-4)
    """
    args = {
        "alpha_1": alpha_1,
        "alpha_2": alpha_2,
        "lambda_1": lambda_1,
        "lambda_2": lambda_2,
    }

    return ModelSpec(
        model_type="bayesian_ridge",
        engine=engine,
        mode="regression",
        args=args,
    )
