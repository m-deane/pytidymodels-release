"""
Generalized Linear Model specification

GLM extends linear regression to handle non-normal response distributions
through a link function and exponential family distribution.

Supports:
- statsmodels: GLM with various families and links

Parameters:
- family: Distribution family (gaussian, poisson, gamma, binomial, etc.)
- link: Link function (identity, log, logit, inverse, etc.)
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def glm(
    family: str = "gaussian",
    link: Optional[str] = None,
    engine: str = "statsmodels",
) -> ModelSpec:
    """
    Create a Generalized Linear Model specification.

    GLMs model the relationship between predictors and response through:
    - A random component (distribution family)
    - A systematic component (linear predictor)
    - A link function connecting mean to linear predictor

    Args:
        family: Distribution family for the response
            - "gaussian": Normal distribution (default)
            - "poisson": Poisson distribution (count data)
            - "gamma": Gamma distribution (positive continuous)
            - "binomial": Binomial distribution (binary/proportion)
            - "inverse_gaussian": Inverse Gaussian distribution
            - "negative_binomial": Negative binomial (overdispersed counts)
            - "tweedie": Tweedie distribution
        link: Link function (uses canonical link if not specified)
            - "identity": g(mu) = mu
            - "log": g(mu) = log(mu)
            - "logit": g(mu) = log(mu/(1-mu))
            - "inverse": g(mu) = 1/mu
            - "sqrt": g(mu) = sqrt(mu)
            - "probit": g(mu) = Phi^(-1)(mu)
            - "cloglog": g(mu) = log(-log(1-mu))
        engine: Computational engine to use (default "statsmodels")

    Returns:
        ModelSpec for GLM

    Examples:
        >>> # Gaussian GLM (equivalent to OLS)
        >>> spec = glm()

        >>> # Poisson regression for count data
        >>> spec = glm(family="poisson")

        >>> # Gamma regression with log link
        >>> spec = glm(family="gamma", link="log")

        >>> # Logistic regression. type='class' and type='prob' use a 0.5 threshold
        >>> # on the mean response. Other families stay on type='numeric'.
        >>> spec = glm(family="binomial", link="logit")
    """
    args = {"family": family}
    if link is not None:
        args["link"] = link

    return ModelSpec(
        model_type="glm",
        engine=engine,
        mode="regression",
        args=args,
    )
