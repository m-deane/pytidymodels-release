"""Zero-inflated count regression.

statsmodels ``ZeroInflatedPoisson`` or ``ZeroInflatedNegativeBinomialP``.
"""

from typing import Literal

from py_parsnip.model_spec import ModelSpec

_DISTS = ("poisson", "negbin")
_INFLATION = ("logit", "probit")


def zero_inflated_reg(
    dist: Literal["poisson", "negbin"] = "poisson",
    inflation: Literal["logit", "probit"] = "logit",
    engine: str = "statsmodels",
) -> ModelSpec:
    """Create a zero-inflated count model specification.

    ``dist="negbin"`` uses ``ZeroInflatedNegativeBinomialP``. The inflation
    equation uses the same predictors as the count equation.
    """
    if dist not in _DISTS:
        raise ValueError("dist must be one of {0}, got {1!r}".format(_DISTS, dist))
    if inflation not in _INFLATION:
        raise ValueError("inflation must be one of {0}, got {1!r}".format(_INFLATION, inflation))

    return ModelSpec(
        model_type="zero_inflated_reg",
        engine=engine,
        mode="regression",
        args={"dist": dist, "inflation": inflation},
    )
