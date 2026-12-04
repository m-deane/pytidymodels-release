"""Hurdle count regression.

statsmodels ``HurdleCountModel`` (added in statsmodels 0.14). The zero
process and the positive-count process are estimated separately.
"""

from typing import Literal

from py_parsnip.model_spec import ModelSpec

_DISTS = ("poisson", "negbin")


def hurdle_reg(
    dist: Literal["poisson", "negbin"] = "poisson",
    zerodist: Literal["poisson", "negbin"] = "poisson",
    engine: str = "statsmodels",
) -> ModelSpec:
    """Create a hurdle count model specification.

    ``dist`` is the positive-count distribution. ``zerodist`` is the
    distribution used for the hurdle (zero vs positive) equation.
    """
    if dist not in _DISTS:
        raise ValueError("dist must be one of {0}, got {1!r}".format(_DISTS, dist))
    if zerodist not in _DISTS:
        raise ValueError("zerodist must be one of {0}, got {1!r}".format(_DISTS, zerodist))

    return ModelSpec(
        model_type="hurdle_reg",
        engine=engine,
        mode="regression",
        args={"dist": dist, "zerodist": zerodist},
    )
