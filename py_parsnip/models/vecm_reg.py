"""Vector error-correction model (VECM) for cointegrated series."""

from typing import Literal

from py_parsnip.model_spec import ModelSpec

_DETERMINISTIC = ("n", "co", "ci", "lo", "li")


def vecm_reg(
    k_ar_diff: int = 1,
    coint_rank: int = 1,
    deterministic: Literal["n", "co", "ci", "lo", "li"] = "n",
    engine: str = "statsmodels",
) -> ModelSpec:
    """Create a VECM specification.

    Formula syntax is multivariate: ``"y1 + y2 ~ x"`` (at least two outcomes).
    ``k_ar_diff`` is the number of lagged differences. ``coint_rank`` must be
    at least 1 and strictly less than the number of outcomes. ``deterministic``
    follows statsmodels: ``n`` none, ``co`` constant outside the cointegrating
    relation, ``ci`` constant inside, ``lo`` / ``li`` the linear-trend variants.
    """
    if int(k_ar_diff) < 0:
        raise ValueError("k_ar_diff must be >= 0, got {0}".format(k_ar_diff))
    if int(coint_rank) < 1:
        raise ValueError("coint_rank must be >= 1, got {0}".format(coint_rank))
    if deterministic not in _DETERMINISTIC:
        raise ValueError(
            "deterministic must be one of {0}, got {1!r}".format(_DETERMINISTIC, deterministic)
        )

    return ModelSpec(
        model_type="vecm_reg",
        engine=engine,
        mode="regression",
        args={
            "k_ar_diff": int(k_ar_diff),
            "coint_rank": int(coint_rank),
            "deterministic": deterministic,
        },
    )
