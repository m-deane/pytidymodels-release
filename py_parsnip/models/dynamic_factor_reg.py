"""Dynamic factor model for a small panel of series."""

from py_parsnip.model_spec import ModelSpec


def dynamic_factor_reg(
    k_factors: int = 1,
    factor_order: int = 1,
    error_order: int = 0,
    engine: str = "statsmodels",
) -> ModelSpec:
    """Create a dynamic-factor specification.

    Formula syntax is multivariate: ``"y1 + y2 ~ ."``. ``k_factors`` must be
    strictly less than the number of outcomes. ``factor_order`` is the AR
    order of the factors. ``error_order`` is the AR order of the idiosyncratic
    noise (0 leaves it white).
    """
    if int(k_factors) < 1:
        raise ValueError("k_factors must be >= 1, got {0}".format(k_factors))
    if int(factor_order) < 1:
        raise ValueError("factor_order must be >= 1, got {0}".format(factor_order))
    if int(error_order) < 0:
        raise ValueError("error_order must be >= 0, got {0}".format(error_order))

    return ModelSpec(
        model_type="dynamic_factor_reg",
        engine=engine,
        mode="regression",
        args={
            "k_factors": int(k_factors),
            "factor_order": int(factor_order),
            "error_order": int(error_order),
        },
    )
