"""Unobserved-components model specification (statsmodels ``UnobservedComponents``)."""

from typing import Optional

from py_parsnip.model_spec import ModelSpec

VALID_LEVELS = (
    "irregular",
    "fixed intercept",
    "deterministic constant",
    "local level",
    "random walk",
    "fixed slope",
    "deterministic trend",
    "local linear deterministic trend",
    "random walk with drift",
    "local linear trend",
    "smooth trend",
    "random trend",
)


def unobs_comp_reg(
    level: str = "local level",
    seasonal_period: Optional[int] = None,
    stochastic_seasonal: bool = True,
    autoregressive: Optional[int] = None,
    engine: str = "statsmodels",
) -> ModelSpec:
    """
    Structural time-series model: stochastic level / trend (+ seasonal, AR, regression).

    ``level`` is any ``statsmodels`` specification string, e.g. ``"local level"``,
    ``"local linear trend"``, ``"smooth trend"``. Predictors named in the formula enter
    as regression effects. ``outputs`` gains smoothed ``level`` / ``trend`` /
    ``seasonal`` columns where the component exists; variances are in ``coefficients``.
    """
    if level not in VALID_LEVELS:
        raise ValueError(f"level must be one of {list(VALID_LEVELS)}, got {level!r}")
    if seasonal_period is not None and seasonal_period < 2:
        raise ValueError("seasonal_period must be >= 2 (or None)")
    args = {
        "level": level,
        "seasonal_period": seasonal_period,
        "stochastic_seasonal": bool(stochastic_seasonal),
        "autoregressive": autoregressive,
    }
    return ModelSpec(model_type="unobs_comp_reg", engine=engine, mode="regression", args=args)
