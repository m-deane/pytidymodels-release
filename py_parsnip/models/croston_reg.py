"""Croston's method regression model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec

_VALID_METHODS = ("classic", "optimized", "sba", "tsb")


def croston_reg(
    method: str = "classic",
    alpha: Optional[float] = None,
    engine: str = "statsforecast",
) -> ModelSpec:
    """
    Create a Croston's method regression model specification.

    Croston's method is designed for intermittent demand forecasting
    where many time periods have zero demand.

    Parameters
    ----------
    method : str, default="classic"
        Croston variant: "classic", "optimized", "sba" or "tsb" (Teunter-Syntetos-Babai: smooths
        demand probability every period, so it decays through runs of zeros).
        For "tsb", alpha (default 0.1) smooths both probability and size.
    alpha : float, optional
        SES smoothing parameter in (0, 1], applied to both the demand-size and
        inter-demand-interval components. Only meaningful for
        method="classic"/"sba" (statsforecast hardcodes their SES smoothing to
        0.1 unless overridden here). If None, those methods use statsforecast's
        default alpha=0.1. For method="optimized", CrostonOptimized already
        fits its own per-component optimal alphas, so a supplied alpha is
        ignored (with a UserWarning).
    engine : str, default="statsforecast"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for Croston regression.
    """
    if method not in _VALID_METHODS:
        raise ValueError(f"method must be one of {list(_VALID_METHODS)}, got {method!r}")
    args = {
        "method": method,
        "alpha": alpha,
    }

    return ModelSpec(
        model_type="croston_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
