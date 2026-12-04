"""Theta method regression model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec

VALID_DECOMPOSITION_TYPES = ("additive", "multiplicative")


def theta_reg(
    seasonal_period: Optional[int] = None,
    decomposition_type: str = "multiplicative",
    engine: str = "statsforecast",
) -> ModelSpec:
    """
    Create a Theta method regression model specification.

    The Theta method decomposes a time series using two theta lines
    and combines them for forecasting.

    Parameters
    ----------
    seasonal_period : int, optional
        Period of the seasonal component.
    decomposition_type : str, default="multiplicative"
        Type of seasonal decomposition ("multiplicative" or "additive").
    engine : str, default="statsforecast"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for Theta regression.
    """
    if decomposition_type not in VALID_DECOMPOSITION_TYPES:
        raise ValueError(
            f"decomposition_type must be one of {list(VALID_DECOMPOSITION_TYPES)}, "
            f"got {decomposition_type!r}"
        )

    args = {
        "seasonal_period": seasonal_period,
        "decomposition_type": decomposition_type,
    }

    return ModelSpec(
        model_type="theta_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
