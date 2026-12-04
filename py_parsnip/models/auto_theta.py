"""
Auto Theta model specification

Automatic selection of the optimized Theta method for time series forecasting.
The Theta method decomposes a time series and applies different extrapolation
to different components.

Supports:
- statsforecast: AutoTheta

Parameters:
- season_length: Length of seasonal period
- decomposition_type: multiplicative or additive
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec

VALID_DECOMPOSITION_TYPES = ("additive", "multiplicative")


def auto_theta(
    season_length: Optional[int] = None,
    decomposition_type: str = "multiplicative",
    engine: str = "statsforecast",
) -> ModelSpec:
    """
    Create an Auto Theta model specification.

    The Theta method decomposes a time series using the theta coefficient,
    applies linear regression to modified series, then combines forecasts.
    AutoTheta automatically selects the optimal theta value.

    Args:
        season_length: Length of the seasonal period
            - None: no seasonality (default)
            - Integer: seasonal period (e.g., 12 for monthly, 7 for daily)
        decomposition_type: How to handle seasonality
            - "multiplicative": Seasonal effects multiply trend (default)
            - "additive": Seasonal effects add to trend
        engine: Computational engine to use (default "statsforecast")

    Returns:
        ModelSpec for Auto Theta forecasting

    Examples:
        >>> # Non-seasonal Theta
        >>> spec = auto_theta()

        >>> # Monthly seasonal data
        >>> spec = auto_theta(season_length=12)

        >>> # Weekly data with additive seasonality
        >>> spec = auto_theta(season_length=7, decomposition_type="additive")
    """
    if decomposition_type not in VALID_DECOMPOSITION_TYPES:
        raise ValueError(
            f"decomposition_type must be one of {list(VALID_DECOMPOSITION_TYPES)}, "
            f"got {decomposition_type!r}"
        )

    args = {"decomposition_type": decomposition_type}
    if season_length is not None:
        args["season_length"] = season_length  # type: ignore[assignment]

    return ModelSpec(
        model_type="auto_theta",
        engine=engine,
        mode="regression",
        args=args,
    )
