"""
Auto CES (Complex Exponential Smoothing) model specification

Automatic selection of Complex Exponential Smoothing models which
extend traditional ETS by using complex-valued parameters.

Supports:
- statsforecast: AutoCES

Parameters:
- season_length: Length of seasonal period
- model: Specific CES model type
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec

_VALID_MODELS = ("Z", "N", "S", "P", "F")


def auto_ces(
    season_length: Optional[int] = None,
    model: str = "Z",
    engine: str = "statsforecast",
) -> ModelSpec:
    """
    Create an Auto CES (Complex Exponential Smoothing) model specification.

    CES uses complex-valued smoothing parameters to capture both level
    and growth rate dynamics. AutoCES automatically selects the best
    model specification.

    Args:
        season_length: Length of the seasonal period
            - None: no seasonality (default)
            - Integer: seasonal period (e.g., 12 for monthly)
        model: CES model type
            - "Z": Auto-select best model (default)
            - "N": Simple CES (no seasonality)
            - "S": Seasonal CES
            - "P": CES with polynomial trend
            - "F": Full CES model
        engine: Computational engine to use (default "statsforecast")

    Returns:
        ModelSpec for Auto CES forecasting

    Examples:
        >>> # Auto-select CES model
        >>> spec = auto_ces()

        >>> # Monthly seasonal data
        >>> spec = auto_ces(season_length=12)

        >>> # Force simple model
        >>> spec = auto_ces(model="N")
    """
    if model not in _VALID_MODELS:
        raise ValueError(f"model must be one of {list(_VALID_MODELS)}, got {model!r}")

    args = {"model": model}
    if season_length is not None:
        args["season_length"] = season_length  # type: ignore[assignment]

    return ModelSpec(
        model_type="auto_ces",
        engine=engine,
        mode="regression",
        args=args,
    )
