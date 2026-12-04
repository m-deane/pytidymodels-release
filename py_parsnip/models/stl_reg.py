"""STL decomposition regression model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def stl_reg(
    seasonal_period: Optional[int] = None,
    trend_deg: int = 1,
    seasonal_deg: int = 1,
    low_pass_deg: int = 1,
    robust: bool = False,
    engine: str = "statsmodels",
) -> ModelSpec:
    """
    Create an STL decomposition regression model specification.

    STL (Seasonal and Trend decomposition using Loess) decomposes a time series
    into trend, seasonal, and remainder components, then fits an ARIMA model
    to the seasonally-adjusted series.

    Parameters
    ----------
    seasonal_period : int, optional
        Period of the seasonal component. If None, inferred from frequency.
    trend_deg : int, default=1
        Degree of the LOESS smoother for the trend component.
    seasonal_deg : int, default=1
        Degree of the LOESS smoother for the seasonal component.
    low_pass_deg : int, default=1
        Degree of the LOESS smoother for the low-pass filter.
    robust : bool, default=False
        Whether to use robust fitting (downweights outliers).
    engine : str, default="statsmodels"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for STL regression.
    """
    if seasonal_period is not None and seasonal_period < 2:
        raise ValueError("seasonal_period must be >= 2")
    if trend_deg not in (0, 1):
        raise ValueError("trend_deg must be 0 or 1")
    if seasonal_deg not in (0, 1):
        raise ValueError("seasonal_deg must be 0 or 1")
    if low_pass_deg not in (0, 1):
        raise ValueError("low_pass_deg must be 0 or 1")

    args = {
        "seasonal_period": seasonal_period,
        "trend_deg": trend_deg,
        "seasonal_deg": seasonal_deg,
        "low_pass_deg": low_pass_deg,
        "robust": robust,
    }

    return ModelSpec(
        model_type="stl_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
