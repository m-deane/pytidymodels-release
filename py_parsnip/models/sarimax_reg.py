"""
SARIMAX regression model specification.

.. deprecated::
    sarimax_reg() is deprecated. Use arima_reg() instead, which supports all
    SARIMAX parameters including seasonal components.

SARIMAX (Seasonal AutoRegressive Integrated Moving Average with eXogenous variables)
is a comprehensive time series model that combines:
- AR (AutoRegressive) component
- I (Integrated/differencing) component
- MA (Moving Average) component
- Seasonal components for each of the above
- Support for exogenous (external) predictor variables

This model is ideal for:
- Time series with seasonal patterns
- Time series requiring differencing for stationarity
- Forecasting with external predictors
"""

import warnings
from typing import Optional
from py_parsnip.model_spec import ModelSpec


def sarimax_reg(
    non_seasonal_ar: Optional[int] = None,
    non_seasonal_differences: Optional[int] = None,
    non_seasonal_ma: Optional[int] = None,
    seasonal_ar: Optional[int] = None,
    seasonal_differences: Optional[int] = None,
    seasonal_ma: Optional[int] = None,
    seasonal_period: Optional[int] = None,
    with_intercept: bool = True,
    engine: str = "statsmodels",
) -> ModelSpec:
    """
    Specify a SARIMAX (Seasonal ARIMA with eXogenous variables) model.

    .. deprecated::
        sarimax_reg() is deprecated and will be removed in a future version.
        Use arima_reg() instead, which supports all SARIMAX parameters.

    SARIMAX models extend ARIMA by adding seasonal components and support for
    exogenous predictor variables. The model is specified as SARIMAX(p,d,q)(P,D,Q,m)
    where:
    - (p,d,q) are non-seasonal parameters
    - (P,D,Q,m) are seasonal parameters
    - m is the seasonal period

    Parameters
    ----------
    non_seasonal_ar : int, optional
        Order of non-seasonal autoregressive term (p). Number of lag observations
        to include in the model. Common values: 0-5.
    non_seasonal_differences : int, optional
        Degree of non-seasonal differencing (d). Number of times to difference
        the series to achieve stationarity. Common values: 0-2.
    non_seasonal_ma : int, optional
        Order of non-seasonal moving average term (q). Number of lagged forecast
        errors to include. Common values: 0-5.
    seasonal_ar : int, optional
        Order of seasonal autoregressive term (P). Number of seasonal lag
        observations to include. Common values: 0-2.
    seasonal_differences : int, optional
        Degree of seasonal differencing (D). Number of times to difference
        at seasonal lags. Common values: 0-1.
    seasonal_ma : int, optional
        Order of seasonal moving average term (Q). Number of seasonal lagged
        forecast errors to include. Common values: 0-2.
    seasonal_period : int, optional
        Number of time steps in a seasonal cycle (m). Examples:
        - 12 for monthly data with yearly seasonality
        - 7 for daily data with weekly seasonality
        - 4 for quarterly data with yearly seasonality
        - 24 for hourly data with daily seasonality
    with_intercept : bool, default=True
        Whether to include an intercept/constant term in the model.
        If True, includes drift in the differenced series.
    engine : str, default="statsmodels"
        Computational engine to use. Currently supports:
        - "statsmodels": Uses statsmodels.tsa.statespace.sarimax.SARIMAX

    Returns
    -------
    ModelSpec
        A model specification that can be fit to data.

    Examples
    --------
    **Migration to arima_reg (recommended):**

    >>> from py_parsnip import arima_reg
    >>> spec = arima_reg(
    ...     non_seasonal_ar=1,
    ...     non_seasonal_differences=1,
    ...     non_seasonal_ma=1,
    ...     seasonal_ar=1,
    ...     seasonal_differences=1,
    ...     seasonal_ma=1,
    ...     seasonal_period=12
    ... )

    **Legacy usage (deprecated):**

    >>> from py_parsnip import sarimax_reg
    >>> spec = sarimax_reg(
    ...     non_seasonal_ar=1,
    ...     non_seasonal_differences=1,
    ...     non_seasonal_ma=1,
    ...     seasonal_ar=1,
    ...     seasonal_differences=1,
    ...     seasonal_ma=1,
    ...     seasonal_period=12
    ... )

    Notes
    -----
    - sarimax_reg() is deprecated. Use arima_reg() instead, which accepts the
      same seasonal parameters (seasonal_ar, seasonal_differences, seasonal_ma,
      seasonal_period).
    - SARIMAX models require time series data with a datetime index or date column
    - The model automatically handles exogenous variables specified in the formula
    - Seasonal differencing is applied at lags of seasonal_period
    - Setting seasonal_period=None or 0 reduces to non-seasonal ARIMA
    - Model selection can be done via AIC/BIC comparison across different orders
    - For automatic order selection, consider using auto_arima engine with arima_reg()

    See Also
    --------
    arima_reg : ARIMA models with full seasonal support (preferred)
    varmax_reg : Multivariate VARMAX models
    exp_smoothing : Exponential smoothing models
    seasonal_reg : STL decomposition models
    """
    warnings.warn(
        "sarimax_reg() is deprecated and will be removed in a future version. "
        "Use arima_reg() instead, which supports all SARIMAX parameters. "
        "Example: arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1, "
        "seasonal_ar=1, seasonal_differences=1, seasonal_ma=1, seasonal_period=12)",
        FutureWarning,
        stacklevel=2,
    )
    args = {
        "non_seasonal_ar": non_seasonal_ar,
        "non_seasonal_differences": non_seasonal_differences,
        "non_seasonal_ma": non_seasonal_ma,
        "seasonal_ar": seasonal_ar,
        "seasonal_differences": seasonal_differences,
        "seasonal_ma": seasonal_ma,
        "seasonal_period": seasonal_period,
        "with_intercept": with_intercept,
    }

    return ModelSpec(model_type="sarimax_reg", engine=engine, mode="regression", args=args)
