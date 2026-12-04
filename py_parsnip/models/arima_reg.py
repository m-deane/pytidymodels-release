"""
ARIMA regression model specification

ARIMA (AutoRegressive Integrated Moving Average) is a classic time series model
that handles trend and autocorrelation through differencing, AR, and MA terms.

Parameters (tidymodels naming):
- seasonal_period: Seasonality period (e.g., 12 for monthly data with yearly seasonality)
- non_seasonal_ar: Number of non-seasonal AR terms (p)
- non_seasonal_differences: Number of non-seasonal differences (d)
- non_seasonal_ma: Number of non-seasonal MA terms (q)
- seasonal_ar: Number of seasonal AR terms (P)
- seasonal_differences: Number of seasonal differences (D)
- seasonal_ma: Number of seasonal MA terms (Q)

This creates SARIMA model: ARIMA(p,d,q)(P,D,Q)[m]
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def arima_reg(
    seasonal_period: Optional[int] = None,
    non_seasonal_ar: Optional[int] = None,
    non_seasonal_differences: int = 0,
    non_seasonal_ma: Optional[int] = None,
    seasonal_ar: int = 0,
    seasonal_differences: int = 0,
    seasonal_ma: int = 0,
    with_intercept: bool = True,
    engine: str = "statsmodels",
) -> ModelSpec:
    """
    Create an ARIMA model specification.

    ARIMA models time series by combining:
    - AR (AutoRegressive): Value depends on past values
    - I (Integrated): Differencing to make series stationary
    - MA (Moving Average): Value depends on past errors

    This function supports full SARIMA(p,d,q)(P,D,Q)[m] specifications,
    replacing the deprecated sarimax_reg() function.

    Args:
        seasonal_period: Number of periods in seasonal cycle (e.g., 12 for monthly)
        non_seasonal_ar: AR order (p) - number of past values to use.
            - On the manual "statsmodels" engine this is the EXACT order; unset
              (None) defaults to 0 -> ARIMA(0,d,0). Pass an int to override.
            - On the auto-search engines (auto_arima / statsforecast) this is the
              MAX-order CAP for the search; unset (None) is resolved at fit time
              to a conservative, frequency/length-aware cap instead of the
              library's flat max_p=5.
        non_seasonal_differences: Differencing order (d) - times to difference
        non_seasonal_ma: MA order (q) - number of past errors to use.
            - Same dual meaning as non_seasonal_ar (exact order on statsmodels;
              max-order cap, resolved when unset, on the auto-search engines).
        seasonal_ar: Seasonal AR order (P)
        seasonal_differences: Seasonal differencing order (D)
        seasonal_ma: Seasonal MA order (Q)
        with_intercept: Whether to include an intercept/constant term (default True).
            Maps to statsmodels trend="c" (True) or trend="n" (False).
        engine: Computational engine (default "statsmodels")

    Returns:
        ModelSpec for ARIMA regression

    Examples:
        >>> # ARIMA(1,1,1) - simple ARIMA
        >>> spec = arima_reg(
        ...     non_seasonal_ar=1,
        ...     non_seasonal_differences=1,
        ...     non_seasonal_ma=1
        ... )

        >>> # SARIMA(1,1,1)(1,1,1)[12] - with seasonality
        >>> spec = arima_reg(
        ...     seasonal_period=12,
        ...     non_seasonal_ar=1,
        ...     non_seasonal_differences=1,
        ...     non_seasonal_ma=1,
        ...     seasonal_ar=1,
        ...     seasonal_differences=1,
        ...     seasonal_ma=1
        ... )

        >>> # Auto ARIMA (engine-specific)
        >>> spec = arima_reg().set_engine("auto_arima")

    Note:
        - For non-seasonal data, leave seasonal parameters at 0
        - seasonal_period is required if using seasonal components
        - Differencing (d, D) removes trend/seasonality
        - This function replaces the deprecated sarimax_reg()
    """
    # Validate parameter types and ranges.
    # non_seasonal_ar / non_seasonal_ma accept None (the "auto, resolve me" sentinel):
    #   - On the AUTO-SEARCH engines (auto_arima / statsforecast) these tidymodels
    #     params double as the max-order CAPS for the search; leaving them unset lets
    #     the central frequency-adaptive resolver fill a conservative, frequency/length-
    #     aware cap at FIT time (instead of the library's flat max_p=max_q=5).
    #   - On the manual "statsmodels" engine these are the EXACT (p, q) orders; an unset
    #     value maps to 0 below to preserve the historical ARIMA(0,0,0) default exactly.
    for param_name, val in [
        ("non_seasonal_ar", non_seasonal_ar),
        ("non_seasonal_differences", non_seasonal_differences),
        ("non_seasonal_ma", non_seasonal_ma),
        ("seasonal_ar", seasonal_ar),
        ("seasonal_differences", seasonal_differences),
        ("seasonal_ma", seasonal_ma),
    ]:
        if val is None:
            continue
        if not isinstance(val, int) or val < 0:
            raise ValueError(f"{param_name} must be a non-negative integer, got {val!r}")

    if seasonal_period is not None:
        if not isinstance(seasonal_period, int) or seasonal_period < 1:
            raise ValueError(
                f"seasonal_period must be a positive integer or None, got {seasonal_period!r}"
            )

    # Auto-search engines treat (p, q) as caps -> route unset values to the resolver by
    # OMITTING them. The manual statsmodels engine treats them as exact orders -> map
    # unset to 0 (the historical default) so manual ARIMA(0,0,0) behaviour is preserved.
    auto_search = engine in ("auto_arima", "statsforecast")

    args = {
        "seasonal_period": seasonal_period,
        "non_seasonal_differences": non_seasonal_differences,
        "seasonal_ar": seasonal_ar,
        "seasonal_differences": seasonal_differences,
        "seasonal_ma": seasonal_ma,
        "with_intercept": with_intercept,
    }

    if non_seasonal_ar is not None:
        args["non_seasonal_ar"] = non_seasonal_ar
    elif not auto_search:
        args["non_seasonal_ar"] = 0  # manual exact-order default

    if non_seasonal_ma is not None:
        args["non_seasonal_ma"] = non_seasonal_ma
    elif not auto_search:
        args["non_seasonal_ma"] = 0  # manual exact-order default

    return ModelSpec(
        model_type="arima_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
