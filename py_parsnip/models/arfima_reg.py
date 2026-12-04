"""
ARFIMA regression model specification

ARFIMA(p, d, q) — AutoRegressive Fractionally Integrated Moving Average — is an
ARMA(p, q) model applied to a *fractionally* differenced series::

    phi(L) (1 - L)^d (w_t - mu) = theta(L) e_t,    e_t ~ N(0, sigma^2)

with a real-valued memory parameter ``d``. For ``0 < d < 0.5`` the series is
stationary with long memory (hyperbolically decaying autocorrelations), for
``-0.5 < d < 0`` it is anti-persistent, and ``d = 0`` reduces to ARMA. This is
the model rugarch's ``arfimaspec`` fits (the R garchmodels mean model).

``w_t`` is the outcome after ``non_seasonal_differences`` *integer* differences
(``0`` by default), so ``non_seasonal_differences=1`` with ``fractional_d`` in
(-0.5, 0.5) covers total memory in (0.5, 1.5).

Raw-path time series model, like ``arima_reg``: it needs a date column (or a
DatetimeIndex). Exogenous regressors in the formula (``y ~ x1 + x2``) are
handled as regression with ARFIMA errors, estimated in two steps (OLS for the
regression, then ARFIMA on the OLS residuals).
"""

from typing import Optional, Union

from py_parsnip.model_spec import ModelSpec

_METHODS = ("whittle", "css")


def arfima_reg(
    non_seasonal_ar: int = 0,
    fractional_d: Optional[Union[float, str]] = "estimate",
    non_seasonal_ma: int = 0,
    non_seasonal_differences: int = 0,
    with_intercept: bool = True,
    method: str = "whittle",
    engine: str = "mle",
) -> ModelSpec:
    """Create an ARFIMA(p, d, q) model specification.

    Args:
        non_seasonal_ar: AR order ``p`` (exact order, non-negative int).
        fractional_d: The fractional memory parameter ``d``.
            - ``"estimate"`` (default) or ``None``: estimate ``d`` jointly with
              the ARMA parameters, constrained to (-0.5, 0.5).
            - a float in (-0.5, 0.5): hold ``d`` fixed and estimate only the
              ARMA parameters.
        non_seasonal_ma: MA order ``q`` (exact order, non-negative int).
        non_seasonal_differences: Integer differences applied before the
            fractional filter (default 0).
        with_intercept: Estimate a mean ``mu`` for the (integer-differenced)
            series. ``False`` fixes ``mu = 0``.
        method: Estimation criterion.
            - ``"whittle"`` (default): frequency-domain Whittle approximation to
              the exact Gaussian likelihood (fast; consistent and asymptotically
              efficient for ``d``).
            - ``"css"``: conditional sum of squares — the series is passed
              through the AR(infinity) filter ``theta(L)^-1 phi(L) (1-L)^d``
              (binomial expansion over the full available history) and the sum
              of squared one-step errors is minimised jointly over ``d`` and
              the ARMA parameters.
        engine: Computational engine (default ``"mle"``; numpy/scipy only).

    Returns:
        ModelSpec for ARFIMA regression.

    Examples:
        >>> spec = arfima_reg()                                   # ARFIMA(0,d,0), d estimated
        >>> spec = arfima_reg(non_seasonal_ar=1)                  # ARFIMA(1,d,0)
        >>> spec = arfima_reg(fractional_d=0.3, non_seasonal_ma=1)  # d held at 0.3
        >>> fit = spec.fit(df, "y ~ date")
        >>> fit.fit_data["d"]                                     # estimated memory
        >>> fit.predict(future_df, type="conf_int")
    """
    for name, val in (
        ("non_seasonal_ar", non_seasonal_ar),
        ("non_seasonal_ma", non_seasonal_ma),
        ("non_seasonal_differences", non_seasonal_differences),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")

    if fractional_d is None:
        fractional_d = "estimate"
    if isinstance(fractional_d, str):
        if fractional_d.strip().lower() != "estimate":
            raise ValueError(
                f"fractional_d must be 'estimate', None or a float in (-0.5, 0.5), "
                f"got {fractional_d!r}"
            )
        fractional_d = "estimate"
    elif isinstance(fractional_d, bool) or not isinstance(fractional_d, (int, float)):
        raise ValueError(
            f"fractional_d must be 'estimate', None or a float in (-0.5, 0.5), "
            f"got {fractional_d!r}"
        )
    else:
        fractional_d = float(fractional_d)
        if not -0.5 < fractional_d < 0.5:
            raise ValueError(f"fractional_d must lie in (-0.5, 0.5), got {fractional_d!r}")

    method = str(method).strip().lower()
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")

    args = {
        "non_seasonal_ar": non_seasonal_ar,
        "fractional_d": fractional_d,
        "non_seasonal_ma": non_seasonal_ma,
        "non_seasonal_differences": non_seasonal_differences,
        "with_intercept": bool(with_intercept),
        "method": method,
    }

    return ModelSpec(
        model_type="arfima_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
