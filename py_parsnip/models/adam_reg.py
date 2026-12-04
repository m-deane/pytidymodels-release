"""ADAM (Augmented Dynamic Adaptive Model) specification.

ADAM is Ivan Svetunkov's single-source-of-error state-space framework that
estimates ETS, ARIMA and regression components **jointly in one model**,
under a **selectable error distribution**. That joint estimation is what
separates it from the existing model types:

* ``exp_smoothing`` fits an ETS structure only.
* ``arima_reg`` fits an ARIMA (optionally with exogenous regressors) only.
* ``arima_boost`` / ``ets_boost`` chain a second model onto the first model's
  residuals -- a two-stage pipeline, not one likelihood.
* ``adam_reg`` puts the ETS states, the ARIMA polynomial and the regression
  coefficients in a **single state-space recursion estimated under one
  likelihood**, so the components are identified against one another instead
  of being fitted sequentially.

The second distinguishing feature is the error distribution. Classical ETS
and ARIMA assume Gaussian errors. ADAM maximises the likelihood of a chosen
distribution -- Normal, Laplace, S, Generalised Normal, Log-Normal, Inverse
Gaussian or Gamma -- which changes both the parameter estimates and, notably,
the **prediction intervals**, which are computed under that distribution
rather than from a Normal approximation. Use a heavy-tailed choice
(``"laplace"``, ``"s"``) for outlier-prone series, or a positive-support
choice (``"gamma"``, ``"inverse_gaussian"``, ``"lognormal"``) for strictly
positive data such as demand or intermittent sales.

Backed by the ``smooth`` package (``openforecast-org/smooth``), the author's
own Python port of the R ``smooth::adam`` implementation.

.. note::
   ``adam_reg`` **is** registered in the React dashboard. This required bumping
   the HuggingFace Space base image from ``python:3.10-slim`` to
   ``python:3.11-slim``, because ``smooth`` declares
   ``requires_python >= 3.11``; see ``react-dashboard/deploy/Dockerfile``.

Install the optional dependency with ``pip install "py-tidymodels[adam]"``.
"""

from typing import Any, Dict, Optional

from py_parsnip.model_spec import ModelSpec

#: ``error``/``trend``/``season`` value -> ADAM model-string component.
#: ``"Z"`` asks ADAM to select the component by information criterion.
_COMPONENT_CODES = {
    None: "Z",
    "auto": "Z",
    "select": "Z",
    "none": "N",
    "additive": "A",
    "multiplicative": "M",
}

_TREND_EXTRA_CODES = {
    "damped_additive": "Ad",
    "damped_multiplicative": "Md",
    "damped": "Zd",
    "damped_auto": "Zd",
}

#: Friendly name -> ``smooth`` distribution code.
_DISTRIBUTIONS = {
    None: None,
    "default": "default",
    "normal": "dnorm",
    "gaussian": "dnorm",
    "laplace": "dlaplace",
    "s": "ds",
    "gnorm": "dgnorm",
    "generalised_normal": "dgnorm",
    "generalized_normal": "dgnorm",
    "lognormal": "dlnorm",
    "log_normal": "dlnorm",
    "inverse_gaussian": "dinvgauss",
    "invgauss": "dinvgauss",
    "gamma": "dgamma",
}

_RAW_DISTRIBUTIONS = {
    "default",
    "dnorm",
    "dlaplace",
    "ds",
    "dgnorm",
    "dlnorm",
    "dinvgauss",
    "dgamma",
}


def _resolve_component(value: Optional[str], name: str, allow_damped: bool) -> str:
    if value is None:
        return "Z"
    key = str(value).strip().lower()
    if allow_damped and key in _TREND_EXTRA_CODES:
        return _TREND_EXTRA_CODES[key]
    if key in _COMPONENT_CODES:
        return _COMPONENT_CODES[key]
    # Allow raw ADAM codes through for users who know the model string syntax.
    raw = str(value).strip()
    valid_raw = {"A", "M", "N", "Z", "X", "Y", "C", "P", "F"}
    if raw in valid_raw or (
        allow_damped and len(raw) == 2 and raw[0] in valid_raw and raw[1] == "d"
    ):
        return raw
    allowed = sorted(k for k in _COMPONENT_CODES if k is not None)
    if allow_damped:
        allowed += sorted(_TREND_EXTRA_CODES)
    raise ValueError(
        f"adam_reg {name} must be one of {allowed} (or a raw ADAM code), got {value!r}"
    )


def _resolve_distribution(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    raw = str(value).strip()
    if raw in _RAW_DISTRIBUTIONS:
        return raw
    key = raw.lower()
    if key in _DISTRIBUTIONS:
        return _DISTRIBUTIONS[key]
    allowed = sorted(k for k in _DISTRIBUTIONS if k is not None)
    raise ValueError(
        f"adam_reg distribution must be one of {allowed} "
        f"(or a raw smooth code from {sorted(_RAW_DISTRIBUTIONS)}), got {value!r}"
    )


def _resolve_orders(orders: Any) -> Optional[Dict[str, Any]]:
    if orders is None:
        return None
    if isinstance(orders, dict):
        unknown = set(orders) - {"ar", "i", "ma"}
        if unknown:
            raise ValueError(
                f"adam_reg orders keys must be a subset of ar/i/ma, got {sorted(unknown)}"
            )
        return {k: orders[k] for k in ("ar", "i", "ma") if k in orders}
    if isinstance(orders, (tuple, list)):
        if len(orders) != 3:
            raise ValueError(
                f"adam_reg orders given as a sequence must be (p, d, q), got {len(orders)} element(s)"
            )
        return {"ar": orders[0], "i": orders[1], "ma": orders[2]}
    raise ValueError(
        f"adam_reg orders must be a dict or a (p, d, q) sequence, got {type(orders).__name__}"
    )


def adam_reg(
    error: Optional[str] = None,
    trend: Optional[str] = None,
    season: Optional[str] = None,
    distribution: Optional[str] = None,
    orders: Optional[Any] = None,
    engine: str = "smooth",
) -> ModelSpec:
    """Create an ADAM (Augmented Dynamic Adaptive Model) specification.

    ADAM estimates ETS states, ARIMA structure and exogenous regression
    coefficients jointly in one state-space model, under a selectable error
    distribution. This is a **raw-path time series model** (like ``arima_reg``
    / ``prophet_reg``): it requires a date column and is fitted through
    ``fit_raw``/``predict_raw``, not the standard mold/forge path.

    Args:
        error: ETS error component. ``None``/``"auto"`` (default) lets ADAM
            select it by information criterion; ``"additive"``,
            ``"multiplicative"``, or a raw ADAM code (``"A"``/``"M"``/``"Z"``).
            ADAM has no ``"none"`` error, so ``"none"`` is rejected downstream
            by ``smooth``.
        trend: ETS trend component. ``None``/``"auto"`` (default, selected),
            ``"none"``, ``"additive"``, ``"multiplicative"``,
            ``"damped_additive"``, ``"damped_multiplicative"`` or ``"damped"``
            (damped with the type selected).
        season: ETS seasonal component. ``None``/``"auto"`` (default,
            selected), ``"none"``, ``"additive"``, ``"multiplicative"``.
            The seasonal period is taken from the ``seasonal_period`` engine
            argument, or inferred from the date column's frequency.
        distribution: Error distribution the likelihood is maximised under --
            this is what makes ADAM's prediction intervals distribution-aware
            rather than Normal approximations. One of ``"normal"``,
            ``"laplace"``, ``"s"``, ``"gnorm"``, ``"lognormal"``,
            ``"inverse_gaussian"``, ``"gamma"``, or ``"default"`` (let ADAM
            pick from the error type). ``None`` (default) leaves the ``smooth``
            default in place.
        orders: ARIMA orders fitted **jointly with** the ETS states. Either a
            dict ``{"ar": p, "i": d, "ma": q}`` (each value may itself be a
            list, one entry per lag, e.g. ``{"ar": [1, 1]}`` for a
            non-seasonal plus a seasonal AR term) or a ``(p, d, q)`` sequence.
            ``None`` (default) fits no ARIMA component.
        engine: Computational engine (default ``"smooth"``; currently the only
            supported engine for this model type).

    Returns:
        ModelSpec for ADAM.

    Notes:
        Additional ``smooth.ADAM`` settings are passed through
        ``set_engine``/``set_args``: ``seasonal_period`` (int or list of ints
        -> ADAM ``lags``), ``ic`` (``"AIC"``/``"AICc"``/``"BIC"``/``"BICc"``),
        ``loss``, ``constant``, ``arima_select``, ``bounds``, ``regressors``,
        ``occurrence``, ``outliers``, ``initial``, ``persistence``, ``phi``,
        ``level`` (interval level for ``extract_outputs``) and ``nsim``.

    Examples:
        >>> from py_parsnip import adam_reg
        >>> # Fully automatic ETS+ARIMA selection under a Laplace likelihood:
        >>> spec = adam_reg(distribution="laplace", orders={"ar": 1, "i": 0, "ma": 1})
        >>> # Explicit ETS(A,Ad,A) with monthly seasonality:
        >>> spec = adam_reg(
        ...     error="additive", trend="damped_additive", season="additive"
        ... ).set_engine("smooth", seasonal_period=12)
    """
    error_code = _resolve_component(error, "error", allow_damped=False)
    trend_code = _resolve_component(trend, "trend", allow_damped=True)
    season_code = _resolve_component(season, "season", allow_damped=False)

    args: Dict[str, Any] = {"model": f"{error_code}{trend_code}{season_code}"}

    resolved_distribution = _resolve_distribution(distribution)
    if resolved_distribution is not None:
        args["distribution"] = resolved_distribution

    resolved_orders = _resolve_orders(orders)
    if resolved_orders is not None:
        args["orders"] = resolved_orders

    return ModelSpec(
        model_type="adam_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
