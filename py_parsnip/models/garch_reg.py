"""GARCH regression model specification (variance forecasting, ``arch`` engine)."""

from py_parsnip.model_spec import ModelSpec

VALID_MEAN = ("constant", "zero", "ar")
VALID_DIST = ("normal", "t", "skewt", "skewstudent", "ged")
VALID_VOL = ("garch", "gjr", "egarch", "aparch", "figarch", "harch")
VALID_RETURN_TYPE = ("none", "log_return", "diff")


def garch_reg(
    p: int = 1,
    q: int = 1,
    o: int = 0,
    mean: str = "constant",
    ar_lags: int = 1,
    distribution: str = "normal",
    return_type: str = "none",
    vol: str = "garch",
    power: float = 2.0,
    ma_order: int = 0,
    engine: str = "arch",
) -> ModelSpec:
    """
    Mean model plus GARCH(p, q) conditional variance.

    Exogenous regressors: any non-date predictors on the formula RHS
    (``"r ~ x1 + x2 + date"``) enter the *mean* equation (arch ``mean="LS"``
    for a constant/zero mean, ``mean="ARX"`` for ``mean="ar"``). Forecasting
    such a fit requires the future regressor values in ``new_data`` and raises
    ``ValueError`` when they are missing or non-finite.

    Unlike the other time-series models, the object of interest is the *variance*:
    ``predict`` returns the mean forecast in ``.pred`` and the h-step conditional
    variance in ``.pred_variance`` (volatility in ``.pred_volatility``). Intervals
    come from the forecast mean and variance under the chosen distribution.

    Parameters
    ----------
    p, q : int
        ARCH (lagged squared shock) and GARCH (lagged variance) orders.
    o : int, default 0
        Asymmetry order (``o=1`` gives GJR-GARCH).
    mean : {"constant", "zero", "ar"}
        Conditional mean model. ``"ar"`` uses ``ar_lags`` autoregressive lags.
    ar_lags : int
        Number of AR lags when ``mean="ar"``.
    distribution : {"normal", "t", "skewt", "skewstudent", "ged"}
        Error distribution. Student-t estimates ``nu``; Hansen's skewed t
        (``"skewt"``, alias ``"skewstudent"`` stored as ``"skewt"``) estimates
        ``eta`` and ``lambda``; the generalised error distribution (``"ged"``)
        estimates its shape ``nu``.
    return_type : {"none", "log_return", "diff"}
        How the outcome column is turned into the modelled series. ``"none"``
        means the outcome already is a return/difference series. ``"log_return"``
        takes ``100 * diff(log(y))`` and raises ``ValueError`` if any price is
        non-positive (e.g. the 2020-04-20 WTI print of -37.63); use ``"diff"``
        (price differences) for series that can go non-positive.
    vol : {"garch", "gjr", "egarch", "aparch", "figarch", "harch"}, default "garch"
        Conditional-variance model. ``"gjr"`` is GARCH with ``o >= 1`` (``o`` is
        raised to 1 if left at 0). ``"egarch"`` models log-variance (Nelson);
        ``"aparch"`` estimates the power ``delta`` (Ding-Granger-Engle; use
        ``o >= 1`` for asymmetry); ``"figarch"`` is fractionally integrated
        (estimates ``d``; needs ``p, q`` in {0, 1} and ``o = 0``); ``"harch"``
        is heterogeneous ARCH with lags ``1..p``. EGARCH/APARCH have no analytic
        multi-step variance forecast, so horizons > 1 use a seeded 1000-path
        simulation (deterministic across calls).
    power : float, default 2.0
        Power of the GARCH / GJR / FIGARCH recursion (``power=1`` with ``o=1`` is TARCH).
        Must be > 0. EGARCH, APARCH (which estimates its own ``delta``) and HARCH do not
        take a fixed power, so ``power != 2.0`` raises ``ValueError`` for them. Variance
        forecasts beyond one step with ``power != 2`` use the seeded simulation path.
    ma_order : int, default 0
        Moving-average order of the mean. The ``arch`` library has no MA (ARMA)
        mean model, so ``ma_order > 0`` is fitted in two steps: a ``statsmodels``
        ARIMA(``ar_lags`` if ``mean="ar"`` else 0, 0, ``ma_order``) mean model
        (constant unless ``mean="zero"``), then a zero-mean GARCH on its residuals.
        This is NOT joint maximum likelihood: the ARMA standard errors ignore the
        conditional heteroskedasticity and the GARCH standard errors treat the ARMA
        residuals as observed. Coefficients are reported as ``Const``, ``y[k]``,
        ``ma[k]`` followed by the variance parameters; ``log_likelihood`` / ``aic`` /
        ``bic`` are reported as ``garch_stage_*`` (they are not joint criteria) and
        ``estimation == "two_step"``. Not available with exogenous regressors
        (``NotImplementedError`` at fit) or ``engine="pymc"``.
    engine : str, default "arch"
        Requires ``pip install -e ".[garch]"``.
    """
    # FIGARCH(0,d,q) is valid; its own {0, 1} check below covers p.
    if (p < 1 and vol != "figarch") or p < 0 or q < 0 or o < 0:
        raise ValueError("p must be >= 1 (>= 0 for vol='figarch') and q, o must be >= 0")
    if mean not in VALID_MEAN:
        raise ValueError(f"mean must be one of {list(VALID_MEAN)}, got {mean!r}")
    if int(ma_order) < 0:
        raise ValueError("ma_order must be >= 0")
    if vol not in VALID_VOL:
        raise ValueError(f"vol must be one of {list(VALID_VOL)}, got {vol!r}")
    power = float(power)
    if not power > 0:
        raise ValueError(f"power must be > 0, got {power!r}")
    if vol in ("egarch", "aparch", "harch") and power != 2.0:
        raise ValueError(
            f"vol={vol!r} does not take a fixed power (APARCH estimates delta); leave power=2.0"
        )
    if vol == "gjr" and o == 0:
        o = 1
    if vol == "figarch":
        if p not in (0, 1) or q not in (0, 1):
            raise ValueError("vol='figarch' requires p and q in {0, 1}")
        if o != 0:
            raise ValueError("vol='figarch' has no asymmetry term; o must be 0")
    if distribution not in VALID_DIST:
        raise ValueError(f"distribution must be one of {list(VALID_DIST)}, got {distribution!r}")
    if distribution == "skewstudent":
        distribution = "skewt"
    if return_type not in VALID_RETURN_TYPE:
        raise ValueError(
            f"return_type must be one of {list(VALID_RETURN_TYPE)}, got {return_type!r}"
        )
    args = {
        "p": int(p),
        "q": int(q),
        "o": int(o),
        "mean": mean,
        "ar_lags": int(ar_lags),
        "distribution": distribution,
        "return_type": return_type,
        "vol": vol,
        "power": power,
        "ma_order": int(ma_order),
    }
    return ModelSpec(model_type="garch_reg", engine=engine, mode="regression", args=args)
