"""Multivariate GARCH specification: CCC / DCC conditional correlation (``mgarch`` engine).

Python counterpart of R ``garchmodels::garch_multivariate_reg`` with the
``rmgarch`` DCC backend. Copula-GARCH and GO-GARCH are not implemented.
"""

from py_parsnip.model_spec import ModelSpec

VALID_TYPE = ("dcc", "ccc")
VALID_DIST = ("normal", "t")


def garch_multivariate_reg(
    type: str = "dcc",
    p: int = 1,
    q: int = 1,
    a_order: int = 1,
    b_order: int = 1,
    distribution: str = "normal",
    engine: str = "mgarch",
) -> ModelSpec:
    """
    Multivariate GARCH with constant (CCC) or dynamic (DCC) conditional correlation.

    The formula is multivariate, ``"r1 + r2 + r3 ~ date"`` (at least two outcome
    series, typically returns). Exogenous regressors are not supported: each
    series has a constant mean.

    Estimation is two-stage, as in ``rmgarch``:

    1. A univariate GARCH(p, q) is fitted to each series with ``arch``
       (``p`` = ARCH / alpha lags, ``q`` = GARCH / beta lags, the same convention
       as :func:`garch_reg`), giving standardized residuals ``z_t``.
    2. ``type="ccc"`` (Bollerslev 1990): the constant correlation matrix is the
       sample correlation of ``z_t``. ``type="dcc"`` (Engle 2002):
       ``Q_t = (1 - sum a - sum b) Qbar + sum_j a_j z_{t-j} z_{t-j}' + sum_j b_j Q_{t-j}``
       with ``Qbar`` the sample second moment of ``z_t`` (correlation targeting),
       ``R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}``; ``a`` (``a_order`` lags) and
       ``b`` (``b_order`` lags) maximise the Gaussian DCC quasi-likelihood subject to
       ``a, b >= 0`` and ``sum a + sum b < 1``.

    ``distribution`` sets the univariate innovation law (``"normal"`` or Student
    ``"t"``). The correlation stage always uses the Gaussian quasi-likelihood, so
    with ``"t"`` the reported log-likelihood is the two-stage composite
    (sum of univariate t log-likelihoods + Gaussian correlation term).

    Predictions (``fit.predict(new_data, type=...)``, one row per forecast step):

    - ``"numeric"``: ``.pred_<series>``, ``.pred_<series>_variance``,
      ``.pred_<series>_volatility``.
    - ``"conf_int"``: the numeric columns plus ``.pred_<series>_lower`` /
      ``_upper`` from the marginal innovation quantiles (``alpha`` = tail prob).
    - ``"correlation"``: long table, one row per step and series pair
      (``series_1 < series_2``) with ``.pred_correlation``.
    - ``"covariance"``: long table, one row per step and pair (including the
      diagonal) with ``.pred_covariance``.

    DCC correlation forecasts use the Engle & Sheppard (2001) mean-reverting
    approximation ``R_{T+k} = (1 - theta^{k-1}) Rbar + theta^{k-1} R_{T+1}`` with
    ``theta = sum a + sum b``.
    """
    if type not in VALID_TYPE:
        raise ValueError(f"type must be one of {VALID_TYPE}, got {type!r}")
    if distribution not in VALID_DIST:
        raise ValueError(f"distribution must be one of {VALID_DIST}, got {distribution!r}")
    for name, value in (("p", p), ("q", q), ("a_order", a_order), ("b_order", b_order)):
        if int(value) != value or int(value) < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")

    return ModelSpec(
        model_type="garch_multivariate_reg",
        engine=engine,
        mode="regression",
        args={
            "type": type,
            "p": int(p),
            "q": int(q),
            "a_order": int(a_order),
            "b_order": int(b_order),
            "distribution": distribution,
        },
    )
