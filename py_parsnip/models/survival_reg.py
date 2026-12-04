"""Censored (survival) regression model specification."""

from typing import Optional

from py_parsnip.model_spec import ModelSpec


def survival_reg(
    dist: Optional[str] = None,
    penalty: Optional[float] = None,
    engine: str = "lifelines",
) -> ModelSpec:
    """
    Create a censored (survival) regression model specification.

    Port of R ``censored::survival_reg()``. The outcome is a ``(time, event)``
    pair rather than a single scalar, so this model uses py-parsnip's **raw
    path** (``fit_raw``/``predict_raw``) — the same path the time series models
    use — and is fitted through a formula whose left-hand side names both
    columns.

    Accepted formula forms (all equivalent)::

        "Surv(week, arrest) ~ fin + age + prio"
        "week + arrest ~ fin + age + prio"
        "week ~ fin + age + prio"           # with event_col via set_args()

    Parameters
    ----------
    dist : str, optional
        Assumed distribution of the survival times. Determines which
        ``lifelines`` fitter backs the model:

        =================== ==============================================
        ``dist``            lifelines fitter
        =================== ==============================================
        ``None`` (default)  ``WeibullAFTFitter`` (same default as R)
        ``"weibull"``       ``WeibullAFTFitter``
        ``"lognormal"``     ``LogNormalAFTFitter``
        ``"loglogistic"``   ``LogLogisticAFTFitter``
        ``"cox"`` /         ``CoxPHFitter`` — semi-parametric proportional
        ``"coxph"``         hazards; makes no distributional assumption
        =================== ==============================================

        The three AFT (accelerated failure time) fitters model
        ``log(time)`` directly, so their coefficients are time-scale
        (acceleration) effects. ``CoxPHFitter``'s coefficients are
        **log-hazard-ratios** instead — a positive coefficient means a
        higher hazard and therefore *shorter* survival.

        ``"exponential"`` is accepted by R's ``survival_reg()`` but
        ``lifelines`` ships no exponential AFT *regression* fitter (only the
        univariate ``ExponentialFitter``), so it raises a ``ValueError`` at
        fit time rather than silently substituting a Weibull.
    penalty : float, optional
        Amount of regularization. Maps to the fitter's ``penalizer``
        (an elastic-net style penalty on the coefficients). Default: None ->
        the lifelines default of ``0.0`` (no penalty).
    engine : str, default="lifelines"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for censored regression.

    Notes
    -----
    ``event_col`` and ``time_col`` may also be supplied through
    :meth:`ModelSpec.set_args` instead of the formula, mirroring how the time
    series models accept ``date_col``.

    Examples
    --------
    >>> from py_parsnip import survival_reg
    >>> spec = survival_reg()
    >>> spec = survival_reg(dist="lognormal", penalty=0.1)
    >>> spec = survival_reg(dist="cox")
    """
    args = {}
    if dist is not None:
        args["dist"] = dist
    if penalty is not None:
        args["penalty"] = penalty  # type: ignore[assignment]

    return ModelSpec(
        model_type="survival_reg",
        engine=engine,
        mode="censored",
        args=args,
    )


def proportional_hazards(
    penalty: Optional[float] = None,
    engine: str = "lifelines",
) -> ModelSpec:
    """
    Cox proportional hazards model.

    Thin wrapper around :func:`survival_reg` with ``dist="cox"``. Coefficients
    are log-hazard-ratios. Prediction intervals use ``type="pred_int"``.

    Parameters
    ----------
    penalty : float, optional
        Elastic-net style penalty passed through as ``survival_reg(penalty=)``.
    engine : str, default="lifelines"
        Engine to use for fitting.
    """
    return survival_reg(dist="cox", penalty=penalty, engine=engine)
