"""Dynamic (time-varying-coefficient) Bayesian regression model specification.

A Dynamic Linear Model (DLM) / time-varying-parameter regression: unlike
``linear_reg``, the intercept and each predictor's coefficient are allowed to
drift smoothly over time (a Gaussian random walk per parameter, following
West & Harrison's Dynamic Linear Models / the classic Kalman-filter state-
space formulation for time-varying regression). Use this when the
relationship between predictors and the outcome is not believed to be fixed
across the whole training window -- e.g. a marketing elasticity that fades,
or a macro relationship that shifts regime.

Optionally, two extra unobserved-component states can be switched on (both
default OFF, so existing fits are unchanged):

* ``trend=True`` adds a local linear trend -- the level gains its own slope
  state, which itself follows a random walk (optionally damped via
  ``damped_trend=True``, which estimates a damping factor ``phi_trend``).
* ``seasonal=True`` with ``seasonal_period=s`` adds a time-varying seasonal
  state: each of the ``s`` season effects follows a random walk across
  cycles, re-centred to sum to zero within each cycle for identifiability
  against the level.

Currently implemented via the ``pymc`` engine only (PyMC ``GaussianRandomWalk``
priors, MCMC-sampled). Requires a date column (this is a raw-path time
series model like ``arima_reg``/``prophet_reg``, not a standard mold/forge
model like ``linear_reg``).
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def dynamic_reg(
    prior_coef_drift: Optional[str] = None,
    prior_sigma: Optional[str] = None,
    trend: bool = False,
    damped_trend: bool = False,
    seasonal: bool = False,
    seasonal_period: Optional[int] = None,
    prior_level_drift: Optional[str] = None,
    prior_trend_drift: Optional[str] = None,
    prior_seasonal_drift: Optional[str] = None,
    engine: str = "pymc",
) -> ModelSpec:
    """
    Create a dynamic (time-varying-coefficient) Bayesian regression specification.

    Args:
        prior_coef_drift: Prior DSL string (see py_bayes.priors.parse_prior)
            for the standard deviation of EACH coefficient's per-step
            Gaussian random walk innovation -- controls how fast the
            intercept/coefficients are allowed to drift over time. Smaller
            values -> smoother, more slowly-changing coefficients; larger
            values -> coefficients can swing more freely (approaching an
            independent-per-timestep fit as the value grows). Default
            "half_cauchy(0.1)" if omitted.
        prior_sigma: Prior DSL string for the observation-noise standard
            deviation (same role as linear_reg's pymc prior_sigma). Default
            "half_cauchy(2.5)" if omitted.
        trend: If True, add a local linear trend state on top of the level
            (level_t = level_{t-1} + slope_{t-1} + noise, with the slope
            itself a random walk). Default False -- the level-only random
            walk of earlier releases.
        damped_trend: If True (requires ``trend=True``), estimate a damping
            factor ``phi_trend`` in (0, 1] on the slope recursion, so the
            trend decays rather than extrapolating linearly forever.
        seasonal: If True, add a time-varying seasonal state. Requires
            ``seasonal_period``.
        seasonal_period: Number of steps in one seasonal cycle (e.g. 12 for
            monthly-of-year, 7 for day-of-week). Required when
            ``seasonal=True``; must be >= 2.
        prior_level_drift: Prior DSL string for the level state's innovation
            SD when ``trend=True``. Defaults to a half-Cauchy scaled to the
            series' step-to-step variation, which keeps the level from
            absorbing the regression signal on non-unit-scale data.
        prior_trend_drift: Prior DSL string for the slope state's innovation
            SD. Same data-scaled half-Cauchy default (tighter than the level).
        prior_seasonal_drift: Prior DSL string for the seasonal state's
            innovation SD. Same data-scaled half-Cauchy default.
        engine: Computational engine (default "pymc"; currently the only
            supported engine for this model type).

    Returns:
        ModelSpec for dynamic regression.

    Examples:
        >>> from py_parsnip import dynamic_reg
        >>> spec = dynamic_reg().set_engine(
        ...     "pymc", chains=2, draws=1000, tune=1000, progressbar=False
        ... )
        >>> wf = workflow().add_formula("sales ~ price + advertising").add_model(spec)
        >>> fit = wf.fit(train_data)  # train_data needs a date column
        >>> # Coefficients at any training date:
        >>> fit.fit.fit_data["coef_trace"]["beta_price"]  # shape (n_obs,) posterior means
        >>> # Forecasting beyond the training window holds the LAST estimated
        >>> # state constant (standard DLM extrapolation practice):
        >>> preds = fit.predict(future_data)

        With the optional unobserved components switched on, forecasts are
        drawn from the posterior predictive (states propagated forward per
        posterior draw) rather than held constant:

        >>> spec = dynamic_reg(trend=True, damped_trend=True,
        ...                    seasonal=True, seasonal_period=12)
    """
    if damped_trend and not trend:
        raise ValueError("damped_trend=True requires trend=True")
    if seasonal:
        if seasonal_period is None:
            raise ValueError("seasonal=True requires seasonal_period to be set")
        if int(seasonal_period) < 2:
            raise ValueError(f"seasonal_period must be >= 2, got {seasonal_period}")
    elif seasonal_period is not None:
        raise ValueError("seasonal_period was given but seasonal=False")

    args = {}
    if prior_coef_drift is not None:
        args["prior_coef_drift"] = prior_coef_drift
    if prior_sigma is not None:
        args["prior_sigma"] = prior_sigma
    if trend:
        args["trend"] = True  # type: ignore[assignment]
        if damped_trend:
            args["damped_trend"] = True  # type: ignore[assignment]
    if seasonal:
        args["seasonal"] = True  # type: ignore[assignment]
        args["seasonal_period"] = int(seasonal_period)  # type: ignore[arg-type,assignment]
    for key, value in (
        ("prior_level_drift", prior_level_drift),
        ("prior_trend_drift", prior_trend_drift),
        ("prior_seasonal_drift", prior_seasonal_drift),
    ):
        if value is not None:
            args[key] = value

    return ModelSpec(
        model_type="dynamic_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
