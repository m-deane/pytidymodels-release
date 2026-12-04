"""Stochastic volatility model specification (Bayesian, ``pymc`` engine)."""

from py_parsnip.model_spec import ModelSpec

VALID_MEAN = ("constant", "zero")
VALID_DIST = ("normal", "t")
VALID_RETURN_TYPE = ("none", "log_return", "diff")


def stoch_vol_reg(
    mean: str = "constant",
    distribution: str = "normal",
    return_type: str = "none",
    engine: str = "pymc",
) -> ModelSpec:
    """
    Stochastic volatility (SV) model with an AR(1) latent log-variance.

    Port of R ``bayesmodels::svm_reg`` / ``stochvol::svsample``::

        r_t = mu + x_t' beta + exp(h_t / 2) * z_t
        h_t = mu_h + phi * (h_{t-1} - mu_h) + sigma_h * eta_t,   eta_t ~ N(0, 1)

    Unlike GARCH, the variance has its own shock ``eta_t``; the latent path ``h`` is
    sampled jointly with ``mu_h``, ``phi`` (in (-1, 1)) and ``sigma_h`` by NUTS using a
    non-centred parameterisation. Raw-path time series model: needs a date column.

    ``predict`` returns ``.pred`` (posterior predictive mean), and for forecasts
    posterior predictive intervals with ``type="conf_int"``/``"pred_int"``, plus
    ``.pred_variance`` / ``.pred_volatility`` (posterior mean of ``exp(h_t)``).

    Parameters
    ----------
    mean : {"constant", "zero"}
        Mean of the return equation. Non-date predictors on the formula RHS enter
        the mean linearly (future values are then needed to forecast).
    distribution : {"normal", "t"}
        Distribution of ``z_t``; ``"t"`` estimates unit-variance Student-t ``nu > 2``.
    return_type : {"none", "log_return", "diff"}
        How the outcome becomes the modelled series (as in ``garch_reg``):
        ``"log_return"`` = ``100 * diff(log(y))``, ``"diff"`` = ``diff(y)``.
    engine : str, default "pymc"
        Requires the Bayesian extra: ``pip install -e ".[bayes]"``.

    Engine args (``set_engine("pymc", ...)``): ``draws``, ``tune``, ``chains``,
    ``target_accept``, ``random_seed``, ``progressbar``, ``pp_draws``, ``level``.

    Examples
    --------
    >>> spec = stoch_vol_reg().set_engine("pymc", draws=500, tune=500, chains=2)
    >>> fit = spec.fit(returns_df, "ret ~ date")
    >>> fit.predict(future_df, type="conf_int")  # .pred, .pred_lower, .pred_upper, .pred_variance
    """
    if mean not in VALID_MEAN:
        raise ValueError(f"mean must be one of {list(VALID_MEAN)}, got {mean!r}")
    if distribution not in VALID_DIST:
        raise ValueError(f"distribution must be one of {list(VALID_DIST)}, got {distribution!r}")
    if return_type not in VALID_RETURN_TYPE:
        raise ValueError(
            f"return_type must be one of {list(VALID_RETURN_TYPE)}, got {return_type!r}"
        )
    args = {"mean": mean, "distribution": distribution, "return_type": return_type}
    return ModelSpec(model_type="stoch_vol_reg", engine=engine, mode="regression", args=args)
