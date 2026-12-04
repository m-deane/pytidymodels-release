"""Markov-switching regression / autoregression model specification (statsmodels)."""

from py_parsnip.model_spec import ModelSpec


def markov_switch_reg(
    k_regimes: int = 2,
    order: int = 0,
    switching_variance: bool = True,
    switching_exog: bool = True,
    search_reps: int = 10,
    engine: str = "statsmodels",
) -> ModelSpec:
    """
    Hamilton regime-switching model.

    ``order=0`` fits ``statsmodels`` ``MarkovRegression`` (regime-specific intercept,
    optional regime-specific slopes and variance). ``order>0`` fits
    ``MarkovAutoregression`` (AR(order) with regime-switching mean). ``extract_outputs``
    adds smoothed regime probabilities (``prob_regime_<k>``) and the most likely
    ``regime`` to ``outputs``; transition probabilities are in ``coefficients``.

    Forecasting beyond the training window is available for ``order=0`` only
    (regime probabilities are propagated through the transition matrix and the
    forecast is the probability-weighted mixture; intervals are mixture quantiles).
    """
    if k_regimes < 2:
        raise ValueError("k_regimes must be >= 2")
    if order < 0:
        raise ValueError("order must be >= 0")
    args = {
        "k_regimes": int(k_regimes),
        "order": int(order),
        "switching_variance": bool(switching_variance),
        "switching_exog": bool(switching_exog),
        "search_reps": int(search_reps),
    }
    return ModelSpec(model_type="markov_switch_reg", engine=engine, mode="regression", args=args)
