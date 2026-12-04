"""Neural network autoregression (nnetar).

A feed-forward network on lags of the outcome, with optional seasonal lags.
The engine is scikit-learn's ``MLPRegressor`` — no extra dependency.
"""

from py_parsnip.model_spec import ModelSpec


def nnetar_reg(
    non_seasonal_ar: int = 2,
    seasonal_period: int = 0,
    seasonal_ar: int = 1,
    hidden_units: int = 2,
    decay: float = 0.1,
    repeats: int = 1,
    max_iter: int = 200,
    engine: str = "sklearn",
) -> ModelSpec:
    """Create an nnetar model specification.

    ``seasonal_period=0`` means no seasonal lags. ``repeats`` fits that many
    networks from different seeds and averages their forecasts. ``decay`` is
    the L2 penalty (sklearn ``alpha``).
    """
    if int(non_seasonal_ar) < 1:
        raise ValueError("non_seasonal_ar must be >= 1, got {0}".format(non_seasonal_ar))
    if int(seasonal_period) < 0:
        raise ValueError("seasonal_period must be >= 0, got {0}".format(seasonal_period))
    if int(seasonal_ar) < 0:
        raise ValueError("seasonal_ar must be >= 0, got {0}".format(seasonal_ar))
    if int(hidden_units) < 1:
        raise ValueError("hidden_units must be >= 1, got {0}".format(hidden_units))
    if float(decay) < 0:
        raise ValueError("decay must be >= 0, got {0}".format(decay))
    if int(repeats) < 1:
        raise ValueError("repeats must be >= 1, got {0}".format(repeats))
    if int(max_iter) < 1:
        raise ValueError("max_iter must be >= 1, got {0}".format(max_iter))

    args = {
        "non_seasonal_ar": int(non_seasonal_ar),
        "seasonal_period": int(seasonal_period),
        "seasonal_ar": int(seasonal_ar),
        "hidden_units": int(hidden_units),
        "decay": float(decay),
        "repeats": int(repeats),
        "max_iter": int(max_iter),
    }

    return ModelSpec(
        model_type="nnetar_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
