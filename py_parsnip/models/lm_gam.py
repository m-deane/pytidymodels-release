"""
LM + GAM residuals model specification

Stage 1: Linear model (OLS/Ridge/Lasso/ElasticNet) captures linear structure.
Stage 2: LinearGAM (pygam) on residuals captures remaining smooth non-linear patterns.

This is the complement of gam_boost (which is GAM first, then XGBoost on residuals).
Use lm_gam when you want a linear model as the primary story with a smooth correction term.
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def lm_gam(
    penalty: Optional[float] = None,
    mixture: Optional[float] = None,
    intercept: bool = True,
    n_splines: int = 10,
    select_splines: bool = False,
    engine: str = "hybrid_lm_gam",
) -> ModelSpec:
    """
    Create an LM + GAM residuals model specification.

    Fits a two-stage hybrid model:
      1. Linear model (OLS/Ridge/Lasso/ElasticNet) on X → y
      2. LinearGAM (pygam) on X → (y - linear_pred)
      Combined prediction: linear_pred + gam_correction

    Fitting requires the optional ``gam`` extra
    (``pip install "py-tidymodels[gam]"``). Importing this function and
    constructing the spec does not. Fitting without pygam raises ImportError.

    Args:
        penalty: Regularization strength for the linear stage.
            - None or 0.0 → OLS (no regularization)
            - >0 with mixture=0 → Ridge
            - >0 with mixture=1 → Lasso
            - >0 with 0<mixture<1 → ElasticNet
        mixture: L1/L2 mixing ratio (0=Ridge, 1=Lasso, between=ElasticNet).
            Only used when penalty > 0.
        intercept: Whether to fit an intercept in the linear stage.
        n_splines: Number of spline basis functions per predictor in the GAM stage.
        select_splines: Use pygam gridsearch to tune lambda regularization in the GAM.
        engine: Computational engine (default "hybrid_lm_gam")

    Returns:
        ModelSpec for lm_gam

    Examples:
        >>> # LM + GAM with OLS linear stage
        >>> spec = lm_gam()

        >>> # Ridge-penalized linear stage + GAM residuals
        >>> spec = lm_gam(penalty=0.1, mixture=0.0, n_splines=15)

        >>> # ElasticNet linear stage + GAM with spline selection
        >>> spec = lm_gam(penalty=0.5, mixture=0.5, select_splines=True)
    """
    args = {
        "penalty": penalty,
        "mixture": mixture,
        "intercept": intercept,
        "n_splines": n_splines,
        "select_splines": select_splines,
    }
    return ModelSpec(
        model_type="lm_gam",
        engine=engine,
        mode="regression",
        args=args,
    )
