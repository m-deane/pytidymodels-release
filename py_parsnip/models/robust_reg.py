"""
Robust Regression model specification

Robust regression using M-estimators, which are less sensitive to
outliers and violations of normality assumptions.

Supports:
- statsmodels: RLM (Robust Linear Model)

Parameters:
- m_estimator: Type of M-estimator (huber, bisquare, hampel, etc.)
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def robust_reg(
    m_estimator: str = "huber",
    engine: str = "statsmodels",
) -> ModelSpec:
    """
    Create a Robust Regression model specification.

    Robust regression uses M-estimators to downweight observations with
    large residuals, making the regression resistant to outliers.

    Args:
        m_estimator: Type of M-estimator to use
            - "huber": Huber's T (default) - quadratic near 0, linear in tails
            - "bisquare": Tukey's biweight - redescending (can ignore large outliers)
            - "hampel": Hampel function - three-part (linear, constant, zero)
            - "andrews": Andrews' wave - smooth redescending
            - "ramsay": Ramsay's Ea - smooth redescending
            - "talwar": Talwar - hard cutoff (ignore large outliers completely)
            - "trimmed_mean": Trimmed mean - reject extreme observations
        engine: Computational engine to use (default "statsmodels")

    Returns:
        ModelSpec for robust regression

    Examples:
        >>> # Default Huber M-estimator
        >>> spec = robust_reg()

        >>> # Bisquare for more robust estimation
        >>> spec = robust_reg(m_estimator="bisquare")

        >>> # Hampel for very contaminated data
        >>> spec = robust_reg(m_estimator="hampel")
    """
    args = {"m_estimator": m_estimator}

    return ModelSpec(
        model_type="robust_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
