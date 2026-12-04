"""
Huber Regression model specification

Robust regression using Huber loss, which is less sensitive to
outliers than ordinary least squares.

Supports:
- sklearn: HuberRegressor

Parameters (tidymodels naming):
- epsilon: Threshold for outlier detection (default 1.35)
- penalty: L2 regularization penalty (alpha parameter)
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def huber_reg(
    epsilon: float = 1.35,
    penalty: Optional[float] = None,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create a Huber regression model specification.

    Huber regression uses a loss function that is quadratic for small
    residuals and linear for large residuals, making it robust to
    outliers while still being efficient for normally distributed errors.

    Note:
        ``predict(type="pred_int" | "conf_int")`` gives residual-quantile
        intervals (``1 - alpha`` quantile of absolute training residuals), NOT
        conformal prediction intervals: in-sample, symmetric, constant width,
        no finite-sample coverage guarantee (optimistic when the fit is
        overfit). Use ``WorkflowFit.conformal_predict()`` for distribution-free
        coverage.

    Args:
        epsilon: Threshold that determines outliers.
            - Residuals with |r| < epsilon are treated as "small" (squared loss)
            - Residuals with |r| >= epsilon are treated as "large" (linear loss)
            - Default 1.35 provides 95% efficiency for normal errors
            - For sklearn: maps to 'epsilon'
        penalty: L2 regularization penalty
            - For sklearn: maps to 'alpha'
            - Default 0.0001 (sklearn default)
        engine: Computational engine to use (default "sklearn")

    Returns:
        ModelSpec for Huber regression

    Examples:
        >>> # Default Huber regression
        >>> spec = huber_reg()

        >>> # More robust to outliers
        >>> spec = huber_reg(epsilon=1.0)

        >>> # With regularization
        >>> spec = huber_reg(penalty=0.01)
    """
    args = {"epsilon": epsilon}
    if penalty is not None:
        args["penalty"] = penalty

    return ModelSpec(
        model_type="huber_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
