"""
Quantile Regression model specification

Estimates conditional quantiles of the response variable, allowing for
prediction of specific percentiles rather than just the mean.

Supports:
- sklearn: QuantileRegressor (linear quantile regression)

Parameters (tidymodels naming):
- quantile: The quantile to estimate (0-1), default 0.5 (median)
- penalty: Regularization penalty (alpha parameter)
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def quantile_reg(
    quantile: float = 0.5,
    penalty: Optional[float] = None,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create a quantile regression model specification.

    Quantile regression estimates conditional quantiles of the response,
    making it useful for:
    - Robust estimation (median regression is less sensitive to outliers)
    - Prediction intervals (estimate multiple quantiles)
    - Understanding distributional effects

    Note:
        ``predict(type="pred_int" | "conf_int")`` gives residual-quantile
        intervals (``1 - alpha`` quantile of absolute training residuals), NOT
        conformal prediction intervals: in-sample, symmetric, constant width,
        no finite-sample coverage guarantee (optimistic when the fit is
        overfit). Use ``WorkflowFit.conformal_predict()`` for distribution-free
        coverage.

    Args:
        quantile: The quantile to estimate, between 0 and 1.
            - 0.5 = median regression (default)
            - 0.1 = 10th percentile
            - 0.9 = 90th percentile
        penalty: Regularization penalty (L1 penalty strength)
            - For sklearn: maps to 'alpha'
            - 0 = no penalty (default)
            - Higher values = more regularization
        engine: Computational engine to use (default "sklearn")

    Returns:
        ModelSpec for quantile regression

    Examples:
        >>> # Median regression
        >>> spec = quantile_reg()

        >>> # 90th percentile regression
        >>> spec = quantile_reg(quantile=0.9)

        >>> # With regularization
        >>> spec = quantile_reg(penalty=0.1)

        >>> # For prediction intervals (fit multiple quantiles)
        >>> lower = quantile_reg(quantile=0.1)
        >>> median = quantile_reg(quantile=0.5)
        >>> upper = quantile_reg(quantile=0.9)
    """
    args = {"quantile": quantile}
    if penalty is not None:
        args["penalty"] = penalty

    return ModelSpec(
        model_type="quantile_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
