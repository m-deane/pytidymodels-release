"""Training-residual quantile intervals for engines without a native interval.

The half-width is the ``1 - alpha`` quantile of absolute in-sample residuals.
That is a real residual calculation. It is wider or narrower with the training
fit, and it is optimistic relative to split conformal because the residuals
come from the same rows the model was trained on.
"""

from typing import Optional, Union

import numpy as np
import pandas as pd


def interval_alpha(fit, default: float = 0.05) -> float:
    """Read ``alpha`` from the predict() kwargs stash, else ``default``."""
    kwargs = {}  # type: ignore[var-annotated]
    if fit is not None and getattr(fit, "fit_data", None):
        kwargs = fit.fit_data.get("_predict_kwargs") or {}
    alpha = kwargs.get("alpha", default)
    if isinstance(alpha, (list, tuple)):
        if len(alpha) != 1:
            raise ValueError("prediction intervals accept one alpha, got %r" % (list(alpha),))
        alpha = alpha[0]
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1), got %s" % (alpha,))
    return alpha


def with_residual_interval(
    predictions,
    residuals,
    alpha: float = 0.05,
    index=None,
) -> pd.DataFrame:
    """Point prediction plus a symmetric residual-quantile band."""
    pred = np.asarray(predictions, dtype=float).reshape(-1)
    resid = np.asarray(residuals, dtype=float).reshape(-1)
    resid = resid[np.isfinite(resid)]
    if resid.size < 2:
        raise ValueError("prediction intervals need at least 2 finite training residuals")
    half = float(np.quantile(np.abs(resid), 1.0 - alpha))
    frame = pd.DataFrame(
        {
            ".pred": pred,
            ".pred_lower": pred - half,
            ".pred_upper": pred + half,
        }
    )
    if index is not None:
        frame.index = index
    return frame


def wants_interval(type: Optional[str]) -> bool:
    return type in ("pred_int", "conf_int", "interval")
