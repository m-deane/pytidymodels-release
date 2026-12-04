"""Derringer-Suich desirability ramp.

The same function used to score workflow-set metrics. It lives here so a
recipe step can blend column scores without importing ``py_workflowsets``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def derringer_desirability(
    x: pd.Series,
    goal: str,
    low: float,
    high: float,
    exponent: float,
    target: float = None,
) -> pd.Series:
    """Piecewise 0-1 ramp for one series.

    ``low`` / ``high`` are the ramp endpoints. ``goal`` is ``"minimize"``,
    ``"maximize"``, or ``"target"``. NaN inputs map to 0. ``goal="target"``
    requires ``low < target < high`` and uses one exponent on both sides.
    """
    x = x.astype(float)
    if goal == "minimize":
        span = high - low
        ramp = ((high - x) / span) ** exponent
        d = np.where(x <= low, 1.0, np.where(x >= high, 0.0, ramp))
    elif goal == "target":
        left_span = target - low
        right_span = high - target
        left_ramp = ((x - low) / left_span) ** exponent
        right_ramp = ((high - x) / right_span) ** exponent
        d = np.where(
            x <= low,
            0.0,
            np.where(
                x >= high,
                0.0,
                np.where(x <= target, left_ramp, right_ramp),
            ),
        )
    else:
        span = high - low
        ramp = ((x - low) / span) ** exponent
        d = np.where(x <= low, 0.0, np.where(x >= high, 1.0, ramp))
    d = np.where(np.isnan(x), 0.0, d)
    d = np.clip(d, 0.0, 1.0)
    return pd.Series(d, index=x.index)
