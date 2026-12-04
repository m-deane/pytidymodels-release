"""Named golden splits for tune::last_fit.

``golden_holdout_line``
    Analysis rows 0-3 lie on ``y = 1 + 2x``. Assessment rows are off that line
    (truth 10 and 16 at x = 5 and 6), so a model fit on the analysis set
    predicts 11 and 13. Assessment RMSE is ``sqrt(5)`` and MAE is 2.
    The same line fit on the analysis set has training RMSE 0, so an
    assessment metric of 0 means the test scored the wrong rows.

``golden_lag_history``
    ``y = 1, 2, ..., 8``. Analysis is the first 6 rows. After a lag-1 feature
    and dropping the leading NA, the analysis model is ``y = 1 + lag``.
    Assessment predictions are 7 and 8 only when the bake sees the analysis
    tail (lag of the first assessment row is 6, not NA).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from py_rsample import RSplit, Split

GOLDEN_HOLDOUT_LINE = "golden_holdout_line"
GOLDEN_LAG_HISTORY = "golden_lag_history"

# Closed form for the holdout line. Independent of last_fit().
HOLDOUT_INTERCEPT = 1.0
HOLDOUT_SLOPE = 2.0
HOLDOUT_ASSESS_PRED = np.array([11.0, 13.0])
HOLDOUT_ASSESS_TRUTH = np.array([10.0, 16.0])
HOLDOUT_ASSESS_RMSE = float(np.sqrt(5.0))
HOLDOUT_ASSESS_MAE = 2.0
HOLDOUT_ASSESS_R2 = 1.0 - (10.0 / 18.0)
HOLDOUT_SOURCE_ROWS = np.array([4, 5])

# Closed form for the lag history split. First assessment lag is the last
# analysis observation (6), so predictions are 7 and 8.
HISTORY_ASSESS_PRED = np.array([7.0, 8.0])
HISTORY_SOURCE_ROWS = np.array([6, 7])


def golden_holdout_line() -> RSplit:
    """Return the named holdout-line split described in the module docstring."""
    data = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [3.0, 5.0, 7.0, 9.0, 10.0, 16.0],
        }
    )
    split = Split(
        data=data,
        in_id=np.array([0, 1, 2, 3]),
        out_id=np.array([4, 5]),
        id=GOLDEN_HOLDOUT_LINE,
    )
    return RSplit(split)


def golden_lag_history() -> RSplit:
    """Return the named lag-history split described in the module docstring."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
    split = Split(
        data=data,
        in_id=np.arange(6),
        out_id=np.array([6, 7]),
        id=GOLDEN_LAG_HISTORY,
    )
    return RSplit(split)
