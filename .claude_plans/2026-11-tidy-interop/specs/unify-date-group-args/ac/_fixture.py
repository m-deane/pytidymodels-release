"""Two-series vintage panel shared by the step-12 acceptance scripts."""
import warnings

import numpy as np
import pandas as pd


def panel():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2019-01-01", periods=36, freq="MS")
    rows = []
    for g in ("A", "B"):
        for d in dates:
            x = rng.normal()
            for r in range(2):
                rows.append({"g": g, "date": d, "as_of": d + pd.DateOffset(months=1 + r),
                             "x": x + 0.01 * r, "y": 2 * x + 0.05 * r + (g == "B")})
    return pd.DataFrame(rows)


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def warns_deprecated(fn, *a, **k):
    """Call fn, return (result, True if a DeprecationWarning naming the new parameter was raised)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    hit = any(issubclass(x.category, DeprecationWarning)
              and ("group_col" in str(x.message) or "date_column" in str(x.message)) for x in w)
    return out, hit


def frames(cv):
    return [(s.training().reset_index(drop=True), s.testing().reset_index(drop=True)) for s in cv]
