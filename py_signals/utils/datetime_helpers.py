"""Datetime alignment helpers shared across core containers."""

from __future__ import annotations

import pandas as pd


def align_timestamp_to_series_tz(
    ts: pd.Timestamp,
    series: pd.Series,
) -> pd.Timestamp:
    """
    Align a timestamp's timezone metadata with a datetime Series dtype.

    Prevents raw ``TypeError`` when comparing tz-aware panel/curve dates with
    naive user-supplied cutoffs (or vice versa).
    """
    col_tz = getattr(series.dtype, "tz", None)
    if col_tz is not None and ts.tzinfo is None:
        return ts.tz_localize(col_tz)
    if col_tz is None and ts.tzinfo is not None:
        return ts.tz_localize(None)
    return ts
