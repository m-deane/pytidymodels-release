"""Drop rows outside a modeling date window before any train/test split.

Two optional cuts, applied as an intersection:

* an explicit start/end (inclusive calendar dates)
* trim every group to the latest start shared by all groups that still
  have rows inside that range

A request that sets neither cut returns the original frame unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pandas as pd


def apply_date_window(
    df: pd.DataFrame,
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    trim_to_common_start: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return ``(filtered, stats)``.

    ``stats`` always reports rows and groups before and after. ``applied``
    is false when no cut was requested, and the original frame is returned
    (not a copy).
    """
    start_s = _blank_to_none(start)
    end_s = _blank_to_none(end)
    trim = bool(trim_to_common_start)
    active = bool(start_s or end_s or trim)
    groups_before = _group_count(df, group_column)
    stats: Dict[str, Any] = {
        "applied": False,
        "rows_before": int(len(df)),
        "rows_after": int(len(df)),
        "groups_before": groups_before,
        "groups_after": groups_before,
        "common_start": None,
        "start": start_s,
        "end": end_s,
        "trim_to_common_start": trim,
        "date_column": date_column,
        "group_column": group_column,
    }
    if not active:
        return df, stats

    if not date_column or date_column not in df.columns:
        raise ValueError("Date column not found: {0}".format(date_column))

    parsed = pd.to_datetime(df[date_column], errors="coerce")
    mask = parsed.notna()
    if start_s:
        mask = mask & (parsed >= pd.Timestamp(start_s))
    if end_s:
        end_ts = pd.Timestamp(end_s)
        # A date with no time component includes that whole calendar day.
        if end_ts == end_ts.normalize():
            end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        mask = mask & (parsed <= end_ts)

    out = df.loc[mask].copy()
    parsed = parsed.loc[mask]
    common_start = None
    if trim and group_column and group_column in out.columns and len(out) > 0:
        grouped_min = parsed.groupby(out[group_column].astype(str), sort=False).min().dropna()
        if len(grouped_min) > 0:
            common_ts = grouped_min.max()
            common_start = str(pd.Timestamp(common_ts).date())
            out = out.loc[parsed >= common_ts].copy()

    if len(out) == 0:
        raise ValueError("Date window removed every row")

    out = out.reset_index(drop=True)
    stats["applied"] = True
    stats["rows_after"] = int(len(out))
    stats["groups_after"] = _group_count(out, group_column)
    stats["common_start"] = common_start
    return out, stats


def _blank_to_none(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _group_count(df: pd.DataFrame, group_column: Optional[str]) -> Optional[int]:
    if not group_column or group_column not in df.columns:
        return None
    return int(df[group_column].nunique(dropna=True))
