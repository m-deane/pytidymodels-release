"""Datetime parsing for the date-like text columns of a CSV.

``pd.read_csv`` leaves dates as text. Every loader converts the columns whose
name contains "date" or "time", and only when the column holds text: numbers
passed to ``pd.to_datetime`` are read as nanoseconds since 1970, so a numeric
``lead_time`` or ``candidate_score`` (the name test is a substring match) would
become a 1970 timestamp and drop out of every numeric analysis.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def is_date_like_name(column: object) -> bool:
    name = str(column).lower()
    return "date" in name or "time" in name


def parse_date_like_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date-named text columns of ``df`` to datetime, in place.

    Numeric, boolean and already-datetime columns are left alone, as is a text
    column that does not parse as dates. Returns ``df``.
    """
    for col in df.columns:
        if not is_date_like_name(col):
            continue
        # pandas 3 stores text as StringDtype, not object.
        if not (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])):
            continue
        try:
            df[col] = pd.to_datetime(df[col])
        except (ValueError, TypeError) as exc:
            logger.debug("Could not parse column '%s' as datetime: %s", col, exc)
    return df
