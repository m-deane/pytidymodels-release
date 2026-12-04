"""
Horizon calculation utilities.

Handles conversion between dates, periods, and relative horizons.
"""

from __future__ import annotations

import re
from datetime import date, datetime

import pandas as pd

DateLike = str | date | datetime | pd.Timestamp

_QUARTER_RE = re.compile(r"^(\d{4})-?[Qq]([1-4])$")


def period_cadence(period: str) -> str:
    """Return ``"Q"`` for a quarterly period string (``YYYYQn``) and ``"M"`` otherwise."""
    return "Q" if _QUARTER_RE.match(period.strip()) else "M"


def period_ordinal(period: str) -> tuple[str, int]:
    """Map a period string to ``(cadence, ordinal)``.

    ``cadence`` is ``"M"`` (monthly, ordinal ``year * 12 + month``) or ``"Q"``
    (quarterly, ordinal ``year * 4 + quarter``). Differences of ordinals of the same
    cadence count whole months or quarters.

    Raises
    ------
    ValueError
        If the period cannot be parsed.
    """
    year, month = parse_period(period)
    if period_cadence(period) == "Q":
        return "Q", year * 4 + (month - 1) // 3 + 1
    return "M", year * 12 + month


def date_ordinal(year, month, cadence: str):
    """Ordinal of an observation date's month (``"M"``) or quarter (``"Q"``).

    ``year`` and ``month`` may be ints or integer pandas Series; the result has the
    same type. Matches the ordinal returned by :func:`period_ordinal` for the period
    containing the date.
    """
    if cadence == "Q":
        return year * 4 + (month - 1) // 3 + 1
    return year * 12 + month


def parse_period(period: str) -> tuple[int, int]:
    """
    Parse a period string into year and month.

    Supported formats:
    - "2025-03" (ISO format)
    - "Mar-25" or "Mar-2025"
    - "2025M03"
    - "2025Q1" or "2025-Q1" (quarterly; the month returned is the quarter's first month)

    Parameters
    ----------
    period : str
        Period string to parse

    Returns
    -------
    tuple[int, int]
        (year, month). A quarterly period returns the first month of the quarter, so
        ``"2025Q1"`` gives ``(2025, 1)`` and ``"2025Q4"`` gives ``(2025, 10)``.

    Raises
    ------
    ValueError
        If period string cannot be parsed
    """
    period = period.strip()

    # Quarterly: YYYYQn or YYYY-Qn
    quarter_match = _QUARTER_RE.match(period)
    if quarter_match:
        return int(quarter_match.group(1)), 3 * (int(quarter_match.group(2)) - 1) + 1

    # Try ISO format: YYYY-MM
    iso_match = re.match(r"^(\d{4})-(\d{1,2})$", period)
    if iso_match:
        year, month = int(iso_match.group(1)), int(iso_match.group(2))
        return year, month

    # Try MMM-YY or MMM-YYYY
    month_names = {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }
    abbrev_match = re.match(r"^([A-Za-z]{3})-?(\d{2,4})$", period)
    if abbrev_match:
        month_str = abbrev_match.group(1).lower()
        year_str = abbrev_match.group(2)
        if month_str in month_names:
            month = month_names[month_str]
            year = int(year_str)
            if year < 100:
                # Assume 20XX for 2-digit years
                year = 2000 + year
            return year, month

    # Try YYYYMM or YYYYMxx
    compact_match = re.match(r"^(\d{4})M?(\d{1,2})$", period)
    if compact_match:
        year, month = int(compact_match.group(1)), int(compact_match.group(2))
        return year, month

    raise ValueError(
        f"Cannot parse period '{period}'. "
        f"Expected format: 'YYYY-MM', 'MMM-YY', 'YYYYMM', 'YYYYMmm', or "
        f"'YYYYQn' (quarterly)"
    )


def _period_to_date(
    period: str,
    day: int = 1,
) -> pd.Timestamp:
    """
    Convert a period string to a date.

    Parameters
    ----------
    period : str
        Period string (e.g., "2025-03")
    day : int, default 1
        Day of month for the resulting date

    Returns
    -------
    pd.Timestamp
        Date corresponding to the period
    """
    year, month = parse_period(period)
    return pd.Timestamp(year=year, month=month, day=day)


def date_to_period(dt: DateLike) -> str:
    """
    Convert a date to a period string in ISO format.

    Parameters
    ----------
    dt : DateLike
        Date to convert

    Returns
    -------
    str
        Period string in YYYY-MM format
    """
    dt = pd.Timestamp(dt)
    return f"{dt.year:04d}-{dt.month:02d}"


def _compute_relative_horizon(
    observation_date: DateLike,
    target_period: str,
) -> int:
    """
    Compute the relative horizon (months to settlement).

    M+1 means 1 month to settlement, M+2 means 2 months, etc. For a quarterly
    target period (``"2025Q2"``) the horizon counts quarters instead.

    Parameters
    ----------
    observation_date : DateLike
        The date of observation
    target_period : str
        The target/delivery period (e.g., "2025-03")

    Returns
    -------
    int
        Relative horizon (1 = M+1, 2 = M+2, etc.)
        Returns 0 if observation is in or after target month.
        Returns negative if observation is after target.

    Examples
    --------
    >>> _compute_relative_horizon("2025-01-15", "2025-03")
    2
    >>> _compute_relative_horizon("2025-01-15", "2025-01")
    0
    >>> _compute_relative_horizon("2025-03-15", "2025-01")
    -2
    """
    obs_dt = pd.Timestamp(observation_date)
    cadence, target_ordinal = period_ordinal(target_period)
    return target_ordinal - date_ordinal(obs_dt.year, obs_dt.month, cadence)


def horizon_to_label(horizon: int) -> str:
    """
    Convert a horizon integer to a label string.

    Parameters
    ----------
    horizon : int
        Relative horizon

    Returns
    -------
    str
        Label like "M+1", "M+2", "M+0", "M-1", etc.
    """
    if horizon == 0:
        return "M+0"
    elif horizon > 0:
        return f"M+{horizon}"
    else:
        return f"M{horizon}"


def add_months(dt: DateLike, months: int) -> pd.Timestamp:
    """
    Add months to a date.

    Parameters
    ----------
    dt : DateLike
        Starting date
    months : int
        Number of months to add (can be negative)

    Returns
    -------
    pd.Timestamp
        New date
    """
    dt = pd.Timestamp(dt)
    # Use pandas DateOffset for reliable month arithmetic
    return dt + pd.DateOffset(months=months)
