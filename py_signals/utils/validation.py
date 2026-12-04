"""
Validation utilities for vintage discipline and data integrity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from py_signals.exceptions import (
    ConfigurationError,
    VintageIntegrityError,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _validate_required_columns(
    df: pd.DataFrame,
    required: Sequence[str],
    context: str = "DataFrame",
) -> None:
    """
    Validate that all required columns are present.

    Parameters
    ----------
    df : DataFrame
        DataFrame to validate
    required : Sequence[str]
        Column names that must be present
    context : str, default "DataFrame"
        Context string for error messages

    Raises
    ------
    ConfigurationError
        If any required columns are missing
    """
    missing = set(required) - set(df.columns)
    if missing:
        raise ConfigurationError(
            f"{context} is missing required columns: {sorted(missing)}"
        )


def _apply_as_of(panel, as_of):
    """Return the point-in-time view ``panel.as_of(as_of)``, or ``panel`` when ``as_of`` is None."""
    if as_of is None:
        return panel
    return panel.as_of(as_of)


def _rename_group_column(
    df: pd.DataFrame,
    group_col: str | None,
    context: str = "DataFrame",
) -> pd.DataFrame:
    """Return ``df`` with ``group_col`` stored as the canonical ``group`` column.

    ``group_col=None`` returns ``df`` unchanged. The column must exist, and the
    frame must not already hold a different column named ``group``.
    """
    if group_col is None:
        return df
    if group_col not in df.columns:
        raise ConfigurationError(
            f"{context}: column '{group_col}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}",
            parameter="group_col",
        )
    if group_col == "group":
        return df
    if "group" in df.columns:
        raise ConfigurationError(
            f"{context}: cannot store '{group_col}' as 'group' because the frame "
            "already has a different 'group' column",
            parameter="group_col",
        )
    return df.rename(columns={group_col: "group"})


def _refuse_stacked_groups(df: pd.DataFrame, *, action: str) -> None:
    """Raise when ``df`` stacks more than one series under ``group``.

    Cohort identity is ``target_period``. Mixing groups blends unrelated
    settlement paths into one cohort. A panel with no ``group`` column, or
    exactly one group, is allowed.
    """
    if "group" not in df.columns:
        return
    groups = sorted(df["group"].dropna().astype(str).unique())
    if len(groups) > 1:
        raise ConfigurationError(
            f"Panel has {len(groups)} groups {groups}; {action} "
            "Stacked groups would mix series.",
            parameter="group",
        )


def _validate_date_column(
    df: pd.DataFrame,
    column: str,
    context: str = "DataFrame",
) -> pd.Series:
    """
    Validate and convert a column to datetime.

    Parameters
    ----------
    df : DataFrame
        DataFrame containing the column
    column : str
        Column name to validate
    context : str, default "DataFrame"
        Context string for error messages

    Returns
    -------
    Series
        The column converted to datetime

    Raises
    ------
    ConfigurationError
        If column cannot be converted to datetime
    """
    try:
        # Try standard conversion first
        return pd.to_datetime(df[column])
    except (TypeError, ValueError):
        # If that fails, try with format='mixed' for pandas 2.0+
        try:
            return pd.to_datetime(df[column], format="mixed")
        except Exception as e:
            raise ConfigurationError(
                f"Column '{column}' in {context} cannot be converted to datetime: {e}",
                parameter=column,
            ) from e


def _validate_vintage_integrity(
    df: pd.DataFrame,
    observation_date_col: str,
    vintage_col: str,
    raise_on_violation: bool = True,
    context: str = "DataFrame",
) -> tuple[bool, list[dict]]:
    """
    Validate vintage discipline: vintage <= observation_date for all rows.

    Parameters
    ----------
    df : DataFrame
        DataFrame to validate
    observation_date_col : str
        Column name for observation date
    vintage_col : str
        Column name for data vintage
    raise_on_violation : bool, default True
        Whether to raise an exception on violation
    context : str, default "DataFrame"
        Context string for error messages

    Returns
    -------
    tuple[bool, list[dict]]
        - is_valid: True if no violations found
        - violations: List of dicts with violation details

    Raises
    ------
    VintageIntegrityError
        If violations found and raise_on_violation=True
    ConfigurationError
        If observation and vintage columns use inconsistent timezone metadata,
        or if observation dates are missing
    """
    obs_dates = pd.to_datetime(df[observation_date_col])
    vintages = pd.to_datetime(df[vintage_col])

    obs_tz = getattr(obs_dates.dtype, "tz", None)
    vint_tz = getattr(vintages.dtype, "tz", None)
    if (obs_tz is None) != (vint_tz is None):
        raise ConfigurationError(
            f"Cannot compare timezone-aware and timezone-naive datetimes in "
            f"{context}: '{observation_date_col}' and '{vintage_col}' must use "
            f"consistent timezone metadata.",
            parameter=vintage_col,
        )

    violations: list[dict] = []

    obs_nat_mask = obs_dates.isna()
    if obs_nat_mask.any():
        if raise_on_violation:
            raise ConfigurationError(
                f"Missing {observation_date_col} values in {context}: "
                f"{int(obs_nat_mask.sum())} row(s) have NaT.",
                parameter=observation_date_col,
            )
        for idx, row in df[obs_nat_mask].iterrows():
            violations.append(
                {
                    "index": idx,
                    "observation_date": row[observation_date_col],
                    "vintage": row[vintage_col],
                    "lag_days": None,
                    "reason": "missing_observation_date",
                }
            )

    vint_nat_mask = vintages.isna()
    if vint_nat_mask.any():
        nat_rows = df[vint_nat_mask]
        for idx, row in nat_rows.iterrows():
            violations.append(
                {
                    "index": idx,
                    "observation_date": row[observation_date_col],
                    "vintage": row[vintage_col],
                    "lag_days": None,
                    "reason": "missing_vintage",
                }
            )
        if raise_on_violation:
            sample_str = pd.DataFrame(violations).head(3).to_string(index=False)
            raise VintageIntegrityError(
                f"Missing vintage metadata in {context}: "
                f"{int(vint_nat_mask.sum())} row(s) have NaT in '{vintage_col}'.\n"
                f"{sample_str}",
                violations=violations,
            )

    # Find violations at DAY granularity. Look-ahead bias means using information
    # from a later DAY; an intraday vintage/forecast timestamp on the observation
    # date itself (e.g. a forecast generated at 09:00 on the as-of date) is not
    # look-ahead, so we compare normalised (midnight) dates.
    mask = vintages.dt.normalize() > obs_dates.dt.normalize()

    if mask.any():
        violation_rows = df[mask]
        for idx, row in violation_rows.iterrows():
            violations.append(
                {
                    "index": idx,
                    "observation_date": row[observation_date_col],
                    "vintage": row[vintage_col],
                    "lag_days": (
                        pd.to_datetime(row[vintage_col])
                        - pd.to_datetime(row[observation_date_col])
                    ).days,
                }
            )

        if raise_on_violation:
            vdf = pd.DataFrame(violations)
            sample_str = vdf.head(3).to_string(index=False) if len(vdf) > 0 else ""
            raise VintageIntegrityError(
                f"Look-ahead bias detected in {context}: "
                f"{len(violations)} violation(s). First offenders:\n{sample_str}",
                violations=violations,
            )

    return len(violations) == 0, violations


def validate_positive_integer(
    value: int,
    name: str,
    min_value: int = 1,
) -> None:
    """
    Validate that a value is a positive integer.

    Parameters
    ----------
    value : int
        Value to validate
    name : str
        Parameter name for error messages
    min_value : int, default 1
        Minimum allowed value

    Raises
    ------
    ConfigurationError
        If value is not a valid positive integer
    """
    if not isinstance(value, int) or value < min_value:
        raise ConfigurationError(
            f"{name} must be an integer >= {min_value}, got {value}",
            parameter=name,
        )


def warn_unsafe_divergence(
    method: str,
    fundamental: pd.Series,
    forward: pd.Series,
    *,
    zero_tol: float = 1e-9,
) -> None:
    """
    Warn when a relative divergence method is ill-defined for the given values.

    ``"percentage"`` divides by the forward value, so forwards at or near zero
    produce ``inf``/``NaN``; ``"log"`` requires strictly positive values on both
    sides. These conditions are common for spread or margin underlyings (e.g.
    location spreads, refinery/crack margins) that can cross or sit at zero —
    for those, ``"simple"`` divergence is the safe choice.

    Parameters
    ----------
    method : str
        Divergence method being applied ("percentage" or "log").
    fundamental, forward : pd.Series
        The fundamental and forward value columns.
    zero_tol : float, default 1e-9
        Magnitude below which a forward value is treated as effectively zero.

    Notes
    -----
    This issues a :class:`UserWarning`; it never raises. The caller is expected
    to compute the (possibly NaN/inf) result regardless.
    """
    import warnings

    import numpy as np

    fund = np.asarray(fundamental, dtype=float)
    fwd = np.asarray(forward, dtype=float)

    if method == "percentage":
        n_bad = int(np.sum(np.abs(fwd) < zero_tol))
        if n_bad > 0:
            warnings.warn(
                f"'percentage' divergence divides by forward_value, but "
                f"{n_bad} row(s) have a forward value at/near zero — these will "
                "be NaN. Use method='simple' for spread or margin products.",
                UserWarning,
                stacklevel=3,
            )
    elif method == "log":
        n_bad = int(np.sum((fund <= 0) | (fwd <= 0)))
        if n_bad > 0:
            warnings.warn(
                f"'log' divergence requires strictly positive values, but "
                f"{n_bad} row(s) have a non-positive fundamental or forward "
                "value — these will be NaN. Use method='simple' for spread or "
                "margin products that can be negative or zero.",
                UserWarning,
                stacklevel=3,
            )


def _has_multiple_groups(df: pd.DataFrame) -> bool:
    """True when ``df`` stacks more than one series in ``group``.

    A missing ``group`` column, or a single label (including a single missing
    label), is one series. Callers use that to leave the historical result
    unchanged.
    """
    if "group" not in df.columns:
        return False
    return int(df["group"].nunique(dropna=False)) > 1


def _series_keys(df: pd.DataFrame, *keys: str) -> list[str]:
    """Group keys for a within-series reduction.

    More than one ``group`` inserts ``group`` in front of ``keys``. One
    series returns ``keys`` alone, so the reduction matches the ungrouped code.
    """
    base = [key for key in keys if key]
    if _has_multiple_groups(df):
        return ["group", *base]
    return base
