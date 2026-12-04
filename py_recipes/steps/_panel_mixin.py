"""
Panel-awareness helper for windowed time series recipe steps.

Windowed operations (shift, diff, pct_change, rolling, ewm, expanding) leak
across series boundaries when applied to PANEL data (multiple series stacked
in one DataFrame). This module provides a single helper that routes a windowed
operation through a pandas ``groupby(...).transform(...)`` so the window resets
at each series boundary -- boundary rows become NaN per series instead of
pulling the previous group's tail (FIX-3 / F-079).

The default (``group_by=None``) is intentionally a no-op that applies the
operation to the whole column, exactly reproducing the pre-panel behavior.
"""

import warnings
from typing import Callable, List, Optional, Union

import pandas as pd


def _normalize_group_by(
    group_by: Optional[Union[str, List[str]]],
) -> Optional[List[str]]:
    """Normalize a group_by spec to a list of column names (or None).

    Args:
        group_by: ``None``, a single column name, or a list of column names.

    Returns:
        ``None`` when no grouping is requested, otherwise a list of column
        names. An empty string / empty list is treated as ``None`` so the
        non-panel code path is preserved.
    """
    if group_by is None:
        return None
    if isinstance(group_by, str):
        return [group_by] if group_by else None
    cols = [c for c in group_by if c]
    return cols or None


def resolve_step_columns_excluding_group(
    user_columns,
    data: pd.DataFrame,
    group_by: Optional[Union[str, List[str]]] = None,
) -> List[str]:
    """Resolve a group_by-aware step's target columns, excluding the
    group_by identifier column(s) from the DEFAULT (``user_columns is
    None``) selection.

    ``resolve_step_columns`` delegates to ``all_numeric_predictors()``, which
    has no awareness of ``group_by`` -- so a numeric group id (e.g. an
    integer ``store_id``) gets selected as a "predictor" and would otherwise
    be lagged / rolled / EWM'd / expanding-stat'd / despiked / streak-counted
    right alongside the real signal columns. The id identifies a series, it
    is not a signal, and deriving features from it pollutes the feature
    space with a near-constant proxy for group membership. This mirrors
    ``StepStationary.prep()``'s existing group-column exclusion
    (``py_recipes/steps/timeseries_transformations.py``).

    Explicit column selections (``user_columns is not None``) are honored
    as-is, even if they happen to include a group_by column -- that's the
    caller's deliberate choice, not an accident of a default selector's
    blindness to group_by.

    Args:
        user_columns: The step's ``columns`` argument, exactly as passed to
            ``resolve_step_columns``.
        data: Training data.
        group_by: The step's ``group_by`` argument (``None``, a column name,
            or a list of column names).

    Returns:
        Resolved column list with group_by column(s) excluded when
        ``user_columns`` was omitted (``None``).
    """
    from py_recipes.selectors import resolve_step_columns

    cols = resolve_step_columns(user_columns, data)
    if user_columns is None:
        group_cols = _normalize_group_by(group_by) or []
        if group_cols:
            cols = [c for c in cols if c not in group_cols]
    return cols


def apply_by_group(frame: pd.DataFrame, group_col: str, func: Callable) -> pd.DataFrame:
    """Apply ``func`` per group with the grouping column still on each frame.

    ``DataFrameGroupBy.apply`` drops grouping columns on pandas 3 and rejects
    ``include_groups=True``. Iterating the groupby keeps the column on both
    pandas 2 and 3, and copies the group key back if a future release drops it.
    Callers that look the column up by name (pytimetk augmenters) need it present.
    """
    pieces = []
    for key, subset in frame.groupby(group_col, sort=True):
        if group_col not in subset.columns:
            subset = subset.copy()
            subset[group_col] = key
        pieces.append(func(subset))
    if not pieces:
        return frame.iloc[0:0].copy()
    return pd.concat(pieces)


def grouped_transform(
    data: pd.DataFrame,
    col: str,
    op: Callable[[pd.Series], pd.Series],
    group_by: Optional[Union[str, List[str]]] = None,
) -> pd.Series:
    """Apply a per-column windowed op, respecting panel groups.

    Args:
        data: Source DataFrame containing ``col`` (and any ``group_by`` columns).
        col: Name of the column to transform.
        op: Callable taking a pandas ``Series`` and returning a transformed
            ``Series`` of the same length / index (e.g. ``lambda s: s.shift(1)``).
        group_by: ``None`` (default) applies ``op`` to the whole column,
            exactly reproducing the non-panel behavior. When given (a column
            name or list of names), ``op`` is applied within each group so that
            boundary rows become NaN per series (no cross-series leakage).

    Returns:
        The transformed ``Series``, aligned to ``data``'s original index/order.

    Notes:
        groupby(..., group_keys=False).transform(op) realigns each group's
        result back to the original row positions, so the returned Series
        preserves the input index and order. ``sort=False`` keeps groups in
        first-appearance order (irrelevant to alignment but avoids reordering
        work).

        If a requested ``group_by`` column is missing from ``data``, the
        helper falls back to the ungrouped path so bake() never raises on
        prediction data that lacks the grouping column.
    """
    groups = _normalize_group_by(group_by)

    if not groups:
        return op(data[col])

    # Defensive: if grouping columns are absent (e.g. forge/predict data that
    # dropped the id column), fall back to the ungrouped behavior rather than
    # raising a KeyError. This silently reintroduces the exact cross-series
    # leakage group_by exists to prevent (a lag/rolling window would pull the
    # previous series' tail across the boundary), so surface it loudly.
    missing = [g for g in groups if g not in data.columns]
    if missing:
        warnings.warn(
            f"grouped_transform: group_by column(s) {missing} not found in data "
            f"for column '{col}' -- falling back to an UNGROUPED computation. "
            f"This can leak values across series/group boundaries.",
            UserWarning,
            stacklevel=3,
        )
        return op(data[col])

    grouped = data.groupby(groups, sort=False, group_keys=False)[col]
    return grouped.transform(op)
