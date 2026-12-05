"""Optional vintage as-of filter for dashboard routes.

Absent ``as_of`` leaves the frame unchanged. A present spec keeps, for each
observation date (and group), the latest vintage dated on or before the
as-of date. ``select_vintage`` is the only selection rule.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from py_backtest.vintage_utils import select_vintage


def normalize_as_of(as_of: Any) -> Optional[Dict[str, str]]:
    """Return a spec dict, or None when the caller did not set an as-of."""
    if as_of is None:
        return None
    if hasattr(as_of, "model_dump"):
        as_of = as_of.model_dump()
    if not isinstance(as_of, dict):
        return None
    vintage_column = as_of.get("vintage_column") or as_of.get("vintageColumn")
    as_of_date = as_of.get("as_of_date") or as_of.get("asOfDate")
    selection = as_of.get("selection") or "latest"
    if not vintage_column or not as_of_date:
        return None
    selection = str(selection)
    if selection not in ("latest", "exact"):
        raise ValueError("as_of.selection must be 'latest' or 'exact'")
    return {
        "vintage_column": str(vintage_column),
        "as_of_date": str(pd.Timestamp(as_of_date).date()),
        "selection": selection,
    }


def apply_as_of(
    df: pd.DataFrame,
    as_of: Any = None,
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Filter ``df`` to the vintage known at ``as_of``.

    Returns the original frame (same object) and ``None`` when ``as_of`` is
    absent. Raises ValueError when a spec is set but the columns or the
    vintage date cannot be applied.
    """
    spec = normalize_as_of(as_of)
    if spec is None:
        return df, None

    vintage_column = spec["vintage_column"]
    if vintage_column not in df.columns:
        raise ValueError("Vintage column not found: {0}".format(vintage_column))
    if not date_column or date_column not in df.columns:
        raise ValueError("Date column not found: {0}".format(date_column))

    work = df.copy()
    work[vintage_column] = pd.to_datetime(work[vintage_column], errors="coerce")
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    cutoff = pd.Timestamp(spec["as_of_date"])
    group_by = group_column if group_column and group_column in work.columns else None
    if group_by is None and spec["selection"] == "latest":
        _refuse_several_series(work, date_column, vintage_column, cutoff)
    filtered = select_vintage(
        work,
        as_of_col=vintage_column,
        date_column=date_column,
        vintage_date=cutoff,
        vintage_selection=spec["selection"],
        group_col=group_by,
    )
    later = pd.to_datetime(filtered[vintage_column], errors="coerce") > cutoff
    if bool(later.any()):
        raise ValueError("A vintage dated after the as-of date survived selection")

    meta = {
        "vintage_column": vintage_column,
        "as_of_date": spec["as_of_date"],
        "selection": spec["selection"],
        "rows_before": int(len(df)),
        "rows_after": int(len(filtered)),
        "date_column": date_column,
        "group_column": group_by,
    }
    return filtered.reset_index(drop=True), meta


def repeated_dates_without_as_of(
    df: pd.DataFrame,
    date_column: Optional[str],
    group_column: Optional[str] = None,
    candidate_vintage_columns: Sequence[str] = (),
) -> Optional[str]:
    """Say so when a run with no as-of snapshot would fit repeated dates.

    Returns a message when an observation date sits on more than one row
    (within the group column when it is set), else None. A model fitted on
    those rows counts every repeat as a separate observation. When one of
    ``candidate_vintage_columns`` (the run's excluded columns, where a vintage
    role is sent) tells the repeats apart, the message names it.
    """
    if not date_column or date_column not in df.columns:
        return None
    keys = [date_column]
    if group_column and group_column in df.columns and group_column != date_column:
        keys.append(group_column)
    dated = df.loc[df[date_column].notna(), keys]
    repeated = dated[dated.duplicated(keep=False)]
    if repeated.empty:
        return None
    n_dates = int(len(repeated.drop_duplicates()))
    n_rows = int(len(repeated))
    scope = " within the same group" if len(keys) > 1 else ""
    vintage = None
    for column in candidate_vintage_columns:
        if column in df.columns and column not in keys:
            subset = df.loc[repeated.index, keys + [column]]
            if not bool(subset.duplicated().any()):
                vintage = column
                break
    dates_word = "observation date appears" if n_dates == 1 else "observation dates appear"
    head = (
        f"{n_dates} {dates_word} on more than one row{scope} ({n_rows} rows) and no as-of "
        "snapshot is set, so the model counts every repeat as a separate observation."
    )
    if vintage:
        return (
            f"{head} The rows differ by '{vintage}', so they look like revisions: choose an "
            "as-of date in the As-of card on the Data tab to keep one revision per date."
        )
    if len(keys) > 1:
        return (
            f"{head} If the file holds revisions, set a vintage column and an as-of date "
            "on the Data tab."
        )
    return (
        f"{head} Set a group column if the file holds several series, or a vintage column "
        "and an as-of date on the Data tab if it holds revisions."
    )


def _refuse_several_series(
    work: pd.DataFrame,
    date_column: str,
    vintage_column: str,
    cutoff: pd.Timestamp,
) -> None:
    """Refuse a 'latest' snapshot of several series when no group column is set.

    Without a group column the selection keeps one row per observation date.
    Revisions of one series never share an observation date *and* a vintage, so
    rows that do belong to different series: the snapshot would keep one of
    them and drop the rest without a word. ``duplicated`` counts the pairs;
    ``groupby`` on two uploaded categorical columns can build a group for every
    pair of levels.
    """
    published = work.loc[work[vintage_column] <= cutoff, [date_column, vintage_column]].dropna()
    repeated = int(published[published.duplicated(keep=False)].drop_duplicates().shape[0])
    if repeated:
        raise ValueError(
            f"The data has more than one row for the same '{date_column}' and "
            f"'{vintage_column}' ({repeated} such pairs), so it holds several series. "
            "Set the group column so each series keeps its own latest vintage; "
            "without one the as-of snapshot would keep a single series and drop the rest."
        )


def exclude_vintage_from_roles(
    roles: Optional[Dict[str, Any]],
    vintage_column: Optional[str],
) -> Dict[str, Any]:
    """Drop the vintage column from predictors and list it as excluded."""
    updated = dict(roles or {})
    if not vintage_column:
        return updated
    predictors = [col for col in list(updated.get("predictors") or []) if col != vintage_column]
    updated["predictors"] = predictors
    exclude = [col for col in list(updated.get("exclude") or []) if col != vintage_column]
    exclude.append(vintage_column)
    updated["exclude"] = exclude
    return updated


def as_of_date_from_results(results: Optional[Dict[str, Any]]) -> Optional[str]:
    """Read the as-of date stored on a workflow result payload."""
    if not isinstance(results, dict):
        return None
    meta = results.get("metadata") or {}
    if not isinstance(meta, dict):
        return None
    as_of = meta.get("as_of") or {}
    if not isinstance(as_of, dict):
        return None
    raw = as_of.get("as_of_date")
    if not raw:
        return None
    return str(pd.Timestamp(raw).date())


def cap_history_at_as_of(
    dates: Optional[Sequence[str]],
    values: Optional[Sequence[Any]],
    as_of_date: Optional[str],
) -> Tuple[List[str], List[Any], Optional[str]]:
    """Drop history dated after the as-of date. Absent as-of keeps every row."""
    date_list = [str(item) for item in list(dates or [])]
    value_list = list(values or [])
    if not as_of_date:
        return date_list, value_list, None
    cutoff = pd.Timestamp(as_of_date)
    kept_dates: List[str] = []
    kept_values: List[Any] = []
    for index, raw in enumerate(date_list):
        try:
            stamp = pd.Timestamp(str(raw)[:10])
        except (ValueError, TypeError):
            continue
        if stamp <= cutoff:
            kept_dates.append(raw)
            if index < len(value_list):
                kept_values.append(value_list[index])
    return kept_dates, kept_values, str(cutoff.date())
