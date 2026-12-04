"""Filter a dashboard dataset into a derived copy.

Row filters and column drops happen here, before any train/test split.
"""

from __future__ import annotations

from typing import Optional, Sequence

import pandas as pd


def derive_dataframe(
    df: pd.DataFrame,
    drop_columns: Optional[Sequence[str]] = None,
    group_column: Optional[str] = None,
    drop_groups: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return a copy with the requested groups and columns removed.

    ``drop_groups`` removes rows whose ``group_column`` value is in that list.
    Groups that are not listed are kept, including values that the client
    preview never saw. An empty ``drop_groups`` leaves every row in place.
    """
    columns_to_drop = list(drop_columns or [])
    groups_to_drop = list(drop_groups or [])

    missing = [col for col in columns_to_drop if col not in df.columns]
    if missing:
        raise ValueError("Columns not found: " + ", ".join(missing))

    if group_column and groups_to_drop:
        if group_column not in df.columns:
            raise ValueError("Group column not found: {0}".format(group_column))
        if group_column in columns_to_drop:
            raise ValueError("Cannot drop the group column used to filter rows")

    out = df
    if group_column and groups_to_drop:
        keep = ~out[group_column].astype(str).isin([str(group) for group in groups_to_drop])
        out = out.loc[keep]
    if columns_to_drop:
        out = out.drop(columns=columns_to_drop)

    if len(out.columns) == 0:
        raise ValueError("Filter removed every column")
    if len(out) == 0:
        raise ValueError("Filter removed every row")
    return out.reset_index(drop=True)
