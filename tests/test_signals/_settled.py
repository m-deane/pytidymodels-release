"""Shared helper: give a hand-built cohort frame the M+0 settlement row ``align()`` would produce."""

import pandas as pd


def with_m0_row(data: pd.DataFrame) -> pd.DataFrame:
    """Return ``data`` plus one ``relative_horizon == 0`` row, copied from the latest row.

    ``align()`` blanks ``settlement_value`` on pre-settlement rows, so a settled cohort has
    a delivery-month (M+0) observation. Hand-built fixtures that carry ``settlement_value``
    on M+1.. rows only must add that row to count as complete.
    """
    last = data.sort_values("observation_date").iloc[-1].copy()
    last["observation_date"] = pd.Timestamp(last["observation_date"]) + pd.DateOffset(months=1)
    last["relative_horizon"] = 0
    return pd.concat([data, last.to_frame().T.astype(data.dtypes.to_dict())], ignore_index=True)
