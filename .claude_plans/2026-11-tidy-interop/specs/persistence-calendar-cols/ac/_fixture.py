"""Shared fixture for the persistence-calendar-cols ACs (no sys.path edits: the
caller selects the code under test with PYTHONPATH)."""
import numpy as np
import pandas as pd

from py_backtest import VintageCV
from py_backtest.vintage_split import VintageRSplit, VintageSplit

VINTAGE = pd.Timestamp("2023-01-31")
TEST = ("2023-01-29", "2023-02-03")  # Jan 29, 30 published by VINTAGE; Jan 31..Feb 3 not


def make_data(groups=(None,)):
    """Daily Jan 1 - Mar 31 2023. Release 1 lands date+1d, release 2 date+20d.

    month: deterministic calendar feature (oracle = date.month).
    plan:  differs by release (100+i vs 200+i) so release choice is observable.
    x:     ordinary revised predictor.
    """
    dates = pd.date_range("2023-01-01", "2023-03-31", freq="D")
    rows = []
    for g_i, g in enumerate(groups):
        for i, d in enumerate(dates):
            for k, lag in enumerate((1, 20)):
                row = {
                    "date": d,
                    "as_of_date": d + pd.Timedelta(days=lag),
                    "x": 1000.0 * (g_i + 1) + 10.0 * i + 0.5 * k,
                    "month": float(d.month),
                    "plan": 100.0 * (k + 1) + i,
                    "y": 5.0 * (g_i + 1) + i + 0.1 * k,
                }
                if g is not None:
                    row["grp"] = g
                rows.append(row)
    return pd.DataFrame(rows)


def make_split(data, future_predictors, group_by=None, **extra):
    vs = VintageSplit(
        data=data, in_id=np.array([]), out_id=np.array([]), id="Vintage001",
        vintage_date=VINTAGE,
        training_start=pd.Timestamp("2023-01-01"), training_end=pd.Timestamp("2023-01-31"),
        test_start=pd.Timestamp(TEST[0]), test_end=pd.Timestamp(TEST[1]),
        as_of_col="as_of_date", date_col="date", vintage_selection="latest",
        outcome_col="y", group_by=group_by, future_predictors=future_predictors, **extra,
    )
    return VintageRSplit(vs)


def check(cond, msg):
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
