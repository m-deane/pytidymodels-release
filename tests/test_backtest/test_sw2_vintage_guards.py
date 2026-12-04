"""Missing vintage timestamps, and an exact selection that drops one group."""

import pandas as pd
import pytest

from py_backtest.vintage_utils import create_vintage_data, select_vintage, validate_vintage_data


def _vintage():
    dates = pd.date_range("2020-01-01", periods=4, freq="MS")
    source = pd.DataFrame({"date": dates, "y": [1.0, 2.0, 3.0, 4.0]})
    return create_vintage_data(source, date_column="date", n_revisions=2, revision_std=0.0, seed=1)


def test_missing_as_of_or_observation_date_is_rejected():
    vintage = _vintage()
    missing_as_of = vintage.copy()
    missing_as_of.loc[0, "as_of_date"] = pd.NaT
    with pytest.raises(ValueError, match="as_of_date"):
        validate_vintage_data(missing_as_of, "as_of_date", date_column="date")

    missing_date = vintage.copy()
    missing_date.loc[0, "date"] = pd.NaT
    with pytest.raises(ValueError, match="date"):
        validate_vintage_data(missing_date, "as_of_date", date_column="date")


def test_exact_selection_warns_when_one_group_misses_the_as_of():
    dates = pd.date_range("2020-01-01", periods=3, freq="MS")
    rows = []
    for date in dates:
        rows.append({"date": date, "as_of_date": pd.Timestamp("2020-04-01"), "g": "a", "y": 1.0})
        as_of = pd.Timestamp("2020-03-01") if date == dates[0] else pd.Timestamp("2020-04-01")
        rows.append({"date": date, "as_of_date": as_of, "g": "b", "y": 2.0})
    frame = pd.DataFrame(rows)

    with pytest.warns(UserWarning, match=r"\(group, date\)"):
        out = select_vintage(
            frame,
            "as_of_date",
            date_column="date",
            vintage_date=pd.Timestamp("2020-04-01"),
            vintage_selection="exact",
            group_col="g",
        )

    assert len(out) == 5
    assert int((out["g"] == "a").sum()) == 3
    assert int((out["g"] == "b").sum()) == 2
