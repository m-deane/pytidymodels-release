"""VintageCV.group_col reads the same value as the stored group_by attribute."""

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, create_vintage_data


def _panel():
    dates = pd.date_range("2020-01-01", periods=6, freq="MS")
    source = pd.DataFrame({"date": dates, "y": np.arange(6, dtype=float), "x": np.ones(6)})
    vintage = create_vintage_data(
        source, date_column="date", n_revisions=2, revision_std=0.0, seed=0
    )
    a = vintage.copy()
    a["g"] = "a"
    b = vintage.copy()
    b["g"] = "b"
    return pd.concat([a, b], ignore_index=True)


def test_group_col_property_follows_group_by():
    panel = _panel()
    cv = VintageCV(
        panel,
        as_of_col="as_of_date",
        date_column="date",
        initial=3,
        assess=1,
        group_col="g",
    )
    assert cv.group_col == "g"
    assert cv.group_by == "g"
    cv.group_col = ["g"]
    assert cv.group_by == ["g"]
    assert cv.group_col == ["g"]


def test_missing_group_column_names_group_col():
    panel = _panel()
    with pytest.raises(ValueError, match="group_col column"):
        VintageCV(
            panel,
            as_of_col="as_of_date",
            date_column="date",
            initial=3,
            assess=1,
            group_col="missing",
        )
