"""initial_time_split on a stacked panel never puts one date on both sides.

A panel sorted by date has several rows per date. The proportion mode used to
cut at row ``int(n * prop)`` and the explicit-date mode mapped ``train_end`` to
the FIRST row of that date, so some series' rows for one date were trained on
and the other series' rows for the same date were tested.
"""

import numpy as np
import pandas as pd
import pytest

from py_rsample import initial_time_split


def _panel(n_dates=50, n_series=3):
    dates = pd.date_range("2015-01-01", periods=n_dates, freq="MS")
    rows = [
        {"date": d, "series": s, "y": float(i * n_series + j)}
        for i, d in enumerate(dates)
        for j, s in enumerate("abcdefghij"[:n_series])
    ]
    return pd.DataFrame(rows)


def _sides(split):
    return set(split.training()["date"]), set(split.testing()["date"])


@pytest.mark.parametrize("prop", [0.5, 0.75, 0.8, 0.81, 0.9])
def test_prop_cut_lands_on_a_date_boundary(prop):
    data = _panel()
    split = initial_time_split(data, prop=prop, date_column="date")
    train, test = _sides(split)
    assert not train & test
    assert len(split.training()) % 3 == 0
    assert len(split.training()) + len(split.testing()) == len(data)
    # The cut moves at most half a date's rows from the requested position.
    assert abs(len(split.training()) - int(len(data) * prop)) <= 1


def test_prop_cut_moves_to_the_nearer_boundary():
    data = _panel()  # 150 rows, three per date
    # int(150 * 0.81) = 121: one row past the boundary at 120, two short of 123.
    assert len(initial_time_split(data, prop=0.81, date_column="date").training()) == 120
    # int(150 * 0.815) = 122: two past 120, one short of 123.
    assert len(initial_time_split(data, prop=0.815, date_column="date").training()) == 123


def test_cut_falls_back_to_the_far_boundary_rather_than_an_empty_side():
    data = _panel(n_dates=2, n_series=5)  # 10 rows, two dates
    split = initial_time_split(data, prop=0.9, date_column="date")
    assert len(split.training()) == 5
    assert len(split.testing()) == 5


def test_single_date_cannot_be_split_in_time():
    data = _panel(n_dates=1, n_series=4)
    with pytest.raises(ValueError, match="same date"):
        initial_time_split(data, prop=0.5, date_column="date")


def test_unique_dates_keep_the_row_count_cut():
    data = _panel(n_dates=40, n_series=1)
    split = initial_time_split(data, prop=0.8, date_column="date")
    assert len(split.training()) == 32


def test_lag_keeps_the_first_test_date_whole():
    data = _panel()
    split = initial_time_split(data, prop=0.8, lag=1, date_column="date")
    train, test = _sides(split)
    assert not train & test
    assert len(split.testing()) % 3 == 0


def test_explicit_train_end_keeps_every_row_of_that_date():
    data = _panel()
    split = initial_time_split(
        data,
        date_column="date",
        train_start="2015-01-01",
        train_end="2017-12-01",
        test_start="2018-01-01",
        test_end="2019-02-01",
    )
    train = split.training()
    assert (train["date"] == pd.Timestamp("2017-12-01")).sum() == 3
    assert (split.testing()["date"] == pd.Timestamp("2018-01-01")).sum() == 3
    assert (split.testing()["date"] == pd.Timestamp("2019-02-01")).sum() == 3


def test_explicit_dates_use_positions_not_index_labels():
    # Date-sorted copy of a panel stored series by series: labels are out of order.
    data = _panel().sample(frac=1.0, random_state=0).sort_values("date", kind="mergesort")
    assert not data.index.is_monotonic_increasing
    split = initial_time_split(
        data,
        date_column="date",
        train_start="2015-01-01",
        train_end="2017-12-01",
        test_start="2018-01-01",
        test_end="2019-02-01",
    )
    assert split.training()["date"].max() == pd.Timestamp("2017-12-01")
    assert len(split.training()) == 36 * 3
    assert len(split.testing()) == 14 * 3
    assert np.all(split.training()["date"] < split.testing()["date"].min())


def test_explicit_train_end_with_lag_keeps_the_first_test_date_whole():
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    panel = pd.DataFrame({"date": np.repeat(dates, 3), "y": np.arange(30.0)})
    split = initial_time_split(panel, date_column="date", train_end="2020-01-05", lag=2)
    train, test = split.training(), split.testing()
    assert train["date"].max() == pd.Timestamp("2020-01-05")
    first_test = test["date"].min()
    assert (test["date"] == first_test).sum() == (panel["date"] == first_test).sum()
    assert set(train["date"]).isdisjoint(test["date"])
