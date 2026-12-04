"""A caller can check one vintage fold for point-in-time leaks."""

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, audit_point_in_time, create_vintage_data


def _cv(**kwargs):
    dates = pd.date_range("2020-01-01", periods=8, freq="MS")
    source = pd.DataFrame({"date": dates, "y": np.arange(8, dtype=float), "x": np.ones(8)})
    vintage = create_vintage_data(
        source, date_column="date", n_revisions=2, revision_std=0.0, seed=0
    )
    return VintageCV(
        vintage,
        as_of_col="as_of_date",
        date_column="date",
        initial=4,
        assess=1,
        **kwargs,
    )


def _check(frame, name):
    row = frame.loc[frame["check"] == name].iloc[0]
    return bool(row["ok"]), int(row["n_bad"])


def test_strict_fold_with_an_outcome_passes_every_check():
    report = audit_point_in_time(_cv(outcome_col="y")[0])
    assert list(report.columns) == ["check", "ok", "n", "n_bad", "detail"]
    assert report["ok"].all()


def test_missing_outcome_col_is_reported():
    fold = _cv()[0]
    assert fold.testing()["y"].isna().all()
    report = audit_point_in_time(fold)
    row = report.loc[report["check"] == "outcome_col_set"].iloc[0]
    assert bool(row["ok"]) is False
    assert int(row["n_bad"]) > 0
    assert "realized outcome" in row["detail"]


def test_first_release_fill_is_reported():
    report = audit_point_in_time(_cv(outcome_col="y", future_predictors="first_release")[0])
    ok, n_bad = _check(report, "unpublished_predictors_blank")
    assert ok is False
    assert n_bad > 0


def test_audit_rejects_a_frame():
    with pytest.raises(TypeError, match="VintageRSplit"):
        audit_point_in_time(pd.DataFrame({"date": [pd.Timestamp("2020-01-01")]}))
