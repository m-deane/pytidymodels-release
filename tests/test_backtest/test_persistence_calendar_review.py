"""known_in_advance: calendar/deterministic columns are not blanked or persistence-filled.

Review item L2 (PR #479): with future_predictors="persistence" a calendar column
such as ``month`` took the training-end value on every unpublished test row, and
with the strict default it became NaN. ``VintageSplit(known_in_advance=[...])``
exempts named columns so they keep each key's real (first-release) value.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_backtest.vintage_split import (
    VintageRSplit,
    VintageSplit,
    validate_known_in_advance,
)

VINTAGE_DATE = pd.Timestamp("2023-01-30")


def _frame(groups=(None,)):
    """Daily data spanning a month boundary; second releases lag 10 days."""
    dates = pd.date_range("2023-01-20", "2023-02-10", freq="D")
    rows = []
    for g_i, g in enumerate(groups):
        for i, d in enumerate(dates):
            for k, lag in enumerate((0, 10)):
                row = {
                    "date": d,
                    "as_of_date": d + timedelta(days=lag),
                    "x": 100.0 * (g_i + 1) + i + 0.5 * k,
                    "month": float(d.month),
                    "dow": float(d.dayofweek),
                    "y": 10.0 * (g_i + 1) + i + 0.1 * k,
                }
                if g is not None:
                    row["grp"] = g
                rows.append(row)
    return pd.DataFrame(rows)


def _rsplit(data, future_predictors, known_in_advance=None, group_by=None):
    vs = VintageSplit(
        data=data,
        in_id=np.array([]),
        out_id=np.array([]),
        id="Vintage001",
        vintage_date=VINTAGE_DATE,
        training_start=pd.Timestamp("2023-01-20"),
        training_end=pd.Timestamp("2023-01-30"),
        test_start=pd.Timestamp("2023-01-31"),
        test_end=pd.Timestamp("2023-02-06"),
        as_of_col="as_of_date",
        date_col="date",
        vintage_selection="latest",
        outcome_col="y",
        group_by=group_by,
        future_predictors=future_predictors,
        known_in_advance=known_in_advance,
    )
    return VintageRSplit(vs)


def test_persistence_without_exemption_carries_training_month():
    # Documents the reviewed behaviour: every test row gets January.
    test = _rsplit(_frame(), "persistence").testing()
    assert (test["month"] == 1.0).all()
    assert (test["date"].dt.month == 2).sum() == 6


def test_persistence_with_known_in_advance_keeps_real_calendar_values():
    test = _rsplit(_frame(), "persistence", known_in_advance=["month", "dow"]).testing()
    np.testing.assert_array_equal(test["month"].to_numpy(), test["date"].dt.month.to_numpy())
    np.testing.assert_array_equal(test["dow"].to_numpy(), test["date"].dt.dayofweek.to_numpy())
    # Non-exempt predictor still persistence-filled from training end (2023-01-30
    # latest vintage at VINTAGE_DATE is the first release, x = 100 + 10).
    assert (test["x"] == 110.0).all()


def test_strict_default_with_known_in_advance_keeps_calendar_blanks_others():
    test = _rsplit(_frame(), "unavailable", known_in_advance="month").testing()
    np.testing.assert_array_equal(test["month"].to_numpy(), test["date"].dt.month.to_numpy())
    assert test["x"].isna().all()
    assert test["dow"].isna().all()
    assert test["y"].notna().all()


def test_strict_default_unchanged_without_known_in_advance():
    test = _rsplit(_frame(), "unavailable").testing()
    assert test[["x", "month", "dow"]].isna().all().all()


def test_known_in_advance_grouped_panel():
    data = _frame(groups=("a", "b"))
    test = _rsplit(data, "persistence", known_in_advance=["month"], group_by="grp").testing()
    assert set(test["grp"]) == {"a", "b"}
    np.testing.assert_array_equal(test["month"].to_numpy(), test["date"].dt.month.to_numpy())
    last_x = {"a": 110.0, "b": 210.0}
    for g, sub in test.groupby("grp"):
        assert (sub["x"] == last_x[g]).all()


def test_callable_does_not_receive_or_return_known_columns():
    data = _frame()

    def fill(train_frame, test_keys):
        out = test_keys.copy()
        out["x"] = -1.0
        return out

    test = _rsplit(data, fill, known_in_advance=["month"]).testing()
    assert (test["x"] == -1.0).all()
    np.testing.assert_array_equal(test["month"].to_numpy(), test["date"].dt.month.to_numpy())

    def bad_fill(train_frame, test_keys):
        out = test_keys.copy()
        out["month"] = 1.0
        return out

    with pytest.raises(ValueError, match="known_in_advance"):
        _rsplit(data, bad_fill, known_in_advance=["month"]).testing()


def test_published_keys_unaffected():
    # Keys published by the vintage date keep their published values either way.
    data = _frame()
    vs_kwargs = dict(future_predictors="persistence")
    base = _rsplit(data, **vs_kwargs)
    exempt = _rsplit(data, known_in_advance=["month"], **vs_kwargs)
    # Move the test window back over published dates.
    for rs in (base, exempt):
        object.__setattr__(rs.split, "test_start", pd.Timestamp("2023-01-25"))
    b, e = base.testing(), exempt.testing()
    pub = b["date"] <= VINTAGE_DATE
    pd.testing.assert_frame_equal(b[pub].reset_index(drop=True), e[pub].reset_index(drop=True))


@pytest.mark.parametrize("col", ["date", "as_of_date", "y", "grp"])
def test_reserved_columns_rejected(col):
    with pytest.raises(ValueError, match="predictor columns only"):
        _rsplit(_frame(groups=("a",)), "persistence", known_in_advance=[col], group_by="grp")


def test_unknown_and_malformed_columns_rejected():
    with pytest.raises(ValueError, match="not in the data"):
        _rsplit(_frame(), "persistence", known_in_advance=["holiday"])
    with pytest.raises(ValueError, match="duplicated"):
        _rsplit(_frame(), "persistence", known_in_advance=["month", "month"])
    with pytest.raises(ValueError, match="column names"):
        _rsplit(_frame(), "persistence", known_in_advance=[1])


def test_validator_normalises():
    kw = dict(date_col="date", as_of_col="as_of_date")
    assert validate_known_in_advance(None, **kw) == ()
    assert validate_known_in_advance("month", **kw) == ("month",)
    assert validate_known_in_advance(["month", "dow"], **kw) == ("month", "dow")
    assert _rsplit(_frame(), "persistence", known_in_advance="month").split.known_in_advance == (
        "month",
    )


def test_vintage_cv_forwards_known_in_advance_to_every_fold():
    # VintageCV is the entry point fit_backtests() uses, so the exemption must
    # reach each fold's VintageSplit (it was only on VintageSplit before).
    from py_backtest import VintageCV, vintage_cv

    data = _frame()
    for cv in (
        VintageCV(
            data,
            as_of_col="as_of_date",
            date_column="date",
            initial="7 days",
            assess="5 days",
            outcome_col="y",
            future_predictors="persistence",
            known_in_advance=["month"],
        ),
        vintage_cv(
            data,
            as_of_col="as_of_date",
            date_col="date",
            initial="7 days",
            assess="5 days",
            outcome_col="y",
            future_predictors="persistence",
            known_in_advance="month",
        ),
    ):
        folds = list(cv)
        assert folds
        for rs in folds:
            assert rs.split.known_in_advance == ("month",)
            test = rs.testing()
            np.testing.assert_array_equal(
                test["month"].to_numpy(), test["date"].dt.month.to_numpy()
            )
    with pytest.raises(ValueError, match="outcome column"):
        VintageCV(
            data,
            as_of_col="as_of_date",
            date_column="date",
            initial="7 days",
            assess="5 days",
            outcome_col="y",
            known_in_advance=["y"],
        )
