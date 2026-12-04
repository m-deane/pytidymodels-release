"""Tests for VintageCV(future_predictors=...).

The default ("unavailable") is strictly point-in-time: a test date with no
revision published by the forecast (vintage) date has NaN predictors.
"first_release" fills that date with its FIRST release, which is itself
published after the forecast date, and emits a FutureWarning.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, vintage_cv


def _vintage_data(n=40):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for k, lag in enumerate((0, 7, 14)):
            rows.append(
                {
                    "date": d,
                    "as_of_date": d + timedelta(days=lag),
                    "feature": 100.0 * (k + 1) + i,
                    "value": i + 0.1 * k,
                }
            )
    return pd.DataFrame(rows)


def _first_split(policy):
    cv = VintageCV(
        _vintage_data(),
        as_of_col="as_of_date",
        date_column="date",
        initial=20,
        assess=5,
        outcome_col="value",
        future_predictors=policy,
    )
    return next(iter(cv))


def test_explicit_first_release_keeps_fallback_and_warns():
    split = _first_split("first_release")
    vdate = split._split.vintage_date
    with pytest.warns(FutureWarning, match="published after vintage_date"):
        test = split.testing()
    future = test["date"] > vdate
    assert future.any()
    assert test.loc[future, "feature"].notna().all()


def test_omitted_future_predictors_is_unavailable():
    data = _vintage_data()
    cv = VintageCV(
        data,
        as_of_col="as_of_date",
        date_column="date",
        initial=20,
        assess=5,
        outcome_col="value",
    )
    assert cv.future_predictors == "unavailable"
    split = next(iter(cv))
    assert split._split.future_predictors == "unavailable"
    vdate = split._split.vintage_date
    test = split.testing()
    future = test["date"] > vdate
    assert future.any()
    assert test.loc[future, "feature"].isna().all()
    fn = vintage_cv(
        data,
        as_of_col="as_of_date",
        date_col="date",
        initial=20,
        assess=5,
        outcome_col="value",
    )
    assert fn.future_predictors == "unavailable"


def test_unavailable_blanks_predictors_published_after_vintage():
    split = _first_split("unavailable")
    vdate = split._split.vintage_date
    test = split.testing()
    future = test["date"] > vdate
    assert future.any()
    assert test.loc[future, "feature"].isna().all()
    # outcome still comes from the final (realized) revision
    assert np.allclose(test["value"] % 1, 0.2)


def test_vintage_cv_function_forwards_policy():
    cv = vintage_cv(
        _vintage_data(),
        as_of_col="as_of_date",
        date_col="date",
        initial=20,
        assess=5,
        outcome_col="value",
        future_predictors="unavailable",
    )
    assert cv.future_predictors == "unavailable"
    assert next(iter(cv))._split.future_predictors == "unavailable"


def test_invalid_policy_raises():
    with pytest.raises(ValueError, match="future_predictors"):
        _first_split("bogus")
