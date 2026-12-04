"""Regression tests: create_vintage_data int columns / noise_cols (A2-07),
first_release FutureWarning once-flag under filters (A2-12), VintageRSplit.__len__ (A2-18)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV
from py_backtest.vintage_utils import create_vintage_data


def _final(n=36):
    d = pd.date_range("2020-01-31", periods=n, freq="ME")
    return pd.DataFrame(
        {
            "date": d,
            "month": d.month.astype(int),
            "flag": (np.arange(n) % 2 == 0),
            "x": np.linspace(10.0, 50.0, n),
            "y": np.linspace(1.0, 9.0, n),
        }
    )


def _cv(**kw):
    vd = create_vintage_data(_final(), date_column="date", seed=1, revision_lag="40 days")
    return VintageCV(
        data=vd,
        as_of_col="as_of_date",
        date_column="date",
        initial=12,
        assess=3,
        outcome_col="y",
        **kw,
    )


class TestNoise:
    def test_int_and_bool_constant_float_noised(self):
        vd = create_vintage_data(_final(), date_column="date", seed=1)
        g = vd.groupby("date")
        assert g["month"].nunique().max() == 1
        assert g["flag"].nunique().max() == 1
        assert g["x"].nunique().max() > 1

    def test_noise_cols_selects(self):
        vd = create_vintage_data(_final(), date_column="date", seed=1, noise_cols=["y"])
        g = vd.groupby("date")
        assert g["x"].nunique().max() == 1
        assert g["y"].nunique().max() > 1

    def test_noise_cols_int_opt_in_and_str(self):
        vd = create_vintage_data(_final(), date_column="date", seed=1, noise_cols="month")
        assert vd.groupby("date")["month"].nunique().max() > 1

    def test_noise_cols_empty_list_no_noise(self):
        vd = create_vintage_data(_final(), date_column="date", seed=1, noise_cols=[])
        assert vd.groupby("date")["x"].nunique().max() == 1

    def test_noise_cols_validation(self):
        with pytest.raises(ValueError, match="not found"):
            create_vintage_data(_final(), date_column="date", noise_cols=["nope"])
        with pytest.raises(ValueError, match="numeric"):
            create_vintage_data(_final(), date_column="date", noise_cols=["date"])

    def test_noise_cols_keyword_only(self):
        with pytest.raises(TypeError):
            create_vintage_data(_final(), "date", 3, 0.05, "1 month", "as_of_date", 1, None, ["x"])


def _fr_count(cv, i, action):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter(action)
        cv[i].testing()
    return len([w for w in rec if issubclass(w.category, FutureWarning)])


class TestWarnOnce:
    def _emitting(self):
        probe = _cv(future_predictors="first_release")
        idx = [
            i
            for i in range(len(probe))
            if _fr_count(_cv(future_predictors="first_release"), i, "always")
        ]
        assert len(idx) >= 2
        return idx

    def test_suppressed_fold_does_not_consume_flag(self):
        a, b = self._emitting()[:2]
        cv = _cv(future_predictors="first_release")
        assert _fr_count(cv, a, "ignore") == 0
        assert _fr_count(cv, b, "always") == 1

    def test_delivered_warning_consumes_flag(self):
        a, b = self._emitting()[:2]
        cv = _cv(future_predictors="first_release")
        assert _fr_count(cv, a, "always") == 1
        assert _fr_count(cv, b, "always") == 0

    def test_error_filter_still_raises_and_keeps_flag(self):
        a, b = self._emitting()[:2]
        cv = _cv(future_predictors="first_release")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(FutureWarning):
                cv[a].testing()
        assert _fr_count(cv, b, "always") == 1


class TestLen:
    def test_len_is_training_rows(self):
        cv = _cv()
        assert len(cv) >= 5
        for i in range(len(cv)):
            n = len(cv[i].training())
            assert n > 0
            assert len(cv[i]) == n
