"""Regression tests for point-in-time data leakage in vintage CV (bug R-011).

The bug: ``VintageRSplit.testing()`` returned the WHOLE final-revision row for
every test-period observation, including PREDICTOR columns. Feeding
final-revision predictors into ``predict()`` / scoring leaks information that
was not available at the point-in-time forecast.

The fix: predictors come from the point-in-time (as-of) vintage -- the latest
revision available at the forecast date. These tests pin
``future_predictors="first_release"`` so a future date with no published
revision uses the first (earliest) release (not the final revision). The
constructor default is ``"unavailable"`` (those predictors are NaN). ONLY the
outcome/target column is taken from the final (realized) revision so that
scoring still compares predictions against realized truth.

These tests construct vintage data where a predictor column differs between the
early and final vintages of the same observation date. They FAIL on the buggy
code (predictors were final-revision) and PASS after the fix (predictors are
the point-in-time value, outcome is the final value).
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, vintage_cv
from py_backtest.vintage_split import VintageSplit


def _make_vintage_data_with_predictor_revisions():
    """Vintage data where the predictor ``feature`` is revised over vintages.

    For each observation date the predictor takes clearly distinct values
    across the three revisions:

    - first release  (as_of = date):        feature = 100 + i
    - revision       (as_of = date + 7d):   feature = 200 + i
    - final revision (as_of = date + 14d):  feature = 300 + i

    The outcome ``value`` is i (first), i + 0.1 (rev), i + 0.2 (final).
    """
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    rows = []
    for i, date in enumerate(dates):
        rows.append({"as_of_date": date, "date": date, "value": float(i), "feature": 100.0 + i})
        rows.append(
            {
                "as_of_date": date + timedelta(days=7),
                "date": date,
                "value": float(i) + 0.1,
                "feature": 200.0 + i,
            }
        )
        rows.append(
            {
                "as_of_date": date + timedelta(days=14),
                "date": date,
                "value": float(i) + 0.2,
                "feature": 300.0 + i,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def vintage_data_with_predictors():
    return _make_vintage_data_with_predictor_revisions()


def _first_release_predictor(df, date, col="feature"):
    pool = df[df["date"] == date]
    return pool.loc[pool["as_of_date"].idxmin(), col]


def _final_revision_value(df, date, col):
    pool = df[df["date"] == date]
    return pool.loc[pool["as_of_date"].idxmax(), col]


class TestTestingNoPredictorLeak:
    """testing() must not source predictor columns from the final revision."""

    def test_predictors_are_point_in_time_not_final(self, vintage_data_with_predictors):
        """Predictor values must equal the point-in-time (first) release.

        FAILS on buggy code (predictors = final revision = 300 + i),
        PASSES after the fix (predictors = first release = 100 + i).
        """
        df = vintage_data_with_predictors
        cv = VintageCV(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            vintage_selection="latest",
            outcome_col="value",
            future_predictors="first_release",
        )
        assert len(cv) > 0
        split = cv[0]
        with pytest.warns(FutureWarning, match="published after vintage_date"):
            test = split.testing()
        assert not test.empty

        checked_any = False
        for _, row in test.iterrows():
            d = row["date"]
            pit_feat = _first_release_predictor(df, d, "feature")
            final_feat = _final_revision_value(df, d, "feature")

            # Sanity: the fixture must differ across vintages for this test
            # to be able to detect the leak.
            assert pit_feat != final_feat
            checked_any = True

            # Predictor must be the point-in-time value, NOT the leaked final.
            assert row["feature"] == pit_feat, (
                "predictor leaked final-revision value %s (expected point-in-time "
                "%s) for date %s" % (row["feature"], pit_feat, d)
            )
            assert row["feature"] != final_feat
        assert checked_any

    def test_outcome_is_final_realized_value(self, vintage_data_with_predictors):
        """The outcome column must still use the final (realized) revision."""
        df = vintage_data_with_predictors
        cv = VintageCV(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            vintage_selection="latest",
            outcome_col="value",
        )
        test = cv[0].testing()
        assert not test.empty
        for _, row in test.iterrows():
            d = row["date"]
            assert row["value"] == _final_revision_value(df, d, "value")

    def test_predictor_leak_across_all_splits(self, vintage_data_with_predictors):
        """No fold may leak a final-revision predictor into testing()."""
        df = vintage_data_with_predictors
        cv = VintageCV(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="3 days",
            assess="2 days",
            skip="1 days",
            vintage_selection="latest",
            outcome_col="value",
            future_predictors="first_release",
        )
        assert len(cv) > 0
        for split in cv:
            test = split.testing()
            for _, row in test.iterrows():
                d = row["date"]
                pit_feat = _first_release_predictor(df, d, "feature")
                final_feat = _final_revision_value(df, d, "feature")
                if pit_feat != final_feat:
                    assert row["feature"] != final_feat
                    assert row["feature"] == pit_feat

    def test_outcome_col_threaded_into_split(self, vintage_data_with_predictors):
        """VintageCV must thread outcome_col through to each VintageSplit."""
        df = vintage_data_with_predictors
        cv = VintageCV(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            outcome_col="value",
        )
        for split in cv:
            assert split.split.outcome_col == "value"

    def test_outcome_col_threaded_via_convenience(self, vintage_data_with_predictors):
        """vintage_cv() convenience function threads outcome_col too."""
        df = vintage_data_with_predictors
        cv = vintage_cv(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            outcome_col="value",
        )
        assert isinstance(cv, VintageCV)
        for split in cv:
            assert split.split.outcome_col == "value"


class TestTestingContractPreserved:
    """The testing() output contract must remain intact after the fix."""

    def test_one_row_per_test_date(self, vintage_data_with_predictors):
        df = vintage_data_with_predictors
        cv = VintageCV(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            outcome_col="value",
        )
        test = cv[0].testing()
        assert test["date"].nunique() == len(test)

    def test_columns_preserved_and_as_of_dropped(self, vintage_data_with_predictors):
        df = vintage_data_with_predictors
        cv = VintageCV(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            outcome_col="value",
        )
        test = cv[0].testing()
        # as_of_col is dropped (not needed for modeling), data columns preserved.
        assert "as_of_date" not in test.columns
        for col in ["date", "value", "feature"]:
            assert col in test.columns

    def test_no_outcome_col_falls_back_without_error(self, vintage_data_with_predictors):
        """With outcome_col=None, testing() must not crash (back-compat path)."""
        df = vintage_data_with_predictors
        cv = VintageCV(
            data=df,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            # outcome_col omitted -> None
        )
        test = cv[0].testing()
        assert isinstance(test, pd.DataFrame)
        assert "as_of_date" not in test.columns
        assert not test.empty
