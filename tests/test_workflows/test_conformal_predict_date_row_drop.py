"""Regression test: conformal_predict() crashed when recipe baking both drops
the 'date' column and drops rows (ultra-review, High).

``WorkflowFit.conformal_predict()`` re-attaches a 'date' column to the
returned predictions when the baked frame no longer carries one. It used to
assume ``new_data`` and the returned predictions always had the same row
count, which breaks whenever a recipe both (a) drops the raw 'date' column
during baking -- the very common ``step_date(..., keep_original_date=False)``
default -- AND (b) drops rows via a NaN-handling step such as
``step_naomit()``. pandas then raised an uncaught ``ValueError`` ('Length of
values (N) does not match length of index (M)') instead of re-attaching
dates only for the rows that survived baking.

The fix recovers row correspondence via the baked frame's preserved original
index (row-dropping recipe steps such as step_naomit/step_outlier keep the
source row labels -- see py_recipes/steps/naomit.py and the matching
align_truth_to_baked() helper in py_workflows/parallel_utils.py) instead of
assuming a naive positional 1:1 match.

The same crash propagated through ``WorkflowFit.forecast(..., conf_level=...)``
because its except clause only caught ``NotImplementedError``, not
``ValueError``.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_parsnip import linear_reg
from py_workflows import Workflow


@pytest.fixture
def date_dropping_naomit_fit():
    """A fitted Workflow whose recipe drops the raw date column AND rows.

    step_date(..., keep_original_date=False) (the default) removes the raw
    'date' column from the baked frame; step_naomit() then removes any row
    with a NaN predictor. Both conditions must hold to reproduce the bug.
    """
    rng = np.random.default_rng(0)
    n_train = 30
    train_df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n_train, freq="D"),
            "x1": rng.normal(size=n_train),
            "y": rng.normal(size=n_train),
        }
    )

    rec = recipe("y ~ .", train_df).step_date("date", features=["month", "dayofweek"]).step_naomit()
    wf = Workflow().add_recipe(rec).add_model(linear_reg())
    return wf.fit(train_df)


@pytest.fixture
def new_data_with_nan_rows():
    """10 rows of new data with 2 NaN x1 values (step_naomit drops those rows)."""
    rng = np.random.default_rng(1)
    n_test = 10
    x1 = rng.normal(size=n_test)
    nan_positions = [2, 7]
    x1[nan_positions] = np.nan
    test_df = pd.DataFrame(
        {
            "date": pd.date_range("2020-02-10", periods=n_test, freq="D"),
            "x1": x1,
        }
    )
    return test_df, nan_positions


class TestConformalPredictDateRowDropRegression:
    """Repro from the bug report: baked frame drops both 'date' and rows."""

    def test_conformal_predict_does_not_raise(
        self, date_dropping_naomit_fit, new_data_with_nan_rows
    ):
        test_df, _ = new_data_with_nan_rows
        # Previously raised: ValueError: Length of values (10) does not
        # match length of index (8)
        result = date_dropping_naomit_fit.conformal_predict(test_df, alpha=0.1)
        assert len(result) == len(test_df) - 2

    def test_conformal_predict_reattaches_correct_surviving_dates(
        self, date_dropping_naomit_fit, new_data_with_nan_rows
    ):
        test_df, nan_positions = new_data_with_nan_rows
        result = date_dropping_naomit_fit.conformal_predict(test_df, alpha=0.1)

        expected_dates = test_df["date"].drop(index=nan_positions).reset_index(drop=True)

        assert "date" in result.columns
        assert list(result["date"]) == list(expected_dates)

    def test_conformal_predict_has_prediction_interval_columns(
        self, date_dropping_naomit_fit, new_data_with_nan_rows
    ):
        test_df, _ = new_data_with_nan_rows
        result = date_dropping_naomit_fit.conformal_predict(test_df, alpha=0.1)
        assert ".pred" in result.columns
        assert ".pred_lower" in result.columns
        assert ".pred_upper" in result.columns

    def test_forecast_with_conf_level_does_not_raise(
        self, date_dropping_naomit_fit, new_data_with_nan_rows
    ):
        """forecast(..., conf_level=...) must not crash via the same code path."""
        test_df, _ = new_data_with_nan_rows
        # Previously raised the same uncaught ValueError, because forecast()'s
        # except clause only caught NotImplementedError.
        result = date_dropping_naomit_fit.forecast(
            horizon=len(test_df), new_data=test_df, conf_level=0.9
        )
        assert ".pred" in result.columns


class TestConformalPredictNoRowDropUnaffected:
    """Same recipe shape, but with no NaNs -- must keep the simple 1:1 path."""

    def test_full_row_count_preserved_when_no_rows_dropped(self, date_dropping_naomit_fit):
        rng = np.random.default_rng(2)
        n_test = 5
        test_df = pd.DataFrame(
            {
                "date": pd.date_range("2020-03-01", periods=n_test, freq="D"),
                "x1": rng.normal(size=n_test),
            }
        )
        result = date_dropping_naomit_fit.conformal_predict(test_df, alpha=0.1)
        assert len(result) == n_test
        assert list(result["date"]) == list(test_df["date"])
