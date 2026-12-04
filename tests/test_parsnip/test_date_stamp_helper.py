"""Unit tests for the canonical stamp_train_dates helper (R-i durable guard).

This consolidates the tail-slice date-stamping that BUG-002 and its Theme-R
siblings all got wrong (leading slice). The helper is the single source of
truth; the 4 statsmodels/sklearn engines that inlined the slice now call it.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip.utils.date_stamp import stamp_train_dates, first_datetime_column


class TestFirstDatetimeColumn:
    def test_finds_datetime_column(self):
        df = pd.DataFrame(
            {
                "x": [1, 2, 3],
                "when": pd.date_range("2020-01-01", periods=3),
            }
        )
        assert first_datetime_column(df) == "when"

    def test_returns_none_without_datetime(self):
        df = pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})
        assert first_datetime_column(df) is None

    def test_none_input(self):
        assert first_datetime_column(None) is None


class TestStampTrainDates:
    def test_tail_aligns_after_row_drop(self):
        """Surviving rows are the LAST n — dates must be the tail, not the head."""
        original = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=30, freq="D"),
                "x": range(30),
            }
        )
        # Simulate lag(3) + naomit dropping the first 3 rows: 27 surviving rows.
        train_df = pd.DataFrame({"actuals": np.arange(27, dtype=float)})

        stamp_train_dates(train_df, original)

        assert "date" in train_df.columns
        assert train_df["date"].iloc[0] == pd.Timestamp("2020-01-04")
        assert train_df["date"].iloc[-1] == pd.Timestamp("2020-01-30")
        # Must NOT be the leading prefix (the BUG-002 mistake).
        assert train_df["date"].iloc[0] != pd.Timestamp("2020-01-01")

    def test_full_length_no_drop(self):
        original = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=5, freq="D"),
                "x": range(5),
            }
        )
        train_df = pd.DataFrame({"actuals": np.arange(5, dtype=float)})
        stamp_train_dates(train_df, original)
        assert train_df["date"].iloc[0] == pd.Timestamp("2020-01-01")
        assert train_df["date"].iloc[-1] == pd.Timestamp("2020-01-05")

    def test_inserted_at_position_zero(self):
        original = pd.DataFrame(
            {
                "ts": pd.date_range("2021-06-01", periods=4),
                "x": range(4),
            }
        )
        train_df = pd.DataFrame({"actuals": [1.0, 2.0, 3.0, 4.0]})
        stamp_train_dates(train_df, original)
        assert list(train_df.columns)[0] == "date"

    def test_no_datetime_column_noop(self):
        original = pd.DataFrame({"x": range(4), "y": range(4)})
        train_df = pd.DataFrame({"actuals": [1.0, 2.0, 3.0, 4.0]})
        result = stamp_train_dates(train_df, original)
        assert "date" not in result.columns

    def test_none_original_noop(self):
        train_df = pd.DataFrame({"actuals": [1.0, 2.0]})
        result = stamp_train_dates(train_df, None)
        assert "date" not in result.columns

    def test_empty_train_df_noop(self):
        original = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=3)})
        train_df = pd.DataFrame({"actuals": []})
        result = stamp_train_dates(train_df, original)
        assert len(result) == 0

    def test_existing_date_column_overwritten(self):
        original = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=3),
                "x": range(3),
            }
        )
        train_df = pd.DataFrame({"date": ["wrong", "wrong", "wrong"], "actuals": [1.0, 2.0, 3.0]})
        stamp_train_dates(train_df, original)
        assert train_df["date"].iloc[0] == pd.Timestamp("2020-01-01")
