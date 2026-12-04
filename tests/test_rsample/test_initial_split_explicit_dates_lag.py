"""
Regression tests: `lag=` silently ignored in initial_time_split()'s Mode 2
(explicit train/test date ranges).

Bug: initial_time_split() gates its two modes on
`explicit_dates_provided = any([train_start, train_end, test_start, test_end])`.
The `lag` parameter (forecast-horizon gap between train and test) was only
ever read inside the Mode-1 proportion-based branch. As soon as the caller
supplied even one explicit date bound (e.g. `train_end=`), the function
silently dropped `lag` on the floor -- no error, no warning -- and test data
started the very next row after train_end regardless of the requested lag.

Fix: `lag` is now parsed to a row count once, shared by both modes. In
Mode 2, when `test_start` is omitted it defaults to
`train_end + 1 + lag_rows` (honoring the requested gap); when `test_start`
IS given explicitly alongside a non-zero lag, the resulting gap is validated
against `lag_rows` and a ValueError is raised if it's too small, rather than
silently ignoring the request.
"""

import pytest
import pandas as pd
import numpy as np

from py_rsample import initial_time_split, RSplit


@pytest.fixture
def sample_data():
    """200-row daily time series frame."""
    dates = pd.date_range(start="2020-01-01", periods=200, freq="D")
    return pd.DataFrame({"date": dates, "y": np.arange(200)})


# ============================================================================
# Repro: lag honored when test_start defaults (train_end supplied explicitly)
# ============================================================================


def test_lag_applied_with_explicit_train_end_only(sample_data):
    """lag must create a real gap even when only train_end is set explicitly.

    Before the fix this produced a 1-day gap (test starting the row right
    after train_end) regardless of `lag`.
    """
    split = initial_time_split(sample_data, date_column="date", train_end="2020-06-01", lag=30)
    train = split.training()
    test = split.testing()

    gap_days = (test["date"].iloc[0] - train["date"].iloc[-1]).days
    assert gap_days == 31  # 30-row lag on daily data + 1 (exclusive gap)

    # No overlap between train and test value sets
    assert set(train["y"]).isdisjoint(set(test["y"]))


def test_zero_lag_explicit_train_end_unaffected(sample_data):
    """Explicit-dates mode with lag=0 (default) keeps prior no-gap behavior."""
    split = initial_time_split(sample_data, date_column="date", train_end="2020-06-01")
    train = split.training()
    test = split.testing()

    gap_days = (test["date"].iloc[0] - train["date"].iloc[-1]).days
    assert gap_days == 1


def test_lag_applied_with_string_period(sample_data):
    """String period lags (e.g. '30 days') are also honored in Mode 2."""
    split = initial_time_split(
        sample_data, date_column="date", train_end="2020-06-01", lag="30 days"
    )
    train = split.training()
    test = split.testing()

    gap_days = (test["date"].iloc[0] - train["date"].iloc[-1]).days
    assert gap_days == 31


# ============================================================================
# Explicit test_start alongside lag: validated, not silently dropped
# ============================================================================


def test_explicit_test_start_satisfying_lag_is_accepted(sample_data):
    """An explicit test_start that leaves >= lag rows of gap is fine."""
    split = initial_time_split(
        sample_data,
        date_column="date",
        train_end="2020-06-01",
        test_start="2020-07-15",  # well beyond a 30-row lag
        lag=30,
    )
    train = split.training()
    test = split.testing()
    assert train["date"].iloc[-1] < test["date"].iloc[0]


def test_explicit_test_start_violating_lag_raises(sample_data):
    """An explicit test_start too close to train_end raises instead of silently
    ignoring the requested lag (closes the same silent-no-op class of bug)."""
    with pytest.raises(ValueError, match="lag"):
        initial_time_split(
            sample_data,
            date_column="date",
            train_end="2020-06-01",
            test_start="2020-06-02",  # only 1 row of gap
            lag=30,
        )


# ============================================================================
# No-regression: Mode 1 (proportion-based) lag behavior is unchanged
# ============================================================================


def test_mode1_lag_still_works(sample_data):
    """Proportion-based mode's lag handling is untouched by the shared parsing."""
    split = initial_time_split(sample_data, prop=0.75, lag=10, date_column="date")
    train = split.training()
    test = split.testing()

    assert len(train) == 150
    assert len(test) == 40
    assert set(train["y"]).isdisjoint(set(test["y"]))
