"""
Regression tests for finding F3 (ultra-review 2026-06-12).

Bug: in the proportion-based mode of initial_time_split(), the integer-lag
branch set `lag_rows = lag` with NO `>= 0` guard (only the string/date_column
branch was validated by parse_period). A negative integer lag would place the
test window BEFORE the end of the training window -> train/test overlap = leakage.

Fix: validate `lag_rows >= 0` after resolution and raise a clear ValueError,
mirroring the TimeSeriesCV check ("lag must be non-negative, got ...").

These tests verify the negative integer lag now raises, and that a valid
non-negative lag still produces a correct, non-overlapping split.
"""

import pytest
import pandas as pd
import numpy as np

from py_rsample import initial_time_split, RSplit


@pytest.fixture
def sample_data():
    """100-row time series frame."""
    dates = pd.date_range(start="2020-01-01", periods=100, freq="D")
    return pd.DataFrame({"date": dates, "value": np.arange(100)})


# ============================================================================
# F3: negative integer lag must raise (no silent train/test overlap)
# ============================================================================


def test_negative_integer_lag_raises(sample_data):
    """A negative integer lag raises ValueError (F3 leakage guard)."""
    with pytest.raises(ValueError, match="lag must be non-negative"):
        initial_time_split(sample_data, prop=0.75, lag=-5)


def test_negative_integer_lag_raises_without_date_column(sample_data):
    """Negative lag is rejected even when no date_column is supplied.

    The integer-lag branch is taken when date_column is None; this is the exact
    path that previously bypassed validation.
    """
    with pytest.raises(ValueError, match="lag must be non-negative"):
        initial_time_split(sample_data, prop=0.75, lag=-1)


# ============================================================================
# No-regression: valid non-negative lag still works correctly
# ============================================================================


def test_zero_lag_still_works(sample_data):
    """lag=0 (default, no gap) still produces a contiguous split."""
    split = initial_time_split(sample_data, prop=0.75, lag=0)
    assert isinstance(split, RSplit)

    train = split.training()
    test = split.testing()

    assert len(train) == 75
    assert len(test) == 25
    # No gap: test starts immediately after train ends
    assert train["value"].iloc[-1] == 74
    assert test["value"].iloc[0] == 75


def test_positive_integer_lag_still_works(sample_data):
    """A valid positive integer lag still produces the expected gapped split."""
    split = initial_time_split(sample_data, prop=0.75, lag=5)
    assert isinstance(split, RSplit)

    train = split.training()
    test = split.testing()

    # Train 0-74 (75), gap 75-79 (5), test 80-99 (20)
    assert len(train) == 75
    assert len(test) == 20
    assert train["value"].iloc[-1] == 74
    assert test["value"].iloc[0] == 80

    # No overlap between train and test value sets
    assert set(train["value"]).isdisjoint(set(test["value"]))
