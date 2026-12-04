"""
Regression tests: negative pd.Timedelta periods must raise, not silently clamp.

Bug: `_timedelta_to_rows()` in py_rsample/period_parser.py ended with
`return max(1, target_rows)`, which floors ANY input -- including a negative
one -- to at least 1 row. `parse_period()` only special-cased int inputs for
negativity; a `pd.Timedelta` passed directly (not as a string) skipped the
regex-based string parser (whose pattern rejects a leading minus sign) and
went straight into `_timedelta_to_rows`, silently converting a negative
duration into a positive 1-row result instead of raising -- unlike an
equivalent negative int, which is rejected both by parse_period's int branch
and by TimeSeriesCV's own `>= 0` checks.

Fix: parse_period() now validates period_td >= pd.Timedelta(0) right after
resolving the Timedelta (whether it arrived as a Timedelta directly or was
parsed from a string), before calling _timedelta_to_rows, mirroring the
existing int-branch check and the "lag must be non-negative" wording used by
TimeSeriesCV / initial_time_split's F3 guard.

These tests verify a negative Timedelta now raises for parse_period() directly
and for every period-accepting param of time_series_cv() (initial, assess,
skip, lag), and that valid non-negative Timedeltas still work.
"""

import pytest
import pandas as pd
import numpy as np

from py_rsample import time_series_cv
from py_rsample.period_parser import parse_period


@pytest.fixture
def sample_data():
    dates = pd.date_range(start="2020-01-01", periods=200, freq="D")
    return pd.DataFrame({"date": dates, "y": np.arange(200)})


# ============================================================================
# parse_period(): negative Timedelta must raise
# ============================================================================


def test_parse_period_negative_timedelta_raises(sample_data):
    with pytest.raises(ValueError, match="non-negative"):
        parse_period(pd.Timedelta(-10, unit="D"), sample_data, "date")


def test_parse_period_positive_timedelta_still_works(sample_data):
    # 10 days of daily data -> 10 rows
    assert parse_period(pd.Timedelta(10, unit="D"), sample_data, "date") == 10


def test_parse_period_zero_timedelta_does_not_raise(sample_data):
    # Zero is non-negative and must not be rejected by the new guard; the
    # pre-existing max(1, ...) floor in _timedelta_to_rows (unrelated to this
    # fix) is what turns it into 1 row rather than 0.
    assert parse_period(pd.Timedelta(0), sample_data, "date") == 1


# ============================================================================
# time_series_cv(): negative Timedelta for lag/skip/initial/assess must raise
# with the same message a negative int gets, not be silently clamped to 1.
# ============================================================================


def test_time_series_cv_negative_timedelta_lag_raises(sample_data):
    with pytest.raises(ValueError, match="non-negative"):
        time_series_cv(
            sample_data,
            date_column="date",
            initial=50,
            assess=10,
            lag=pd.Timedelta(-10, unit="D"),
        )


def test_time_series_cv_negative_timedelta_skip_raises(sample_data):
    with pytest.raises(ValueError, match="non-negative"):
        time_series_cv(
            sample_data,
            date_column="date",
            initial=50,
            assess=10,
            skip=pd.Timedelta(-5, unit="D"),
        )


def test_time_series_cv_negative_timedelta_initial_raises(sample_data):
    with pytest.raises(ValueError, match="non-negative"):
        time_series_cv(
            sample_data,
            date_column="date",
            initial=pd.Timedelta(-30, unit="D"),
            assess=10,
        )


def test_time_series_cv_negative_timedelta_assess_raises(sample_data):
    with pytest.raises(ValueError, match="non-negative"):
        time_series_cv(
            sample_data,
            date_column="date",
            initial=50,
            assess=pd.Timedelta(-10, unit="D"),
        )


def test_time_series_cv_positive_timedelta_lag_still_works(sample_data):
    """No regression: a valid positive Timedelta lag still produces splits."""
    cv = time_series_cv(
        sample_data,
        date_column="date",
        initial=50,
        assess=10,
        lag=pd.Timedelta(5, unit="D"),
    )
    assert cv.lag == 5
    assert len(cv.splits) >= 1
