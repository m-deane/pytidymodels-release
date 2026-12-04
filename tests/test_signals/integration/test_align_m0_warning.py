"""align() warns when the forward curve's M+0 rows are dropped by the join."""

import warnings

import pandas as pd
import pytest

from py_signals import ForwardCurve, VintagedForecast, align


def _frames(fund_periods):
    obs = pd.to_datetime(["2025-01-15", "2025-02-14"])
    fund = pd.DataFrame(
        [
            {"observation_date": o, "target_period": p, "value": 50.0, "data_vintage": o}
            for o in obs
            for p in fund_periods
        ]
    )
    fwd = pd.DataFrame(
        [
            {"observation_date": o, "target_period": p, "value": 52.0}
            for o in obs
            for p in ["2025-01", "2025-02", "2025-03"]
        ]
    )
    return fund, fwd


def _build(fund, fwd):
    return (
        VintagedForecast.from_dataframe(
            fund,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
            data_vintage="data_vintage",
        ),
        ForwardCurve.from_dataframe(
            fwd,
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        ),
    )


def test_warns_when_forward_m0_rows_are_dropped():
    fund, fwd = _frames(["2025-03"])
    with pytest.warns(UserWarning, match="M\\+0"):
        align(*_build(fund, fwd))


def test_silent_when_m0_rows_are_kept():
    fund, fwd = _frames(["2025-01", "2025-02", "2025-03"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        align(*_build(fund, fwd))
