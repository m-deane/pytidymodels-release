"""align() counts relative_horizon in the cadence of the target period."""

import warnings

import pandas as pd
import pytest

from py_signals import (
    AlignmentError,
    ForwardCurve,
    Settlements,
    VintagedForecast,
    align,
)


def _inputs(periods_fwd, periods_fund):
    obs = pd.to_datetime(["2025-01-15", "2025-02-14", "2025-04-10"])
    fund = pd.DataFrame(
        [(o, p, 10.0 + i, o) for i, o in enumerate(obs) for p in periods_fund],
        columns=["observation_date", "target_period", "value", "data_vintage"],
    )
    fwd = pd.DataFrame(
        [(o, p, 9.0) for o in obs for p in periods_fwd],
        columns=["observation_date", "target_period", "value"],
    )
    vf = VintagedForecast.from_dataframe(fund)
    fc = ForwardCurve.from_dataframe(
        fwd,
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    return vf, fc


def test_quarterly_horizons_are_whole_quarters():
    vf, fc = _inputs(["2025Q1", "2025Q2"], ["2025Q1", "2025Q2"])
    df = align(vf, fc).to_dataframe()
    got = {
        (o.strftime("%Y-%m-%d"), p): h
        for o, p, h in zip(df.observation_date, df.target_period, df.relative_horizon)
    }
    assert got[("2025-01-15", "2025Q1")] == 0
    assert got[("2025-01-15", "2025Q2")] == 1
    assert got[("2025-02-14", "2025Q2")] == 1
    assert got[("2025-04-10", "2025Q1")] == -1
    assert got[("2025-04-10", "2025Q2")] == 0


def test_monthly_horizons_are_unchanged():
    vf, fc = _inputs(["2025-01", "2025-03"], ["2025-01", "2025-03"])
    df = align(vf, fc).to_dataframe()
    row = df[(df.observation_date == "2025-01-15") & (df.target_period == "2025-03")]
    assert int(row.relative_horizon.iloc[0]) == 2


def test_mixed_cadences_are_refused():
    vf, fc = _inputs(["2025Q1", "2025-03"], ["2025Q1", "2025-03"])
    with pytest.raises(AlignmentError, match="monthly and quarterly"):
        align(vf, fc)


def test_quarterly_m0_drop_is_reported():
    vf, fc = _inputs(["2025Q1", "2025Q2"], ["2025Q2"])  # fair values skip the delivery quarter
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        panel = align(vf, fc)
    assert any("M+0" in str(r.message) for r in rec)
    assert panel.alignment_report["dropped_m0_forward_rows"] > 0


def test_quarterly_settlements_merge_on_the_quarter_label():
    vf, fc = _inputs(["2025Q1", "2025Q2"], ["2025Q1", "2025Q2"])
    st = Settlements.from_dataframe(
        pd.DataFrame({"p": ["2025Q1", "2025Q2"], "v": [7.0, 8.0]}),
        settlement_period="p",
        value_col="v",
    )
    df = align(vf, fc, st).to_dataframe()
    settled = df[df.relative_horizon == 0].groupby("target_period").settlement_value.first()
    assert settled["2025Q1"] == 7.0 and settled["2025Q2"] == 8.0
    assert df[df.relative_horizon > 0].settlement_value.isna().all()
